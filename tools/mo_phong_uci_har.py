"""Tạo 100 cửa sổ MÔ PHỎNG từ dữ liệu gốc UCI-HAR. Chạy: python tools/mo_phong_uci_har.py [--seed 2026] [--out ...] [--force]

ĐÂY LÀ DỮ LIỆU MÔ PHỎNG, suy ra từ UCI-HAR; KHÔNG phải bản ghi điện thoại thật, KHÔNG phải người mới.
Chỉ dùng để kiểm thử, KHÔNG dùng để huấn luyện hay chỉnh tham số mô hình. Kết quả trên tập này không thay cho
kết quả trên điện thoại thật.

Cách làm, mỗi mẫu lấy từ một đoạn liên tục (cùng người, cùng nhãn):
  trọng lực = total_acc − body_acc của UCI-HAR; dời cửa sổ; đổi nhịp bước r (chỉ ba lớp đi bộ: gyro × r, body_acc × r²);
  đổi biên độ chuyển động a (body_acc, gyro); xoay nhẹ hướng đeo (cả gia tốc lẫn gyro); lấy mẫu kiểu điện thoại 60 Hz
  có rung thời gian; thêm nhiễu và độ lệch gyro; rồi phone.dsp.resample và phone.dsp.denoise.
  Trọng lực không bị nhân r hay a, nên total_acc − body_acc vẫn là tín hiệu chậm khoảng 1 g.
Các khoảng trong RANGES được định trước, không chọn theo độ chính xác. Tệp này không gọi mô hình phân loại.
Loại mọi người có trong các kịch bản huấn luyện (EXCLUDED) và mọi đoạn chạm vào 24 cửa sổ mẫu đi kèm ứng dụng.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from phone import dsp  # noqa: E402

DATA = ROOT / "CoTMix" / "UCI-HAR Dataset"
BUNDLED = ROOT / "CoTMix" / "samples" / "uci_har_test_samples.npz"
OUT = ROOT / "CoTMix" / "samples" / "uci_har_simulated_100.npz"
SIGNALS = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]
NAMES = ["Đi bộ", "Lên cầu thang", "Xuống cầu thang", "Ngồi", "Đứng", "Nằm"]
EXCLUDED = (2, 6, 7, 9, 11, 12, 13, 16, 18, 23)
COUNTS = (17, 17, 17, 17, 16, 16)
WALKING = (0, 1, 2)
MARGIN = 25            # số mốc 50 Hz bỏ ở mỗi đầu (0,5 giây) để hết quá độ của bộ lọc
N_LONG = dsp.WIN + 2 * MARGIN
MIN_WINDOWS = 4        # đoạn liên tục ngắn nhất: 320 mốc
RANGES = {
    "shift_samples": [-32, 32],          # tâm mẫu so với tâm cửa sổ gốc
    "cadence_walking_only": [0.92, 1.08],
    "amplitude": [0.9, 1.1],
    "rotation_deg": [0, 8],
    "acc_noise_sd_g": [0.005, 0.02],
    "gyro_noise_sd_rad_s": [0.005, 0.02],
    "gyro_bias_sd_rad_s": 0.01,
    "phone_rate_hz": 60,
    "jitter_sd_ms": 1.0,
}


# ---------------------------------------------------------------- đọc dữ liệu gốc
def load(split):
    import pandas as pd
    base = DATA / split
    x = np.stack([pd.read_csv(base / "Inertial Signals" / f"{s}_{split}.txt", sep=r"\s+", header=None).to_numpy() for s in SIGNALS], 1)
    return x, np.loadtxt(base / f"y_{split}.txt", int) - 1, np.loadtxt(base / f"subject_{split}.txt", int)


def stretches(split, x, y, subj):
    """Đoạn liên tục cùng người, cùng nhãn: nửa sau cửa sổ trước trùng nửa đầu cửa sổ sau ở cả 9 kênh."""
    out, s = [], 0
    for i in range(1, len(x) + 1):
        if (i == len(x) or y[i] != y[i - 1] or subj[i] != subj[i - 1]
                or not np.allclose(x[i - 1][:, 64:], x[i][:, :64], atol=1e-6)):
            sig = np.concatenate([x[s]] + [w[:, 64:] for w in x[s + 1:i]], 1)
            out.append({"split": split, "first": s, "n": i - s, "label": int(y[s]), "subject": int(subj[s]), "sig": sig})
            s = i
    return out


def bundled_rows(raw):
    """Dòng gốc của 24 cửa sổ mẫu, tìm bằng nội dung total_acc chứ không tin trường index."""
    rows = set()
    for w in np.load(BUNDLED)["x"][:, 6:]:
        hit = [(sp, int(i)) for sp, (x, _, _) in raw.items() for i in np.flatnonzero(np.abs(x[:, 6:] - w).max((1, 2)) < 1e-5)]
        if not hit:
            raise SystemExit("Không tìm thấy một cửa sổ mẫu đi kèm trong dữ liệu gốc, không thể loại trùng.")
        rows.update(hit)
    return rows


# ---------------------------------------------------------------- mô phỏng
def rotation(axis, deg):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = np.deg2rad(deg)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def draw(rng, label):
    u = {k: float(rng.uniform(*RANGES[k])) for k in
         ("shift_samples", "cadence_walking_only", "amplitude", "rotation_deg", "acc_noise_sd_g", "gyro_noise_sd_rad_s")}
    axis = rng.normal(size=3)
    return {
        "shift_samples": u["shift_samples"],
        "cadence": u["cadence_walking_only"] if label in WALKING else 1.0,
        "amplitude": u["amplitude"],
        "rotation_deg": u["rotation_deg"],
        "rotation_axis": (axis / np.linalg.norm(axis)).tolist(),
        "acc_noise_sd_g": u["acc_noise_sd_g"],
        "gyro_noise_sd_rad_s": u["gyro_noise_sd_rad_s"],
        "gyro_bias_rad_s": rng.normal(0, RANGES["gyro_bias_sd_rad_s"], 3).tolist(),
    }


def simulate(sig, start, p, rng):
    """Mốc k của mẫu (trước khi bỏ hai đầu) ứng với vị trí start + k·r trong đoạn gốc."""
    r, a = p["cadence"], p["amplitude"]
    rate = RANGES["phone_rate_hz"]
    t = np.arange(int(np.ceil((N_LONG - 1) / dsp.FS * rate)) + 2) / rate
    t = t + rng.normal(0, RANGES["jitter_sd_ms"] / 1000, t.size)
    t -= t[0]
    v = CubicSpline(np.arange(sig.shape[1]), sig, axis=1)(start + t * dsp.FS * r)
    rot = rotation(np.array(p["rotation_axis"]), p["rotation_deg"])
    grav = rot @ (v[6:9] - v[:3])
    total = grav + rot @ v[:3] * a * r ** 2 + rng.normal(0, p["acc_noise_sd_g"], grav.shape)
    gyro = rot @ v[3:6] * a * r + rng.normal(0, p["gyro_noise_sd_rad_s"], grav.shape) + np.array(p["gyro_bias_rad_s"])[:, None]
    y = dsp.denoise(dsp.resample(t * 1000, np.vstack([total, gyro, grav]).T)).T[:, MARGIN:MARGIN + dsp.WIN]
    # body_acc = total_acc − trọng lực, nên nhiễu gia tốc có mặt ở cả hai như trên cảm biến thật
    return np.vstack([y[:3] - y[6:9], y[3:6], y[:3]]).astype(np.float32)


def build(raw, seed):
    segs = [s for sp, d in raw.items() for s in stretches(sp, *d) if s["n"] >= MIN_WINDOWS and s["subject"] not in EXCLUDED]
    used = {(s["split"], s["first"]): [] for s in segs}      # các khoảng mốc gốc không được chạm vào nữa
    for sp, row in bundled_rows(raw):
        for s in segs:
            if s["split"] == sp and s["first"] <= row < s["first"] + s["n"]:
                b = 64 * (row - s["first"])
                used[sp, s["first"]].append((b, b + dsp.WIN - 1))
    rng = np.random.default_rng(seed)
    people = sorted({s["subject"] for s in segs})
    load_of = dict.fromkeys(people, 0)
    out = {k: [] for k in ("x", "y", "subject", "source_split", "source_index")}
    params = []
    for label, count in enumerate(COUNTS):
        # mỗi lớp lấy những người đang ít mẫu nhất, hòa thì bốc thăm: mỗi người nhiều nhất một mẫu mỗi lớp
        tie = rng.permutation(len(people))
        chosen = sorted(range(len(people)), key=lambda i: (load_of[people[i]], tie[i]))
        chosen = [people[i] for i in chosen if any(s["subject"] == people[i] and s["label"] == label for s in segs)][:count]
        if len(chosen) < count:
            raise SystemExit(f"Lớp {label} chỉ có {len(chosen)} người đủ điều kiện, cần {count}.")
        for person in chosen:
            pool = [s for s in segs if s["subject"] == person and s["label"] == label]
            for _ in range(1000):
                s = pool[rng.integers(len(pool))]
                w = int(rng.integers(s["n"]))
                p = draw(rng, label)
                center = 64 * w + (dsp.WIN - 1) / 2 + p["shift_samples"]
                start = center - (N_LONG - 1) / 2 * p["cadence"]
                end = start + (N_LONG + 2) * p["cadence"]
                busy = used[s["split"], s["first"]]
                if start >= 0 and end <= s["sig"].shape[1] - 1 and all(end < b or start > e for b, e in busy):
                    break
            else:
                raise SystemExit(f"Không còn đoạn trống cho người {person}, lớp {label}.")
            busy.append((start, end))
            load_of[person] += 1
            i = len(params)
            out["x"].append(simulate(s["sig"], start, p, np.random.default_rng([seed, i])))
            for k, v in (("y", label), ("subject", person), ("source_split", s["split"]), ("source_index", s["first"] + w)):
                out[k].append(v)
            params.append({"i": i, "stretch_first_index": s["first"], "stretch_windows": s["n"],
                           "stretch_start_sample": float(start), "stretch_end_sample": float(end), **p})
    info = {"simulated": True, "note": "Mô phỏng từ UCI-HAR, không phải bản ghi điện thoại thật, không dùng để huấn luyện.",
            "seed": seed, "ranges": RANGES, "margin_samples": MARGIN, "excluded_subjects": list(EXCLUDED), "samples": params}
    return {
        "x": np.stack(out["x"]),
        "y": np.array(out["y"], np.int64),
        "subject": np.array(out["subject"], np.int64),
        "source_split": np.array(out["source_split"], "<U5"),
        "source_index": np.array(out["source_index"], np.int64),
        "params_json": np.array(json.dumps(info, ensure_ascii=False)),
    }


# ---------------------------------------------------------------- kiểm tra
def verify(d, raw):
    """In số đo thật và trả về danh sách lỗi. Đối chiếu lại với cửa sổ gốc qua source_split, source_index."""
    x, y = d["x"].astype(float), d["y"]
    n = len(x)
    params = json.loads(str(d["params_json"]))["samples"]
    bad = []

    def check(ok, text):
        print(f"   [{'đạt' if ok else 'LỖI'}] {text}")
        if not ok:
            bad.append(text)

    check(d["x"].shape == (sum(COUNTS), 9, dsp.WIN) and d["x"].dtype == np.float32, f"x {d['x'].shape} {d['x'].dtype}")
    check(tuple(np.bincount(y, minlength=6)) == COUNTS, f"số mẫu mỗi lớp {np.bincount(y, minlength=6).tolist()}")
    people, per = np.unique(d["subject"], return_counts=True)
    check(not set(people.tolist()) & set(EXCLUDED), f"{len(people)} người, {per.min()}-{per.max()} mẫu mỗi người: {people.tolist()}")
    print(f"       phần gốc: {dict(zip(*[v.tolist() for v in np.unique(d['source_split'], return_counts=True)]))}")
    check(bool(np.isfinite(x).all()) and np.abs(x).max() < 20, f"hữu hạn, |giá trị| lớn nhất {np.abs(x).max():.3f}")
    norm = np.linalg.norm(x[:, 6:].mean(2), axis=1)
    check(norm.min() > 0.7 and norm.max() < 1.4, f"chuẩn của total_acc trung bình: {norm.min():.3f} đến {norm.max():.3f} g")
    grav = x[:, 6:] - x[:, :3]
    gn = np.linalg.norm(grav, axis=1)
    src_grav = np.stack([raw[sp][0][i][6:] - raw[sp][0][i][:3] for sp, i in zip(d["source_split"], d["source_index"])])
    dev, src_dev = np.abs(gn - 1).max(), np.abs(np.linalg.norm(src_grav, axis=1) - 1).max()
    step, src_step = np.abs(np.diff(grav, axis=2)).max(), np.abs(np.diff(src_grav, axis=2)).max()
    check(dev < 0.3, f"| |total − body| − 1 g | lớn nhất {dev:.3f} g (cửa sổ gốc {src_dev:.3f})")
    check(step < 0.05, f"total − body đổi nhiều nhất {step:.4f} g mỗi mốc (cửa sổ gốc {src_step:.4f})")

    pairs = list(zip(d["source_split"].tolist(), d["source_index"].tolist()))
    check(len(set(pairs)) == n, f"{len(set(pairs))} cửa sổ gốc khác nhau")
    gap = min(np.abs(x[i + 1:] - x[i]).max((1, 2)).min() for i in range(n - 1))
    check(gap > 1e-3, f"hai mẫu giống nhau nhất vẫn lệch tối đa {gap:.4f}")
    check(all(raw[sp][1][i] == c and raw[sp][2][i] == s for (sp, i), c, s in zip(pairs, y, d["subject"])),
          "nhãn và người khớp với dòng gốc")

    # so nội dung: đếm mốc total_acc gốc của từng đoạn trùng với bất kỳ mốc nào trong 24 cửa sổ mẫu
    key = {tuple(v) for v in np.load(BUNDLED)["x"][:, 6:].transpose(0, 2, 1).reshape(-1, 3).astype(np.float32).tolist()}
    same, taken = 0, []
    rows, err = {k: [] for k in ("body_acc", "body_gyro", "total_acc")}, {k: [] for k in ("body_acc", "body_gyro", "total_acc")}
    for i, ((sp, row), p) in enumerate(zip(pairs, params)):
        first, a, b = p["stretch_first_index"], p["stretch_start_sample"], p["stretch_end_sample"]
        raw_x = raw[sp][0][first:first + p["stretch_windows"]]
        sig = np.concatenate([raw_x[0]] + [w[:, 64:] for w in raw_x[1:]], 1)
        used = sig[6:, int(np.floor(a)):int(np.ceil(b)) + 1].T.astype(np.float32)
        same += sum(tuple(v) in key for v in used.tolist())
        taken.append((sp, first, a, b))
        # vị trí từng mốc của mẫu trong cửa sổ gốc, chỉ so phần nằm trong cửa sổ đó
        pos = a + (MARGIN + np.arange(dsp.WIN)) * p["cadence"] - 64 * (row - first)
        m = (pos >= 0) & (pos <= dsp.WIN - 1)
        ref = CubicSpline(np.arange(dsp.WIN), raw[sp][0][row], axis=1)(pos[m])
        for k, name in enumerate(rows):
            u, v = x[i, 3 * k:3 * k + 3, m].T, ref[3 * k:3 * k + 3]
            rows[name].append(np.corrcoef(u.ravel(), v.ravel())[0, 1])
            err[name].append(np.sqrt(((u - v) ** 2).mean()))
    check(same == 0, f"{same} mốc gốc trùng với 24 cửa sổ mẫu đi kèm")
    clash = sum(p[:2] == q[:2] and p[2] <= q[3] and q[2] <= p[3] for i, p in enumerate(taken) for q in taken[:i])
    check(clash == 0, f"{clash} cặp mẫu dùng chung đoạn gốc")

    print("\n   So với cửa sổ gốc source_index (phần chồng nhau, không bù xoay, biên độ, trễ lọc): tương quan trung vị / RMSE trung bình")
    print(f"     {'':<16} body_acc (g)     body_gyro (rad/s)  total_acc (g)")
    for c, name in enumerate(NAMES):
        m = y == c
        print(f"     {name:<16} " + "    ".join(f"{np.median(np.array(rows[k])[m]):+.3f} / {np.mean(np.array(err[k])[m]):.4f}" for k in rows))
    return bad


def same_data(a, b):
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Tạo 100 cửa sổ mô phỏng từ UCI-HAR (không phải bản ghi điện thoại thật).")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true", help="ghi đè tệp đã có")
    args = ap.parse_args()
    if args.out.suffix != ".npz":
        raise SystemExit("Tên tệp ra phải kết thúc bằng .npz.")
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} đã có. Thêm --force nếu muốn ghi đè.")

    raw = {sp: load(sp) for sp in ("train", "test")}
    d = build(raw, args.seed)
    print(f"MÔ PHỎNG từ UCI-HAR, seed {args.seed} (không phải bản ghi điện thoại thật, không dùng để huấn luyện)")
    bad = verify(d, raw)
    if not same_data(d, build(raw, args.seed)):
        bad.append("chạy hai lần ra kết quả khác nhau")
    if bad:
        raise SystemExit("Không ghi tệp vì: " + "; ".join(bad))
    print("\n   [đạt] tạo hai lần cho kết quả giống hệt")
    np.savez_compressed(args.out, **d)
    with np.load(args.out, allow_pickle=False) as f:
        if not same_data(d, {k: f[k] for k in f.files}):
            raise SystemExit("Tệp vừa ghi đọc lại không khớp.")
    print(f"Đã ghi {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
