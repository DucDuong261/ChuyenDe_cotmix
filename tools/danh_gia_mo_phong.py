"""Chạy mô hình trên bộ mẫu MÔ PHỎNG từ UCI-HAR. Chạy: python tools/danh_gia_mo_phong.py [--npz TỆP] [--out THƯ_MỤC]

Mỗi cửa sổ đi qua app.predict_probs, đúng đường mà người dùng nhận được, gồm cả kiểm tra an toàn.
Cửa sổ bị kiểm tra an toàn từ chối được tính là SAI. Nếu có dữ liệu UCI-HAR gốc thì chạy thêm cửa sổ gốc
của từng mẫu để so sánh. Chỉ đọc mô hình: không huấn luyện, không đổi trọng số, không chỉnh tham số.

Ghi ra: ket_qua.json, du_doan.csv, BAO_CAO.md. Không ghi thời gian chạy nên chạy lại cho tệp giống hệt.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NPZ = ROOT / "CoTMix" / "samples" / "uci_har_simulated_100.npz"
OUT = ROOT / "evidence" / "mo_phong_100"
RAW = ROOT / "CoTMix" / "UCI-HAR Dataset"
SIGNALS = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]
REJECTED = -1  # "dự đoán" của cửa sổ bị kiểm tra an toàn từ chối


# ------------------------------------------------------------ đọc dữ liệu
def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in ("x", "y", "subject", "source_split", "source_index", "params_json")}
    n = len(d["x"])
    if not n or d["x"].shape != (n, 9, 128):
        raise ValueError(f"x phải có dạng (N, 9, 128) với N > 0, tệp có {d['x'].shape}.")
    for k in ("y", "subject", "source_split", "source_index"):
        if d[k].shape != (n,):
            raise ValueError(f"{k} phải có dạng ({n},), tệp có {d[k].shape}.")
    if d["y"].min() < 0 or d["y"].max() > 5:
        raise ValueError("Nhãn phải nằm trong 0..5.")
    if not set(d["source_split"].tolist()) <= {"train", "test"}:
        raise ValueError("source_split chỉ được là 'train' hoặc 'test'.")
    d["params"] = json.loads(str(d.pop("params_json")))
    return d


def _raw_files(raw, split):
    return [raw / split / "Inertial Signals" / f"{s}_{split}.txt" for s in SIGNALS]


def load_originals(d, raw=RAW):
    """Cửa sổ UCI-HAR gốc của từng mẫu, hoặc None nếu không có bộ dữ liệu. Chỉ đọc đúng các dòng cần dùng."""
    raw = Path(raw)
    splits = sorted(set(d["source_split"].tolist()))
    needed = [p for s in splits for p in (*_raw_files(raw, s), raw / s / f"y_{s}.txt", raw / s / f"subject_{s}.txt")]
    if not all(p.is_file() for p in needed):
        return None
    out = np.empty(d["x"].shape, np.float32)
    for s in splits:
        at = np.flatnonzero(d["source_split"] == s)
        rows = d["source_index"][at]
        y = np.loadtxt(raw / s / f"y_{s}.txt", int, ndmin=1) - 1
        who = np.loadtxt(raw / s / f"subject_{s}.txt", int, ndmin=1)
        if rows.min() < 0 or rows.max() >= len(y):
            raise ValueError(f"source_index nằm ngoài tập {s}.")
        bad = at[(y[rows] != d["y"][at]) | (who[rows] != d["subject"][at])]
        if len(bad):
            raise ValueError(f"Nhãn hoặc mã người không khớp cửa sổ gốc ở các mẫu {bad.tolist()}.")
        want = set(rows.tolist())
        for c, path in enumerate(_raw_files(raw, s)):
            with open(path, encoding="ascii") as f:
                got = {i: np.array(line.split(), dtype=np.float32) for i, line in enumerate(f) if i in want}
            for k, r in zip(at, rows.tolist()):
                out[k, c] = got[r]
    return out


# ------------------------------------------------------------ chạy mô hình
def run_model(x, predict):
    """Từng cửa sổ qua predict (app.predict_probs). ValueError là do kiểm tra an toàn từ chối."""
    rows = []
    for w in x:
        try:
            probs, flag = predict(w)
            k = int(np.argmax(probs))
            rows.append({"pred": k, "prob": float(probs[k]), "suspicious": bool(flag), "reason": ""})
        except ValueError as exc:
            rows.append({"pred": REJECTED, "prob": None, "suspicious": False, "reason": str(exc)})
    return rows


# ------------------------------------------------------------ thống kê
def wilson(k, n, z=1.959963984540054):
    p, z2 = k / n, z * z
    mid, half = p + z2 / (2 * n), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return [round(max(0.0, (mid - half) / (1 + z2 / n)), 6), round(min(1.0, (mid + half) / (1 + z2 / n)), 6)]


def score(y, rows, subject, keys):
    """Cửa sổ bị từ chối vẫn nằm trong mẫu số: sai trong accuracy, bỏ sót trong recall và F1.

    Macro-F1 lấy trung bình trên các lớp có mặt trong nhãn thật hoặc dự đoán, như phone/store.py."""
    y, pred, n_cls = np.asarray(y), np.array([r["pred"] for r in rows]), len(keys)
    flag, ok = np.array([r["suspicious"] for r in rows]), pred == y
    cm = np.zeros((n_cls, n_cls), int)
    for a, b in zip(y, pred):
        if b != REJECTED:
            cm[a, b] += 1
    per = []
    for i, key in enumerate(keys):
        sup, tp = int((y == i).sum()), int(cm[i, i])
        den = sup + int(cm[:, i].sum())
        per.append({"key": key, "support": sup, "correct": tp, "rejected": int(((y == i) & (pred == REJECTED)).sum()),
                    "recall": round(tp / sup, 6) if sup else None, "f1": round(2 * tp / den, 6) if den else None})
    f1 = [2 * cm[i, i] / (p["support"] + cm[:, i].sum()) for i, p in enumerate(per) if p["f1"] is not None]
    people = []
    for s in np.unique(subject):
        m = subject == s
        people.append({"subject": int(s), "n": int(m.sum()), "correct": int(ok[m].sum()), "accuracy": round(float(ok[m].mean()), 6)})
    return {
        "n": len(y), "correct": int(ok.sum()), "accuracy": round(float(ok.mean()), 6), "wilson95": wilson(int(ok.sum()), len(y)),
        "macro_f1": round(float(np.mean(f1)), 6), "rejected": int((pred == REJECTED).sum()),
        "suspicious": int(flag.sum()), "suspicious_wrong": int((flag & ~ok).sum()),
        "confusion": cm.tolist(), "per_class": per, "by_person": people,
    }


def compare(y, sim, org):
    a, b, y = np.array([r["pred"] for r in org]), np.array([r["pred"] for r in sim]), np.asarray(y)
    return {"changed": int((a != b).sum()), "right_to_wrong": int(((a == y) & (b != y)).sum()),
            "wrong_to_right": int(((a != y) & (b == y)).sum()), "wrong_to_other_wrong": int(((a != y) & (b != y) & (a != b)).sum())}


def evaluate(npz, app, raw=RAW):
    """Trả (kết quả cho ket_qua.json, các dòng cho du_doan.csv)."""
    if app.model is None:
        raise RuntimeError(f"Không nạp được mô hình: {app.model_error}")
    npz, keys = Path(npz), [c["key"] for c in app.CLASSES]
    weights = app.sha256_file(app.MODEL_PT_PATH)
    d = load_npz(npz)
    y, who = d["y"], d["subject"]
    originals = load_originals(d, raw)
    sim = run_model(d["x"], app.predict_probs)
    org = None if originals is None else run_model(originals, app.predict_probs)
    if app.sha256_file(app.MODEL_PT_PATH) != weights:
        raise RuntimeError("Tệp trọng số bị thay đổi trong lúc đánh giá.")
    res = {
        "du_lieu": {
            "tep": npz.name, "sha256": app.sha256_file(npz), "so_mau": len(y), "so_nguoi": len(np.unique(who)),
            "so_cua_so_goc_khac_nhau": len(set(zip(d["source_split"].tolist(), d["source_index"].tolist()))),
            "seed": d["params"].get("seed"), "nguoi_da_loai": d["params"].get("excluded_subjects"),
        },
        "mo_hinh": {"tep": Path(app.MODEL_PT_PATH).name, "sha256": weights, "khop_integrity_json": app.check_integrity(app.MODEL_PT_PATH)[1] == "ok"},
        "mo_phong": score(y, sim, who, keys),
        "goc": None if org is None else score(y, org, who, keys),
        "so_sanh": None if org is None else compare(y, sim, org),
    }
    name = lambda k: "tu_choi" if k == REJECTED else keys[k]  # noqa: E731
    prob = lambda r: "" if r["prob"] is None else f"{r['prob']:.4f}"  # noqa: E731
    table = []
    for i, r in enumerate(sim):
        row = {"mau": i, "nhan_that": keys[y[i]], "du_doan": name(r["pred"]), "xac_suat": prob(r), "dang_ngo": int(r["suspicious"]),
               "dung": int(r["pred"] == y[i]), "nguoi": int(who[i]), "tap_goc": str(d["source_split"][i]),
               "dong_goc": int(d["source_index"][i]), "ly_do_tu_choi": r["reason"]}
        if org is not None:
            row.update(goc_du_doan=name(org[i]["pred"]), goc_xac_suat=prob(org[i]), goc_dung=int(org[i]["pred"] == y[i]))
        table.append(row)
    return res, table


# ------------------------------------------------------------ báo cáo
def report(res, table, names):
    pct = lambda v: "không có" if v is None else f"{v:.1%}"  # noqa: E731
    data, sim, org, diff = res["du_lieu"], res["mo_phong"], res["goc"], res["so_sanh"]
    sets = [("Mô phỏng", sim)] + ([("Cửa sổ gốc", org)] if org else [])
    out = []

    def tab(head, rows):
        out.extend(["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)] + [""])

    out += [f"# Chạy mô hình trên {data['so_mau']} mẫu mô phỏng từ UCI-HAR", "",
            "## Đọc trước", "",
            "- Đây là dữ liệu MÔ PHỎNG, biến đổi từ các cửa sổ của UCI-HAR. Đây không phải bản ghi từ điện thoại thật.",
            "- Kết quả không phải bằng chứng mới, độc lập về độ chính xác trên điện thoại thật.",
            "- Trọng số giữ nguyên. Không huấn luyện, không chỉnh tham số.",
            "- Mỗi cửa sổ đi qua `app.predict_probs`, gồm cả kiểm tra an toàn. Cửa sổ bị từ chối được tính là sai.", "",
            "## Dữ liệu và mô hình", "",
            f"- Tệp mẫu: `{data['tep']}`, SHA-256 `{data['sha256']}`",
            f"- {data['so_mau']} mẫu, {data['so_nguoi']} người, lấy từ {data['so_cua_so_goc_khac_nhau']} cửa sổ gốc khác nhau. Seed: {data['seed']}.",
            f"- Người đã loại khi tạo mẫu: {', '.join(map(str, data['nguoi_da_loai'] or [])) or 'không ghi'}.",
            f"- Mô hình: `{res['mo_hinh']['tep']}`, SHA-256 `{res['mo_hinh']['sha256']}`, "
            + ("khớp `integrity.json`." if res["mo_hinh"]["khop_integrity_json"] else "KHÔNG đối chiếu được với `integrity.json`."), "",
            "## Kết quả chung", ""]
    tab(["Chỉ số", *(t for t, _ in sets)], [
        ["Đúng / tổng", *(f"{r['correct']}/{r['n']}" for _, r in sets)],
        ["Accuracy", *(pct(r["accuracy"]) for _, r in sets)],
        ["Khoảng Wilson 95%", *(f"{pct(r['wilson95'][0])} đến {pct(r['wilson95'][1])}" for _, r in sets)],
        ["Macro-F1", *(f"{r['macro_f1']:.4f}" for _, r in sets)],
        ["Bị kiểm tra an toàn từ chối", *(r["rejected"] for _, r in sets)],
        ["Bị gắn cờ đáng ngờ", *(r["suspicious"] for _, r in sets)],
        ["Trong đó dự đoán sai", *(r["suspicious_wrong"] for _, r in sets)],
    ])
    out += ["Khoảng Wilson coi các mẫu là độc lập. Nhiều mẫu ở đây đến từ cùng một người nên sai số thật có thể lớn hơn.", ""]
    if org:
        out += [f"So với cửa sổ gốc, dự đoán thay đổi ở {diff['changed']}/{data['so_mau']} mẫu: {diff['right_to_wrong']} đúng thành sai, "
                f"{diff['wrong_to_right']} sai thành đúng, {diff['wrong_to_other_wrong']} sai sang kiểu sai khác.",
                "Mẫu mô phỏng được tạo từ chính cửa sổ gốc nên hai cột không độc lập với nhau.", ""]
    else:
        out += ["Không có bộ dữ liệu UCI-HAR gốc trên máy chạy nên bỏ qua phần so sánh với cửa sổ gốc.", ""]

    out += ["## Từng lớp", ""]
    tab(["Lớp", *(f"{t}: {c}" for t, _ in sets for c in ("đúng / tổng", "recall", "F1"))], [
        [names[i], *(v for _, r in sets for p in [r["per_class"][i]]
                     for v in (f"{p['correct']}/{p['support']}", pct(p["recall"]), "không có" if p["f1"] is None else f"{p['f1']:.4f}"))]
        for i in range(len(names))])

    out += ["## Lớp yếu", "", f"Các lớp có recall thấp hơn accuracy chung ({pct(sim['accuracy'])}) trên mẫu mô phỏng, yếu nhất trước:", ""]
    weak = sorted((p["recall"], i) for i, p in enumerate(sim["per_class"]) if p["recall"] is not None and p["recall"] < sim["accuracy"])
    for _, i in weak:
        p, row = sim["per_class"][i], sim["confusion"][i]
        miss = [f"{row[j]} thành {names[j]}" for j in sorted(range(len(row)), key=lambda j: (-row[j], j)) if j != i and row[j]]
        miss += [f"{p['rejected']} bị từ chối"] if p["rejected"] else []
        out.append(f"- **{names[i]}**: recall {pct(p['recall'])} ({p['correct']}/{p['support']}). Sai: {', '.join(miss)}.")
    out += ([] if weak else ["- Không có lớp nào."]) + [""]

    out += ["## Ma trận nhầm lẫn", "", "Hàng là nhãn thật, cột là dự đoán.", ""]
    for t, r in sets:
        out += [f"### {t}", ""]
        tab(["Nhãn thật", *names, "Bị từ chối"], [[names[i], *row, r["per_class"][i]["rejected"]] for i, row in enumerate(r["confusion"])])

    out += ["## Theo người", "", "Mỗi người có ít mẫu nên con số từng người dao động mạnh.", ""]
    tab(["Người", *(f"{t}: {c}" for t, _ in sets for c in ("đúng / tổng", "accuracy"))], [
        [ps[0]["subject"], *(v for p in ps for v in (f"{p['correct']}/{p['n']}", pct(p["accuracy"])))]
        for ps in zip(*(r["by_person"] for _, r in sets))])

    refused = [r for r in table if r["du_doan"] == "tu_choi"]
    if refused:
        out += ["## Mẫu bị từ chối", "", *(f"- Mẫu {r['mau']} ({r['nhan_that']}): {r['ly_do_tu_choi']}" for r in refused), ""]
    out += ["Kết quả từng mẫu nằm trong `du_doan.csv`. Chạy lại: `python tools/danh_gia_mo_phong.py`.", ""]
    return "\n".join(out)


def write_all(out, res, table, names):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("ket_qua.json", json.dumps(res, ensure_ascii=False, indent=2) + "\n"), ("BAO_CAO.md", report(res, table, names))):
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    with open(out / "du_doan.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Chạy mô hình trên bộ mẫu mô phỏng từ UCI-HAR.")
    ap.add_argument("--npz", type=Path, default=NPZ)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--raw", type=Path, default=RAW, help="thư mục UCI-HAR gốc, thiếu thì bỏ qua phần so sánh")
    a = ap.parse_args(argv)
    if not a.npz.is_file():
        ap.error(f"không thấy tệp {a.npz}")
    sys.path.insert(0, str(ROOT))
    import app
    res, table = evaluate(a.npz, app, a.raw)
    write_all(a.out, res, table, [c["vi"] for c in app.CLASSES])
    for title, r in (("Mô phỏng", res["mo_phong"]), ("Cửa sổ gốc", res["goc"])):
        if r:
            print(f"{title}: đúng {r['correct']}/{r['n']} ({r['accuracy']:.1%}), macro-F1 {r['macro_f1']:.4f}, "
                  f"từ chối {r['rejected']}, đáng ngờ {r['suspicious']}")
        else:
            print(f"{title}: bỏ qua, không có bộ dữ liệu UCI-HAR")
    print(f"Đã ghi vào {a.out}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
