"""Đối chiếu phone/dsp.py với dữ liệu gốc UCI-HAR. Chạy: python tools/doi_chieu_uci_har.py

1. Nối các cửa sổ chồng 50% thành tín hiệu liên tục, tách trọng lực lại và so với body_acc của UCI-HAR.
2. MÔ PHỎNG (không phải điện thoại thật): biến tín hiệu đó thành dữ liệu kiểu DeviceMotion (m/s², độ/s, đảo dấu
   như iPhone, 60 Hz có rung thời gian), chạy cả quy trình rồi so dự đoán với cửa sổ gốc.
Chỉ đọc dữ liệu, không huấn luyện, không chỉnh tham số.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from phone import dsp  # noqa: E402

DATA = ROOT / "CoTMix" / "UCI-HAR Dataset"
SIGNALS = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]


def load_test():
    import pandas as pd
    base = DATA / "test"
    x = np.stack([pd.read_csv(base / "Inertial Signals" / f"{s}_test.txt", sep=r"\s+", header=None).to_numpy() for s in SIGNALS], 1)
    return x, np.loadtxt(base / "y_test.txt", int) - 1


def continuous(x, y):
    """Các đoạn liên tục: nửa sau cửa sổ trước trùng nửa đầu cửa sổ sau."""
    out, s = [], 0
    for i in range(1, len(x) + 1):
        if i == len(x) or not np.allclose(x[i - 1][6:, 64:], x[i][6:, :64], atol=1e-6):
            out.append((np.concatenate([x[s]] + [w[:, 64:] for w in x[s + 1:i]], 1), int(y[s])))
            s = i
    return out


def simulate(sig, rng, rate=60.0):
    """9 kênh 50 Hz → số đo thô kiểu iOS: gia tốc ngược dấu, alpha, beta, gamma = x, y, z."""
    t0 = np.arange(sig.shape[1]) / dsp.FS
    t = np.arange(0, t0[-1], 1 / rate)
    t = np.sort(np.clip(t + rng.normal(0, 0.001, t.size), 0, t0[-1]))
    v = CubicSpline(t0, sig[3:9], axis=1)(t)
    gyro = np.rad2deg(v[:3])
    return t * 1000, -(v[3:] * dsp.G).T, gyro.T


CALIB = {"acc_sign": -1, "gyro_order": [0, 1, 2], "gyro_sign": [1, 1, 1], "gyro_unit": "deg/s"}


def main():
    import app
    x, y = load_test()
    segs = continuous(x, y)
    long = [c for c, _ in segs if c.shape[1] >= 800]
    print(f"UCI-HAR test: {len(x)} cửa sổ, {len(segs)} đoạn liên tục, {len(long)} đoạn từ 16 giây")
    print("\n1. Sai số body_acc (RMSE, g) so với UCI-HAR, bỏ 3 giây đầu cuối")
    for order in (2, 3, 4):
        sos = butter(order, 0.3, fs=50, output="sos")
        zi = sosfilt_zi(sos)[:, None, :]
        err = {"một chiều": [], "hai chiều": []}
        for c in long:
            tot = c[6:9]
            one = sosfilt(sos, tot, axis=1, zi=zi * tot[:, 0][None, :, None])[0]
            for k, g in (("một chiều", one), ("hai chiều", sosfiltfilt(sos, tot, axis=1))):
                err[k].append(((tot - g - c[:3])[:, 150:-150] ** 2).mean())
        print(f"   bậc {order}: " + ", ".join(f"{k} {np.sqrt(np.mean(v)):.4f}" for k, v in err.items()))

    print("\n2. MÔ PHỎNG điện thoại từ đoạn UCI-HAR dài 15 giây trở lên (60 Hz, ngược dấu)")
    rng = np.random.default_rng(0)
    rows = []
    for c, lab in segs:
        if c.shape[1] < 751:
            continue
        c = c[:, :751]
        out = dsp.process(*simulate(c, rng), CALIB)
        ref = dsp.make_windows(c[:, 75:75 + out["x9"].shape[1]])
        err = np.sqrt(((out["x9"] - c[:, 75:75 + out["x9"].shape[1]]) ** 2).mean(1))
        pa = np.mean([app.predict_probs(w)[0] for w in out["windows"]], 0).argmax()
        pb = np.mean([app.predict_probs(w)[0] for w in ref], 0).argmax()
        rows.append((lab, pa, pb, *err))
    r = np.array(rows)
    print(f"   {len(r)} đoạn. Cùng dự đoán với cửa sổ gốc: {(r[:, 1] == r[:, 2]).mean():.1%}")
    print(f"   Đúng nhãn: qua quy trình điện thoại {(r[:, 1] == r[:, 0]).mean():.1%}, cửa sổ gốc {(r[:, 2] == r[:, 0]).mean():.1%}")
    for i, c in enumerate(app.CLASSES):
        m = r[:, 0] == i
        if m.any():
            print(f"     {c['vi']:<20} {int(m.sum()):3d} đoạn, qua quy trình {(r[m, 1] == i).mean():.0%}, gốc {(r[m, 2] == i).mean():.0%}")
        else:
            print(f"     {c['vi']:<20}   0 đoạn đủ 15 giây")
    print("   RMSE 9 kênh:", dict(zip(SIGNALS, np.sqrt((r[:, 3:] ** 2).mean(0)).round(4))))


if __name__ == "__main__":
    main()
