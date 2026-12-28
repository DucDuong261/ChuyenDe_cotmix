"""Unit test cho phone/dsp.py và phone/store.py. Tín hiệu ở đây là tín hiệu tổng hợp, không phải điện thoại thật."""
import json

import numpy as np
import pytest

from phone import dsp
from phone.store import Store, metrics

IDENT = {"acc_sign": 1, "gyro_order": [0, 1, 2], "gyro_sign": [1, 1, 1], "gyro_unit": "deg/s"}
KEYS = ["walk", "upstairs", "downstairs", "sit", "stand", "lie"]
CH = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]


def times(seconds=15.02, rate=60.0, jitter=1.0, seed=0):
    t = np.arange(0, seconds, 1 / rate) * 1000
    return np.sort(t + np.random.default_rng(seed).uniform(-jitter, jitter, t.size))


def tone_gain(fn, f, n=2000):
    t = np.arange(n) / dsp.FS
    y = fn(np.sin(2 * np.pi * f * t)[:, None])[:, 0]
    return y[n // 2:].std() / np.sqrt(0.5)


# ------------------------------------------------------------ đổi đơn vị
def test_units():
    assert np.allclose(dsp.ms2_to_g([9.80665, -19.6133]), [1, -2])
    assert np.allclose(dsp.deg_to_rad([180, -90]), [np.pi, -np.pi / 2])


# ------------------------------------------------------------ nội suy
@pytest.mark.parametrize("rate", [60.0, 100.0, 62.5])
def test_resample_exact_50hz(rate):
    t = times(rate=rate)
    grid = np.arange(0, (t[-1] - t[0]) / 1000, 1 / 50)
    f = lambda s: np.stack([np.sin(2 * np.pi * 2 * s), np.cos(2 * np.pi * 7 * s)], 1)  # noqa: E731
    out = dsp.resample(t, f((t - t[0]) / 1000))
    assert abs(len(out) - len(grid)) <= 1
    n = min(len(out), len(grid))
    assert np.abs(out[20:n - 20] - f(grid[:n])[20:n - 20]).max() < 0.02


def test_duplicate_and_backward_timestamps():
    t = np.arange(20) * 16.0
    a = np.zeros((20, 3))
    t2 = t.copy(); t2[5] = t2[4]
    assert dsp.clean_samples(t2, a, a)[0].size == 19
    burst = np.sort(np.r_[t, t[8] + [0.1, 0.2, 0.3, 1.0]])       # trình duyệt dồn sự kiện sau khi khựng
    assert np.diff(dsp.clean_samples(burst, np.zeros((24, 3)), np.zeros((24, 3)))[0]).min() >= dsp.MIN_DT_MS
    t2[5] = t2[3]
    with pytest.raises(ValueError, match="chạy lùi"):
        dsp.clean_samples(t2, a, a)


@pytest.mark.parametrize("bad", [None, float("nan")])
def test_missing_gyro_rejected(bad):
    r = [[0.0, 0.0, bad]] * 20
    with pytest.raises(ValueError):
        dsp.clean_samples(list(range(20)), np.zeros((20, 3)), r)


def test_sample_loss_and_low_rate_rejected():
    t = times()
    a, r = np.tile([dsp.G, 0, 0], (t.size, 1)), np.zeros((t.size, 3))
    hole = (t < 6000) | (t > 6300)
    with pytest.raises(ValueError, match="Mất mẫu"):
        dsp.process(t[hole], a[hole], r[hole], IDENT)
    with pytest.raises(ValueError, match="quá thấp"):
        dsp.process(t[::2], a[::2], r[::2], IDENT)
    short = t < 10000
    with pytest.raises(ValueError, match="chỉ dài"):
        dsp.process(t[short], a[short], r[short], IDENT)


# ------------------------------------------------------------ lọc
def test_noise_filter_response():
    assert tone_gain(dsp.denoise, 1) == pytest.approx(1, abs=0.02)
    lowpass = lambda x: dsp._lowpass(dsp._SOS_NOISE, x, x[0])  # noqa: E731
    assert tone_gain(lowpass, 20) == pytest.approx(np.sqrt(0.5), abs=0.02)   # −3 dB đúng tại 20 Hz
    assert tone_gain(lowpass, 24) < 0.05


def test_median_removes_spike():
    x = np.zeros((100, 1)); x[50] = 5
    assert np.abs(dsp.denoise(x)).max() == 0


def test_gravity_split():
    assert tone_gain(dsp.gravity, 0.3) == pytest.approx(np.sqrt(0.5), abs=0.05)
    t = np.arange(1500) / 50
    total = np.stack([1 + 0.3 * np.sin(2 * np.pi * 2 * t), np.zeros_like(t), np.zeros_like(t)], 1)
    g = dsp.gravity(total)
    assert np.abs(g[200:, 0] - 1).max() < 0.01
    assert (total - g)[200:, 0].std() == pytest.approx(0.3 / np.sqrt(2), rel=0.02)


# ------------------------------------------------------------ cắt cửa sổ
def test_windows():
    x = np.arange(9 * 601, dtype=float).reshape(9, 601)
    w = dsp.make_windows(x)
    assert w.shape == (8, 9, 128)
    assert np.array_equal(w[1][:, :64], w[0][:, 64:])
    assert np.array_equal(w[3], x[:, 192:320].astype(np.float32))
    assert dsp.make_windows(x[:, :128]).shape[0] == 1
    with pytest.raises(ValueError):
        dsp.make_windows(x[:, :127])


# ------------------------------------------------------------ toàn bộ quy trình
def test_standing_still_has_1g_on_x_and_zero_gyro():
    rng = np.random.default_rng(1)
    t = times()
    acc = np.tile([dsp.G, 0, 0], (t.size, 1)) + rng.normal(0, 0.03, (t.size, 3))
    out = dsp.process(t, acc, rng.normal(0, 0.2, (t.size, 3)), IDENT)
    x = out["x9"]
    assert x[6].mean() == pytest.approx(1, abs=0.01)
    assert np.abs(x[7:9].mean(1)).max() < 0.01
    assert np.abs(x[:3]).max() < 0.02 and np.abs(x[3:6]).max() < 0.02
    assert dsp.wear_check(x, "stand")["ok"] and not dsp.wear_check(x, "lie")["ok"]
    assert out["windows"].shape == (8, 9, 128) and out["windows"].dtype == np.float32


def test_channel_order_and_trim():
    t = times(jitter=0)
    s = t / 1000
    acc = np.stack([dsp.G * (1 + 0.1 * np.sin(2 * np.pi * 2 * s)), 0 * s, 0 * s], 1)
    rot = np.stack([0 * s, 0 * s, np.rad2deg(np.sin(2 * np.pi * 1 * s))], 1)
    x = dsp.process(t, acc, rot, IDENT)["x9"]
    assert x.std(1).argsort()[-3:].tolist().count(5) == 1 and x[5].std() == pytest.approx(0.707, abs=0.03)
    assert x[0].std() == pytest.approx(0.0707, abs=0.005) and abs(x[0].mean()) < 0.01
    assert np.allclose(x[[1, 2, 3, 4, 7, 8]], 0, atol=1e-6)
    assert x.shape[1] == int(np.floor(t[-1] / 1000 * 50 + 1e-6)) + 1 - 150


# ------------------------------------------------------------ hệ trục
def handling(acc_sign=1, order=(0, 1, 2), sign=(1, 1, 1), unit="deg/s", noise=0.05, seconds=8.0, amp=1.0, seed=2):
    """Động tác cất máy: xoay ba chiều theo động học vật rắn, có thêm gia tốc tay, đổi sang quy ước trình duyệt."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 500)
    s = np.arange(n) / 500
    w = amp * np.stack([1.6 * np.sin(1.9 * s), 1.3 * np.cos(1.3 * s + 1), 1.1 * np.sin(2.3 * s + 2)], 1)
    u = np.zeros((n, 3)); u[0] = [0, 0.7, 0.714]
    for i in range(1, n):
        m = u[i - 1] + np.cross(u[i - 1], w[i - 1]) / 1000
        u[i] = u[i - 1] + np.cross(m, w[i - 1]) / 500
        u[i] /= np.linalg.norm(u[i])
    k = np.arange(0, n, 8)
    hand = sum(noise * np.sin(2 * np.pi * f * s[k, None] + p) for f, p in ((0.8, [0, 1, 2]), (2.1, [3, 0, 1])))
    raw = np.zeros((k.size, 3))
    for axis in range(3):
        raw[:, order[axis]] = sign[axis] * w[k, axis]
    raw = (np.rad2deg(raw) if unit == "deg/s" else raw) + rng.normal(0, 0.01, raw.shape)
    return s[k] * 1000, acc_sign * dsp.G * (u[k] + hand), raw


def test_browser_convention():
    assert dsp.convention("Android 15") == IDENT
    for ios in ("iOS 18.2", "iPadOS"):
        assert dsp.convention(ios) == {**IDENT, "acc_sign": -1}


@pytest.mark.parametrize("os_name,acc_sign", [("Android 15", 1), ("iOS 18.2", -1)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_axis_agreement_confirms_convention(os_name, acc_sign, seed):
    assert dsp.axis_agreement(*handling(acc_sign, noise=0.1, seed=seed), dsp.convention(os_name)) == "match"


@pytest.mark.parametrize("kw", [{"order": (1, 2, 0)}, {"order": (1, 0, 2)}, {"sign": (1, -1, 1)}, {"sign": (-1, -1, -1)}, {"unit": "rad/s"}])
def test_axis_agreement_flags_other_conventions(kw):
    assert dsp.axis_agreement(*handling(**kw), IDENT) == "mismatch"


def test_axis_agreement_stays_silent_without_evidence():
    assert dsp.axis_agreement(*handling(amp=0.0), IDENT) == "unknown"
    assert dsp.axis_agreement(*handling(seconds=1.0), IDENT) == "unknown"
    t, a, r = handling()
    assert dsp.axis_agreement(t, a, np.random.default_rng(0).normal(0, 60, r.shape), IDENT) == "unknown"


# ------------------------------------------------------------ bỏ túi quần
# Máy dựng trong túi trước, màn hình hướng ra trước: x máy = trái, y máy = lên, z máy = trước (hệ thân: lên, trước, trái)
IN_POCKET = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]])


def spin(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@pytest.mark.parametrize("deg", [0, 20, 90, 180, 250])          # đầu máy lên, xuống, nằm ngang đều được
def test_pocket_rotation_recovers_body_axes(deg):
    device = spin(deg) @ IN_POCKET                               # hệ thân → hệ máy
    t = np.arange(0, 3000, 16.0)
    up = device @ [1, 0, 0]
    r = dsp.pocket_rotation(t, np.tile(up * dsp.G, (t.size, 1)), np.zeros((t.size, 3)), IDENT)
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-9) and np.linalg.det(r) == pytest.approx(1)
    ref = dsp.UCI_STAND_UP / np.linalg.norm(dsp.UCI_STAND_UP)
    assert np.allclose(r @ up, ref, atol=1e-9)
    assert (r @ device @ [0, 1, 0])[1] > 0.98 and (r @ device @ [0, 0, 1])[2] > 0.98


def test_pocket_recording_matches_hip_frame():
    t = times(jitter=0)
    s = t / 1000
    device = spin(200) @ IN_POCKET
    body_gyro = np.stack([0 * s, 0 * s, np.sin(2 * np.pi * s)], 1)  # đùi đung đưa quanh trục trái-phải
    acc, rot = np.tile(device @ [dsp.G, 0, 0], (t.size, 1)), np.rad2deg(body_gyro) @ device.T
    still = np.arange(0, 3000, 16.0)
    r = dsp.pocket_rotation(still, np.tile(device @ [dsp.G, 0, 0], (still.size, 1)), np.zeros((still.size, 3)), IDENT)
    x = dsp.process(t, acc, rot, IDENT, r)["x9"]
    assert x[6].mean() == pytest.approx(0.986, abs=0.01) and x[5].std() == pytest.approx(0.707, abs=0.03)
    assert x[3:5].std() < 0.12


def test_pocket_rotation_rejects_bad_calibration():
    t = np.arange(0, 3000, 16.0)
    z = np.zeros((t.size, 3))
    up = np.tile([0, dsp.G, 0], (t.size, 1))
    move = up + np.sin(t / 100)[:, None] * [0, 3, 0]
    for acc, msg in ((move, "chưa đứng yên"), (np.tile([0, 0, dsp.G], (t.size, 1)), "nằm ngửa"), (up * 0.5, "gần 1 g")):
        with pytest.raises(ValueError, match=msg):
            dsp.pocket_rotation(t, acc, z, IDENT)
    with pytest.raises(ValueError, match="Mất mẫu"):
        dsp.pocket_rotation(t[:60], up[:60], z[:60], IDENT)


def test_axis_map_applied():
    calib = {"acc_sign": -1, "gyro_order": [1, 2, 0], "gyro_sign": [1, -1, 1], "gyro_unit": "deg/s"}
    a, r = dsp.apply_axis_map([[-9.8, 1, 2]], [[10, 20, 30]], calib)
    assert a.tolist() == [[9.8, -1, -2]] and r.tolist() == [[20, -30, 10]]


# ------------------------------------------------------------ lưu trữ và chỉ số
def save(store, label="stand", person="P01", position="hip"):
    raw = {"t": [0, 16], "acc": [[1, 2, 3]] * 2, "rot": [[4, 5, 6]] * 2}
    return store.save_recording(raw, np.full((9, 130), 0.5), {
        "label": label, "person": person, "position": position, "device": {"model": "m", "os": "o", "ua": "u"},
        "stats": {"rate_hz": 60.0}, "wear": {"ok": True}})


def test_store_never_overwrites(tmp_path):
    s = Store(tmp_path, KEYS, CH)
    ids = {save(s) for _ in range(5)}
    assert len(ids) == 5
    rid = ids.pop()
    assert (s.dir_of(rid) / "raw.csv").read_text().splitlines()[1] == "0,1,2,3,4,5,6"
    assert s.windows_source(rid).shape == (9, 130)
    meta = json.loads((s.dir_of(rid) / "meta.json").read_text(encoding="utf-8"))
    assert meta["purpose"] == "test_only" and meta["created_at"]
    first = s.save_prediction(rid, {"pred": 1, "probs": [0, 1, 0, 0, 0, 0]})
    assert s.save_prediction(rid, {"pred": 4, "probs": [0, 0, 0, 0, 1, 0]}) == first
    with pytest.raises(ValueError):
        s.discard(rid, "đoán sai")                               # đã thấy kết quả thì không bỏ được
    with pytest.raises(FileExistsError):
        s._write(s.dir_of(rid) / "raw.csv", "x")
    for evil in ("../x", "..", "a/b", ""):
        with pytest.raises(KeyError):
            s.dir_of(evil)


def test_spline_does_not_overshoot_after_event_burst():
    t = times(jitter=0)
    t = t[(t < 5000) | (t > 5100)]
    k = np.searchsorted(t, 5100)
    t = np.sort(np.r_[t, t[k] + np.arange(1, 6) * 0.1])
    acc = np.tile([dsp.G, 0, 0], (t.size, 1)) + np.random.default_rng(4).normal(0, 0.3, (t.size, 3))
    x = dsp.process(t, acc, np.zeros((t.size, 3)), IDENT)["x9"]
    assert np.abs(x[6] - 1).max() < 0.2


def test_codes_reject_trailing_newline():
    from phone.store import ID_RE, PERSON_RE
    assert PERSON_RE.match("P01") and not PERSON_RE.match("P01\n") and not ID_RE.match("abc\n")


def test_prediction_is_never_read_half_written(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    s = Store(tmp_path, KEYS, CH)
    rid = save(s)
    with ThreadPoolExecutor(12) as pool:
        out = list(pool.map(lambda i: s.save_prediction(rid, {"pred": i % 6, "probs": [0.1] * 6, "pad": "x" * 50000}), range(48)))
    assert all(o == out[0] for o in out)
    assert not [f for f in s.dir_of(rid).iterdir() if f.name.startswith(".")]


def test_summary_counts_wrong_and_hides_nothing(tmp_path):
    s = Store(tmp_path, KEYS, CH)
    a, b, c, d = (save(s, k) for k in ("walk", "sit", "stand", "lie"))
    one = lambda i: {"pred": i, "probs": [float(j == i) for j in range(6)]}  # noqa: E731
    s.save_prediction(a, one(0)); s.save_prediction(b, one(4)); s.discard(c, "")
    e = save(s, "sit", position="pocket"); s.save_prediction(e, one(5))
    both = s.summary()
    assert len(both["recordings"]) == 5 and both["positions"]["pocket"]["accuracy"] == 0   # không gộp vào hông
    out = {**both["positions"]["hip"], "recordings": [r for r in both["recordings"] if r["position"] == "hip"]}
    assert out["n"] == 2 and out["accuracy"] == 0.5 and out["confusion"][3][4] == 1
    assert out["counts"] == {"classified": 2, "unclassified": 1, "discarded": 1} and len(out["recordings"]) == 4
    with pytest.raises(ValueError):
        s.save_prediction(c, one(4))


def test_metrics_match_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    y, p = rng.integers(0, 5, 60), rng.integers(0, 6, 60)
    m = metrics(y, p, 6)
    assert m["accuracy"] == pytest.approx(sk.accuracy_score(y, p), abs=1e-4)
    assert m["macro_f1"] == pytest.approx(sk.f1_score(y, p, average="macro", zero_division=0), abs=1e-4)
    assert m["confusion"] == sk.confusion_matrix(y, p, labels=range(6)).tolist()
