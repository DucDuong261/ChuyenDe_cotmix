"""Xử lý tín hiệu DeviceMotion của trình duyệt thành 9 kênh giống UCI-HAR.

Nguồn đối chiếu:
- README.txt / features_info.txt của UCI-HAR: 50 Hz; lọc median, Butterworth bậc 3 cắt 20 Hz;
  tách trọng lực bằng Butterworth thông thấp 0,3 Hz; cửa sổ 128 mốc chồng 50%; g và rad/s.
- prepare_uci_har_cotmix.py: thứ tự 9 kênh body_acc, body_gyro, total_acc; không chuẩn hóa thêm.
- tools/doi_chieu_uci_har.py: README không ghi bậc và chiều của bộ lọc 0,3 Hz. Đo trên dữ liệu gốc cho thấy
  đó là Butterworth bậc 3 chạy MỘT CHIỀU (sai số 0,0013 g; filtfilt sai 0,016 g) nên ở đây cũng lọc một chiều.
Kích thước nhân median (3) không được UCI-HAR công bố, đây là giả định.
"""
from itertools import permutations, product

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, medfilt, sosfilt, sosfilt_zi, sosfiltfilt

G = 9.80665            # m/s² trên 1 g, đúng hằng số trong README UCI-HAR
FS = 50
WIN = 128
STEP = 64
TRIM_S = 1.5
RECORD_S = 15
MEDIAN_K = 3
MAX_GAP_MS = 200       # hụt mẫu lâu hơn mức này thì hủy bản ghi
MIN_DT_MS = 4          # hai mẫu gần hơn mức này là do trình duyệt dồn sự kiện, chỉ giữ mẫu đầu
MIN_RATE_HZ = 45       # cần > 40 Hz để còn thành phần tới 20 Hz
MIN_DURATION_S = RECORD_S - 0.5

_SOS_NOISE = butter(3, 20, fs=FS, output="sos")
_SOS_GRAVITY = butter(3, 0.3, fs=FS, output="sos")


# ---------------------------------------------------------------- đổi đơn vị
def ms2_to_g(a):
    return np.asarray(a, dtype=float) / G


def deg_to_rad(w):
    return np.deg2rad(np.asarray(w, dtype=float))


# ---------------------------------------------------------------- kiểm tra và nội suy
def clean_samples(t_ms, acc, rot):
    """Kiểm tra kích thước, bỏ mẫu trùng hoặc dồn cục (spline sẽ vọt rất xa giữa hai mốc gần như trùng nhau).
    Lỗi nếu thiếu giá trị hoặc thời gian chạy lùi."""
    try:
        t = np.asarray(t_ms, dtype=float)
        acc = np.asarray(acc, dtype=float)
        rot = np.asarray(rot, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Dữ liệu cảm biến có giá trị không phải số.")
    if t.ndim != 1 or acc.shape != (t.size, 3) or rot.shape != (t.size, 3):
        raise ValueError("Dữ liệu cảm biến sai kích thước.")
    if t.size < 10:
        raise ValueError("Cảm biến gửi quá ít mẫu.")
    if not (np.isfinite(t).all() and np.isfinite(acc).all() and np.isfinite(rot).all()):
        raise ValueError("Cảm biến trả giá trị rỗng, máy có thể thiếu con quay hồi chuyển.")
    if (np.diff(t) < 0).any():
        raise ValueError("Mốc thời gian của cảm biến chạy lùi.")
    keep, last = np.zeros(t.size, dtype=bool), -np.inf
    for i, ti in enumerate(t):
        if ti - last >= MIN_DT_MS:
            keep[i], last = True, ti
    if keep.sum() < 10:
        raise ValueError("Cảm biến gửi quá ít mẫu.")
    return t[keep], acc[keep], rot[keep]


def sampling_stats(t_ms):
    dt = np.diff(t_ms)
    dur = (t_ms[-1] - t_ms[0]) / 1000
    return {
        "n_raw": int(t_ms.size),
        "duration_s": round(float(dur), 3),
        "rate_hz": round(float((t_ms.size - 1) / dur), 2),
        "max_gap_ms": round(float(dt.max()), 1),
    }


def check_sampling(stats):
    if stats["max_gap_ms"] > MAX_GAP_MS:
        raise ValueError(f"Mất mẫu: có đoạn {stats['max_gap_ms']:.0f} ms không nhận được dữ liệu (cho phép {MAX_GAP_MS} ms).")
    if stats["rate_hz"] < MIN_RATE_HZ:
        raise ValueError(f"Tần số cảm biến {stats['rate_hz']:.1f} Hz quá thấp, cần từ {MIN_RATE_HZ} Hz.")
    if stats["duration_s"] < MIN_DURATION_S:
        raise ValueError(f"Bản ghi chỉ dài {stats['duration_s']:.1f} giây, cần {RECORD_S} giây.")


def resample(t_ms, x, fs=FS):
    """Nội suy spline bậc ba về lưới đều fs Hz. x: (N, kênh) → (M, kênh)."""
    t = (np.asarray(t_ms, dtype=float) - t_ms[0]) / 1000
    n = int(np.floor(t[-1] * fs + 1e-6)) + 1
    grid = np.minimum(np.arange(n) / fs, t[-1])
    return CubicSpline(t, x, axis=0)(grid)


# ---------------------------------------------------------------- lọc (mọi mảng có dạng (thời gian, kênh))
def _lowpass(sos, x, start):
    zi = sosfilt_zi(sos)[:, :, None] * start[None, None, :]
    return sosfilt(sos, x, axis=0, zi=zi)[0]


def denoise(x):
    x = medfilt(np.pad(x, ((1, 1), (0, 0)), mode="edge"), (MEDIAN_K, 1))[1:-1]
    return _lowpass(_SOS_NOISE, x, x[0])


def gravity(total):
    """Trọng lực = Butterworth bậc 3, 0,3 Hz, một chiều. Khởi tạo bằng trung bình giây đầu để giảm quá độ."""
    return _lowpass(_SOS_GRAVITY, total, total[:FS].mean(axis=0))


def make_windows(x9):
    """(9, T) → (N, 9, 128), bước 64."""
    n = (x9.shape[1] - WIN) // STEP + 1
    if n < 1:
        raise ValueError(f"Tín hiệu còn {x9.shape[1]} mốc, chưa đủ một cửa sổ {WIN} mốc.")
    return np.stack([x9[:, i * STEP:i * STEP + WIN] for i in range(n)]).astype(np.float32)


# ---------------------------------------------------------------- hệ trục
def apply_axis_map(acc, rot, calib):
    """Đưa số đo thô về quy ước UCI-HAR (Android): x sang phải, y lên đầu máy, z ra khỏi màn hình;
    đứng yên thì trục hướng lên đọc +1 g. rot là (alpha, beta, gamma) đúng như trình duyệt trả."""
    acc = np.asarray(acc, dtype=float) * calib["acc_sign"]
    rot = np.asarray(rot, dtype=float)[:, calib["gyro_order"]] * np.asarray(calib["gyro_sign"], dtype=float)
    if calib["gyro_unit"] == "rad/s":
        rot = np.rad2deg(rot)
    return acc, rot


def convention(os_name):
    """Quy ước trục của trình duyệt, đọc từ mã nguồn (tháng 12/2026):

    Chromium, device_motion_event_pump.cc: rotationRate(alpha, beta, gamma) = gyro(x, y, z), độ/giây.
    WebKit, WebCoreMotionManager.mm: rotationRate = CMRotationRate(x, y, z), độ/giây; gia tốc lấy thẳng từ
    CoreMotion nên ngược dấu so với Android. Mọi trình duyệt trên iPhone, iPad đều dùng WebKit.
    """
    ios = str(os_name).startswith(("iOS", "iPadOS"))
    return {"acc_sign": -1 if ios else 1, "gyro_order": [0, 1, 2], "gyro_sign": [1, 1, 1], "gyro_unit": "deg/s"}


def axis_agreement(t_ms, acc, rot, calib):
    """Đối chiếu quy ước con quay với chính chuyển động lúc bỏ máy vào túi. Chỉ để cảnh báo, không đổi quy ước.

    Hướng lên u (từ gia tốc) và vận tốc góc w của vật rắn phải thỏa du/dt = u × w. Thử mọi hoán vị, dấu và đơn vị;
    nếu một cách gán khác khớp hơn hẳn thì máy này không theo quy ước.
    """
    try:
        t, acc, rot = clean_samples(t_ms, acc, rot)
        if t[-1] - t[0] < 2000 or np.diff(t).max() > MAX_GAP_MS:
            return "unknown"
        acc, rot = apply_axis_map(acc, rot, calib)
        x = resample(t, np.hstack([ms2_to_g(acc), deg_to_rad(rot)]))
    except ValueError:
        return "unknown"
    x = sosfiltfilt(butter(2, 2, fs=FS, output="sos"), x, axis=0)
    u, w = x[:, :3], x[:, 3:]
    du = np.gradient(u, 1 / FS, axis=0)
    power = (du ** 2).sum()
    if power / len(du) < 0.05:
        return "unknown"                       # hầu như không xoay
    fit = {}
    for order in permutations(range(3)):
        for sign in product((1, -1), repeat=3):
            for scale in (1.0, 180 / np.pi):
                res = du - np.cross(u, w[:, order] * np.array(sign) * scale)
                fit[order, sign, scale] = 1 - (res ** 2).sum() / power
    ours = fit[(0, 1, 2), (1, 1, 1), 1.0]
    best = max(fit.values())
    if ours > best - 0.1:
        return "match" if best > 0.2 else "unknown"
    return "mismatch" if best > 0.5 else "unknown"   # chỉ cảnh báo khi cách gán khác khớp rõ rệt


# ---------------------------------------------------------------- bỏ túi quần
# Hướng trọng lực trung bình của lớp Đứng trong UCI-HAR (g). Đây là tư thế chuẩn của dữ liệu huấn luyện,
# không lấy từ bản ghi điện thoại.
UCI_STAND_UP = np.array([1.002, -0.165, -0.019])
STILL_S = 3
STILL_MAX_STD_G = 0.08


def pocket_rotation(t_ms, acc, rot, calib):
    """Ma trận xoay từ hệ trục máy (nằm trong túi) sang hệ trục UCI-HAR (máy ở hông trái).

    Dựa trên vài giây người ghi đứng yên, máy đã ở trong túi trước, màn hình quay ra ngoài:
      hướng lên  = trọng lực đo được → trục x
      phía trước = trục z của máy, bỏ phần thẳng đứng → trục y
      bên trái   = lên × trước → trục z
    rồi nghiêng nhẹ để trùng tư thế Đứng của UCI-HAR. Chỉ sửa được HƯỚNG ĐẶT máy. Không sửa được việc đùi
    chuyển động khác hông: khi ngồi, đùi nằm ngang nên trọng lực giống hệt lúc nằm.
    """
    t, acc, rot = clean_samples(t_ms, acc, rot)
    st = sampling_stats(t)
    if st["max_gap_ms"] > MAX_GAP_MS or st["duration_s"] < STILL_S - 0.5:
        raise ValueError("Mất mẫu trong lúc đứng yên hiệu chỉnh.")
    g = ms2_to_g(apply_axis_map(acc, rot, calib)[0])
    if g.std(axis=0).max() > STILL_MAX_STD_G:
        raise ValueError("Bạn chưa đứng yên trong lúc hiệu chỉnh.")
    up = g.mean(axis=0)
    norm = np.linalg.norm(up)
    if not 0.9 <= norm <= 1.1:
        raise ValueError(f"Trọng lực đo được {norm:.2f} g, cần gần 1 g.")
    up = up / norm
    if abs(up[2]) > 0.7:
        raise ValueError("Máy đang nằm ngửa hoặc úp. Khi đứng, máy phải dựng trong túi trước.")
    front = np.array([0, 0, 1.0]) - up[2] * up
    front /= np.linalg.norm(front)
    body = np.stack([up, front, np.cross(up, front)])
    ref = UCI_STAND_UP / np.linalg.norm(UCI_STAND_UP)
    x = np.array([1.0, 0, 0])
    v = np.cross(x, ref)                       # xoay nhỏ nhất đưa (1, 0, 0) tới tư thế Đứng của UCI-HAR
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + k + k @ k / (1 + x @ ref)) @ body


# ---------------------------------------------------------------- toàn bộ quy trình
def process(t_ms, acc, rot, calib, rotation=None):
    """Bản ghi thô → {"x9": (9, T) đã bỏ hai đầu, "windows": (N, 9, 128), "stats": ...}."""
    t, acc, rot = clean_samples(t_ms, acc, rot)
    stats = sampling_stats(t)
    check_sampling(stats)
    acc, rot = apply_axis_map(acc, rot, calib)
    if rotation is not None:
        acc, rot = acc @ np.asarray(rotation).T, rot @ np.asarray(rotation).T
    both = resample(t, np.hstack([ms2_to_g(acc), deg_to_rad(rot)]))
    both = denoise(both)
    total, gyro = both[:, :3], both[:, 3:]
    body = total - gravity(total)
    x9 = np.hstack([body, gyro, total]).T
    trim = int(TRIM_S * FS)
    x9 = x9[:, trim:-trim]
    stats["n_processed"] = int(x9.shape[1])
    return {"x9": x9, "windows": make_windows(x9), "stats": stats}


def wear_check(x9, label_key, position="hip"):
    """So hướng trọng lực với tư thế đeo của UCI-HAR. Chỉ cảnh báo, không loại bản ghi."""
    total = x9[6:9].mean(axis=1)
    upright = label_key != "lie"
    ok = bool(total[0] > 0.5) if upright else bool(abs(total[0]) < 0.5)
    msg = ""
    if position == "pocket":
        ok = bool(total[0] > 0.5) or label_key in ("sit", "lie")   # ngồi, nằm: đùi nằm ngang là bình thường
        msg = "" if ok else f"Trục lên trung bình {total[0]:+.2f} g, có thể máy đã xoay trong túi sau khi hiệu chỉnh."
    elif not ok:
        msg = (f"Trục x trung bình {total[0]:+.2f} g. " +
               ("Khi đeo đúng, giá trị này gần +1 g (cạnh phải của máy hướng lên)." if upright
                else "Khi nằm, giá trị này phải gần 0 g."))
    return {"ok": ok, "message": msg, "total_acc_mean_g": [round(float(v), 3) for v in total],
            "gyro_rms_rad_s": round(float(np.sqrt((x9[3:6] ** 2).mean())), 4)}
