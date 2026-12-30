import os
import sys
import argparse
import base64
import csv
import functools
import io
import json
import html
import re
import shutil
import time
import traceback
import random
import hashlib
import threading
from collections import defaultdict, deque
import tempfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime

import gradio as gr
import numpy as np
import torch

# -------------------- Cấu hình mô hình --------------------
torch.set_num_threads(1)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

MODEL_PT_PATH = os.path.join(BASE_DIR, "cotmix_uci_har.pt")
SAMPLES_PATH = next(
    (p for p in (
        os.path.join(BASE_DIR, "samples", "uci_har_test_samples.npz"),
        os.path.join(BASE_DIR, "CoTMix", "samples", "uci_har_test_samples.npz"),
    ) if os.path.exists(p)),
    os.path.join(BASE_DIR, "samples", "uci_har_test_samples.npz"),
)
EXPORT_DIR = os.path.join(tempfile.gettempdir(), "phonepose_exports")
os.makedirs(EXPORT_DIR, exist_ok=True)
device = torch.device("cpu")

SEQ_LEN = 128
SAMPLING_HZ = 50

# Giới hạn tải tệp: tệp quá nặng hoặc đọc quá lâu sẽ bị từ chối
# PHONEPOSE_STATELESS=1 (dùng trên Vercel): nhiều container cùng phục vụ và không chung bộ nhớ hay ổ đĩa, nên
# trạng thái nằm ở trình duyệt, không dùng hàng đợi của Gradio, tệp đi thẳng trong từng yêu cầu.
STATELESS = os.environ.get("PHONEPOSE_STATELESS", "0") == "1"
# Vercel nhận body tối đa 4,5 MB; tệp gửi dạng base64 nặng thêm 1/3 nên giới hạn 3 MB
MAX_FILE_MB = 3 if STATELESS else 10
PARSE_TIMEOUT_S = 10
# Chặn cứng ở tầng Gradio để không nhận tệp khổng lồ; ngưỡng 10 MB được kiểm tra trong on_upload
HARD_UPLOAD_LIMIT = "50mb"
PARSE_POOL = ThreadPoolExecutor(max_workers=2)
_POOL_LOCK = threading.Lock()

# ---- Phòng thủ (xem báo cáo kiểm thử/tấn công) ----
# A02: biên vật lý hợp lệ của tín hiệu UCI-HAR (đơn vị g, rad/s)
MAX_ABS_VALUE = 20.0
GRAVITY_NORM_RANGE = (0.7, 1.4)   # |trung bình total_acc| ≈ 1 g do có trọng lực
# A04: giới hạn số lần suy luận / phút / client (chống model extraction)
RATE_LIMIT_PER_MIN = 60
# A11: hàng đợi có giới hạn, tải thừa bị từ chối thay vì xếp hàng vô hạn
QUEUE_MAX_SIZE = 64
QUEUE_CONCURRENCY = 2
# A01: cửa sổ làm mượt dùng để phát hiện mẫu đối kháng (feature squeezing)
SQUEEZE_KERNEL = 5
INTEGRITY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "integrity.json")
REQUIRE_INTEGRITY = os.environ.get("REQUIRE_INTEGRITY", "0") == "1"

# Thứ tự kênh giống prepare_uci_har_cotmix.py (đầu vào mô hình: 1 x 9 x 128)
CHANNELS = [
    {"key": "body_acc_x", "desc": "Gia tốc cơ thể trục X", "unit": "g", "color": "#3B82F6"},
    {"key": "body_acc_y", "desc": "Gia tốc cơ thể trục Y", "unit": "g", "color": "#14B8A6"},
    {"key": "body_acc_z", "desc": "Gia tốc cơ thể trục Z", "unit": "g", "color": "#8B5CF6"},
    {"key": "body_gyro_x", "desc": "Vận tốc góc trục X", "unit": "rad/s", "color": "#F59E0B"},
    {"key": "body_gyro_y", "desc": "Vận tốc góc trục Y", "unit": "rad/s", "color": "#EF4444"},
    {"key": "body_gyro_z", "desc": "Vận tốc góc trục Z", "unit": "rad/s", "color": "#EC4899"},
    {"key": "total_acc_x", "desc": "Gia tốc tổng trục X (có trọng lực)", "unit": "g", "color": "#0EA5E9"},
    {"key": "total_acc_y", "desc": "Gia tốc tổng trục Y (có trọng lực)", "unit": "g", "color": "#22C55E"},
    {"key": "total_acc_z", "desc": "Gia tốc tổng trục Z (có trọng lực)", "unit": "g", "color": "#64748B"},
]
CHANNEL_KEYS = [c["key"] for c in CHANNELS]
# Mở sẵn total_acc: ngồi, đứng, nằm chỉ khác nhau ở hướng trọng lực, mà body_acc đã bỏ trọng lực
DEFAULT_CHANNELS = CHANNEL_KEYS[6:9]
# Trục đứng của biểu đồ sóng cao ít nhất chừng này (g hoặc rad/s), để nhiễu cỡ 0,01 g lúc ngồi yên không bị
# kéo cao bằng sóng đi bộ. Chỉ ảnh hưởng hình vẽ, không đổi dữ liệu đưa vào mô hình.
MIN_WAVE_SPAN = 1.0

# Thứ tự lớp giống configs/data_model_configs.py: walk, upstairs, downstairs, sit, stand, lie
CLASSES = [
    {"key": "walk", "vi": "Đi bộ", "en": "Walking", "color": "#7B4FE0"},
    {"key": "upstairs", "vi": "Đi lên cầu thang", "en": "Walking upstairs", "color": "#22B8CF"},
    {"key": "downstairs", "vi": "Đi xuống cầu thang", "en": "Walking downstairs", "color": "#F06595"},
    {"key": "sit", "vi": "Ngồi", "en": "Sitting", "color": "#4C6EF5"},
    {"key": "stand", "vi": "Đứng", "en": "Standing", "color": "#4DABF7"},
    {"key": "lie", "vi": "Nằm", "en": "Laying", "color": "#9775FA"},
]

PIPELINE_STEPS = ["Đầu vào", "Tiền xử lý", "Cắt cửa sổ", "Mã hóa", "Suy luận", "Kết quả"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_integrity(path, manifest_path=None, expected_name=None):
    """A03/A09: so SHA-256 của tệp với integrity.json. Trả (ok, lý do)."""
    manifest_path = manifest_path or INTEGRITY_PATH
    name = expected_name or os.path.basename(str(path))
    if not os.path.exists(manifest_path):
        return (not REQUIRE_INTEGRITY), "không có integrity.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if name not in manifest:
        return (not REQUIRE_INTEGRITY), f"{name} không có trong manifest"
    if sha256_file(path) != manifest[name]:
        return False, f"SHA-256 của {name} không khớp manifest (có thể bị chỉnh sửa)"
    return True, "ok"


def load_model(path=None):
    path = path or MODEL_PT_PATH
    ok, reason = check_integrity(path)
    if not ok:
        return None, "Từ chối nạp mô hình: " + reason
    try:
        m = torch.jit.load(path, map_location=device)
        m.eval()
        return m, None
    except Exception as e:
        return None, str(e)


def load_samples():
    if not os.path.exists(SAMPLES_PATH):
        return None
    ok, reason = check_integrity(SAMPLES_PATH)
    if not ok:
        print("[CẢNH BÁO] Bỏ qua dữ liệu mẫu:", reason)
        return None
    d = np.load(SAMPLES_PATH)
    return {"x": d["x"].astype(np.float32), "y": d["y"], "subject": d["subject"], "index": d["index"]}


# Ghi bằng điện thoại (thư mục phone/): cần sau sys.path ở trên
from phone import tunnel as phone_tunnel  # noqa: E402
from phone.server import PhoneApp  # noqa: E402

model, model_error = load_model()
SAMPLES = load_samples()


# -------------------- Biểu tượng SVG --------------------
def icon(paths, size=18, stroke=2.0, cls=""):
    return (
        f'<svg class="ico {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{paths}</svg>'
    )


ICON_PULSE = '<path d="M3 12h4l3-8 4 16 3-8h4"/>'
ICON_HISTORY = '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l3 2"/>'
ICON_FILE = '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M8 15l2-2 2 2 3-3"/>'
ICON_INFO = '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>'
ICON_CHECK = '<path d="M5 12l5 5L20 7"/>'
ICON_ALERT = '<path d="M12 3l9.5 16.5H2.5z"/><path d="M12 10v4"/><path d="M12 17h.01"/>'
ICON_CHART = '<path d="M4 20V10"/><path d="M10 20V4"/><path d="M16 20v-7"/><path d="M22 20H2"/>'
ICON_DB = '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>'

POSTURE_ICONS = {
    "stand": '<circle cx="12" cy="4" r="2"/><path d="M12 7v7"/><path d="M8 10l4-2 4 2"/><path d="M12 14l-2.5 7"/><path d="M12 14l2.5 7"/>',
    "sit": '<circle cx="9" cy="4" r="2"/><path d="M9 7v7h6v6"/><path d="M9 10l4 2"/><path d="M5 12v8"/><path d="M5 16h4"/>',
    "lie": '<circle cx="4.5" cy="11" r="2"/><path d="M7 12.5h12"/><path d="M11 12.5l-2-3"/><path d="M19 12.5l2 2"/><path d="M2 17h20"/>',
    "walk": '<circle cx="13" cy="4" r="2"/><path d="M12.5 7l-1.5 6"/><path d="M11 13l-3 7"/><path d="M11 13l4 3v4"/><path d="M12 9l-3 2"/><path d="M12 9l3 1.5"/>',
    "upstairs": '<path d="M3 20h4v-4h4v-4h4v-4h4"/><path d="M14 3h6v6"/><path d="M20 3l-7 7"/>',
    "downstairs": '<path d="M21 20h-4v-4h-4v-4H9V8H5"/><path d="M4 9V3h6"/><path d="M4 3l7 7"/>',
}

LOGO_SVG = """
<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true">
  <path d="M4 13V7a3 3 0 0 1 3-3h6M27 4h6a3 3 0 0 1 3 3v6M4 27v6a3 3 0 0 0 3 3h6M27 36h6a3 3 0 0 0 3-3v-6" stroke="#1D6FE8" stroke-width="2.6" stroke-linecap="round"/>
  <circle cx="16.5" cy="11.5" r="2.8" stroke="#1D6FE8" stroke-width="2.2"/>
  <path d="M11 21l4-4.5 4.5 3 4-3.5M16 17.5L14.5 25l-3 6M16.5 23.5l4 3 1.5 5" stroke="#1D6FE8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M23 22h2.5l1.5-3.5 2 6 1.8-3.5H33" stroke="#12B886" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


# -------------------- Đọc dữ liệu --------------------
def _to_float(token):
    try:
        v = float(str(token).strip())
    except (TypeError, ValueError):
        return None
    return v


def array_from_matrix(rows, header):
    """Chuyển bảng số (đã bỏ header) thành mảng 9 x 128, kèm ghi chú cho người dùng."""
    notes = []
    if header:
        cols = [h.strip().lower() for h in header]
        known = [k for k in CHANNEL_KEYS if k in cols]
        if known:
            missing = [k for k in CHANNEL_KEYS if k not in cols]
            if missing:
                raise ValueError("Thiếu cột kênh: " + ", ".join(missing))
            idx = [cols.index(k) for k in CHANNEL_KEYS]
            rows = [[r[i] for i in idx] for r in rows if len(r) > max(idx)]

    widths = {len(r) for r in rows}
    if len(widths) == 1 and rows:
        mat = np.asarray(rows, dtype=np.float32)
        n_rows, n_cols = mat.shape
        if n_cols == 9 and n_rows >= SEQ_LEN:
            if n_rows > SEQ_LEN:
                notes.append(f"Tệp có {n_rows} mốc thời gian, chỉ dùng {SEQ_LEN} mốc đầu tiên.")
            return mat[:SEQ_LEN].T.copy(), n_rows, notes
        if n_rows == 9 and n_cols >= SEQ_LEN:
            if n_cols > SEQ_LEN:
                notes.append(f"Mỗi kênh có {n_cols} giá trị, chỉ dùng {SEQ_LEN} giá trị đầu tiên.")
            return mat[:, :SEQ_LEN].copy(), n_cols, notes

    flat = np.asarray([v for r in rows for v in r], dtype=np.float32)
    need = 9 * SEQ_LEN
    if flat.size < need:
        raise ValueError(
            f"Tệp chỉ có {flat.size:,} giá trị số, cần tối thiểu {need:,} "
            f"({SEQ_LEN} mốc × 9 kênh). Xem tab Chuẩn bị dữ liệu để biết định dạng."
        )
    if flat.size > need:
        notes.append(f"Tệp có {flat.size:,} giá trị, chỉ dùng {need:,} giá trị đầu tiên (9 kênh × {SEQ_LEN}).")
    notes.append("Dữ liệu được đọc theo thứ tự từng kênh nối tiếp nhau.")
    return flat[:need].reshape(9, SEQ_LEN), SEQ_LEN, notes


def validate_signal(x):
    """A02: từ chối tín hiệu không giống dữ liệu cảm biến thật (cực đoan, sai đơn vị, không có trọng lực)."""
    x = np.asarray(x)
    if not np.all(np.isfinite(x)):
        raise ValueError("Dữ liệu có giá trị rỗng hoặc NaN/Inf.")
    peak = float(np.abs(x).max())
    if peak > MAX_ABS_VALUE:
        raise ValueError(f"Giá trị tuyệt đối lớn nhất {peak:.3g} vượt ngưỡng vật lý {MAX_ABS_VALUE:g} (kiểm tra đơn vị g / rad/s).")
    g = float(np.linalg.norm(x[6:9].mean(axis=1)))
    lo, hi = GRAVITY_NORM_RANGE
    if not (lo <= g <= hi):
        raise ValueError(
            f"Gia tốc tổng (total_acc) trung bình {g:.2f} g, không phù hợp cảm biến thật (cần {lo}–{hi} g do có trọng lực). "
            "Kiểm tra thứ tự kênh và đơn vị."
        )
    return x


def parse_signal_file(path):
    ext = os.path.splitext(path)[1].lower()
    header = None
    if ext == ".npy":
        arr = np.load(path, allow_pickle=False)
        rows = np.atleast_2d(arr.squeeze()).tolist()
    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and any(k in obj for k in CHANNEL_KEYS):
            missing = [k for k in CHANNEL_KEYS if k not in obj]
            if missing:
                raise ValueError("Thiếu kênh trong JSON: " + ", ".join(missing))
            rows = [list(map(float, obj[k])) for k in CHANNEL_KEYS]
        else:
            if isinstance(obj, dict):
                obj = obj.get("data", obj.get("values", []))
            arr = np.asarray(obj, dtype=np.float32)
            rows = np.atleast_2d(arr.squeeze()).tolist()
    else:
        with open(path, "r", encoding="utf-8-sig") as f:
            content = f.read()
        lines = [ln for ln in content.splitlines() if ln.strip()]
        if not lines:
            raise ValueError("Tệp rỗng.")
        delim = "," if "," in lines[0] else (";" if ";" in lines[0] else ("\t" if "\t" in lines[0] else None))
        parsed = []
        for ln in lines:
            cells = list(csv.reader([ln], delimiter=delim))[0] if delim else ln.split()
            parsed.append([c.strip() for c in cells if c.strip() != ""])
        if parsed and any(_to_float(c) is None for c in parsed[0]):
            header, parsed = parsed[0], parsed[1:]
        rows = []
        for r in parsed:
            vals = [_to_float(c) for c in r]
            if any(v is None for v in vals):
                raise ValueError(f"Dòng có giá trị không phải số: {', '.join(r[:4])}…")
            rows.append(vals)
    if not rows:
        raise ValueError("Không tìm thấy giá trị số trong tệp.")
    x, n_steps, notes = array_from_matrix(rows, header)
    validate_signal(x)
    return x, n_steps, notes


def write_signal_csv(x, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CHANNEL_KEYS)
        for t in range(x.shape[1]):
            w.writerow([f"{v:.6f}" for v in x[:, t]])
    return path


def sample_record(i):
    label = int(SAMPLES["y"][i])
    subject = int(SAMPLES["subject"][i])
    return {
        "x": SAMPLES["x"][i],
        "name": f"uci_har_{CLASSES[label]['key']}_s{subject:02d}_{int(SAMPLES['index'][i])}.csv",
        "source": "sample",
        "steps": SEQ_LEN,
        "notes": [],
        "truth": label,
        "subject": subject,
        "sample_idx": i,
    }


TEMPLATE_CSV = None
if SAMPLES is not None:
    _stand = int(np.where(SAMPLES["y"] == 4)[0][0])
    TEMPLATE_CSV = write_signal_csv(SAMPLES["x"][_stand], os.path.join(EXPORT_DIR, "phonepose_du_lieu_mau.csv"))


# -------------------- Thành phần giao diện (HTML/SVG) --------------------
def esc(s):
    return html.escape(str(s))


def head_html(title, sub="", n=None):
    """Tiêu đề thẻ; n là số thứ tự thao tác trên màn Phân tích tín hiệu."""
    num = f'<span class="pp-n" aria-hidden="true">{n}</span>' if n else ""
    return f'<div class="pp-head">{num}<div><h2>{title}</h2>{f"<p>{sub}</p>" if sub else ""}</div></div>'


def posture_tile(c, size):
    return f'<span class="pp-tile" style="--c:{c["color"]}">{icon(POSTURE_ICONS[c["key"]], size, 1.9)}</span>'


def status_pill_html():
    if model is not None:
        return '<div class="pp-status ok" role="status"><span class="dot"></span>Mô hình sẵn sàng</div>'
    return (
        f'<div class="pp-status err" role="status" title="{esc(model_error)}">'
        '<span class="dot"></span>Mô hình chưa kết nối</div>'
    )


def brand_html():
    return f'<div class="pp-brand">{LOGO_SVG}<span><b>Phone</b><i>Pose</i></span></div>'


def upload_error_html(name, reason):
    return f"""
    <div class="pp-file error" role="alert">
      <div class="pp-file-ico">{icon(ICON_ALERT, 22)}</div>
      <div class="pp-file-meta">
        <div class="pp-file-name">Không tải được tệp {esc(name)}</div>
        <div class="pp-file-sub">{esc(reason)}</div>
        <div class="pp-file-sub">Chọn tệp khác (tối đa {MAX_FILE_MB} MB) hoặc dùng dữ liệu mẫu. Định dạng đúng có ở mục Chuẩn bị dữ liệu.</div>
      </div>
    </div>
    """


def file_card_html(cur):
    if cur is None:
        return f"""
        <div class="pp-file empty">
          <div class="pp-file-ico">{icon(ICON_FILE, 22)}</div>
          <div class="pp-file-meta">
            <div class="pp-file-name">Chưa có tín hiệu</div>
            <div class="pp-file-sub">Dùng dữ liệu mẫu hoặc chọn tệp để bắt đầu.</div>
          </div>
        </div>
        """
    if cur["source"] == "sample":
        sub = f"Mẫu UCI-HAR, người tham gia số {cur['subject']}, nhãn thật: {CLASSES[cur['truth']]['vi']}"
    elif cur["source"] == "recording":
        where = "túi quần" if cur["position"] == "pocket" else "hông"
        sub = f"Ghi trực tiếp, máy ở {where}, người ghi {cur['subject']}, hoạt động thật: {CLASSES[cur['truth']]['vi']}"
    else:
        sub = f"Tệp của bạn, {cur['steps']} mốc trong tệp, 9 kênh tín hiệu"
    notes = "".join(
        f'<div class="pp-note">{icon(ICON_INFO, 16)}<span>{esc(n)}</span></div>' for n in cur["notes"]
    )
    return f"""
    <div class="pp-file">
      <div class="pp-file-ico">{icon(ICON_FILE, 22)}</div>
      <div class="pp-file-meta">
        <div class="pp-file-name" title="{esc(cur['name'])}">{esc(cur['name'])}</div>
        <div class="pp-file-sub">{esc(sub)}</div>
      </div>
    </div>
    {notes}
    """


def _nice_ticks(lo, hi, n=5):
    if hi - lo < 1e-6:
        lo, hi = lo - 1, hi + 1
    raw = (hi - lo) / (n - 1)
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = np.floor(lo / step) * step
    count = int(np.ceil((hi - start) / step - 1e-6))  # vạch cuối phải phủ hết đỉnh sóng
    return [round(float(start + k * step), 6) for k in range(count + 1)]


def wave_wait_html():
    """Hiện thay cho dạng sóng tới khi có kết quả phân loại (ẩn hiện bằng CSS, xem #pp-wave-wait)."""
    return head_html("Xem dạng sóng", n=3) + f"""
    <div class="pp-empty">{icon(ICON_PULSE, 34, 1.6)}
      <b>Dạng sóng sẽ hiện sau khi phân loại</b>
      <span>Nạp dữ liệu rồi nhấn <em>Phân loại tư thế</em> để xem kết quả cùng tín hiệu cảm biến.</span>
    </div>"""


def waveform_html(cur, channels):
    head = head_html("Xem dạng sóng", "Rê chuột, chạm hoặc dùng phím mũi tên để đọc giá trị tại từng mốc.", 3)
    if cur is None:
        return head + f"""
        <div class="pp-empty tall">{icon(ICON_PULSE, 34, 1.6)}
          <b>Chưa có tín hiệu để hiển thị</b>
          <span>Nạp dữ liệu ở bước 1, dạng sóng sẽ hiện tại đây.</span>
        </div>"""
    channels = [c for c in CHANNEL_KEYS if c in (channels or [])]
    if not channels:
        return head + f"""
        <div class="pp-empty tall">{icon(ICON_PULSE, 34, 1.6)}<b>Chưa chọn kênh nào</b>
        <span>Chọn ít nhất một kênh ở bên dưới để xem dạng sóng.</span></div>"""

    x = np.asarray(cur["x"])
    last = x.shape[1] - 1
    sel = [CHANNEL_KEYS.index(c) for c in channels]
    data = x[sel]
    lo, hi = float(data.min()), float(data.max())
    y_lo, y_hi = lo, hi
    if hi - lo < MIN_WAVE_SPAN:
        mid = round((lo + hi) / 2 * 4) / 4  # tâm chẵn 0,25 để vạch chia tròn số
        y_lo, y_hi = min(lo, mid - MIN_WAVE_SPAN / 2), max(hi, mid + MIN_WAVE_SPAN / 2)
    ticks = _nice_ticks(y_lo, y_hi)
    y0, y1 = ticks[0], ticks[-1]

    def py(v):
        return 100 * (1 - (v - y0) / (y1 - y0))

    step = ticks[1] - ticks[0]
    decimals = 0 if step >= 1 else (1 if step >= 0.1 else 2)
    if any(abs(t * 10 ** decimals - round(t * 10 ** decimals)) > 1e-6 for t in ticks):
        decimals += 1
    # Nhãn trục là HTML đặt theo % để cỡ chữ không co lại trên màn hình nhỏ
    grid = "".join(
        f'<line x1="0" x2="{last}" y1="{py(t):.2f}" y2="{py(t):.2f}" class="grid{" zero" if abs(t) < 1e-9 else ""}"/>'
        for t in ticks
    )
    ylab = "".join(f'<span style="top:{py(t):.2f}%">{t:.{decimals}f}</span>' for t in ticks)
    xlab = "".join(f'<span style="left:{100 * t / last:.2f}%">{t}</span>' for t in ((0, 32, 64, 96, 127) if last == 127 else np.linspace(0, last, 5).astype(int)))
    lines = "".join(
        f'<polyline points="{" ".join(f"{t},{py(v):.2f}" for t, v in enumerate(row))}" stroke="{CHANNELS[i]["color"]}"/>'
        for i, row in zip(sel, data)
    )
    legend = "".join(
        f'<span><i style="background:{CHANNELS[i]["color"]}"></i>{CHANNEL_KEYS[i]} <b></b></span>' for i in sel
    )
    values = json.dumps({"hz": SAMPLING_HZ, "ch": channels, "v": [[round(float(v), 3) for v in row] for row in data]})
    aria = f"Biểu đồ đường {len(sel)} kênh tín hiệu trong {last + 1} mốc thời gian, giá trị từ {lo:.2f} đến {hi:.2f}."
    return head + f"""
    <div class="pp-legend">{legend}</div>
    <div class="pp-chart">
      <div class="pp-ylab" aria-hidden="true">{ylab}</div>
      <div class="pp-plot" tabindex="0" role="slider" aria-label="Mốc thời gian trên biểu đồ" aria-valuemin="0"
           aria-valuemax="{last}" aria-valuenow="0" aria-valuetext="{esc(aria)}" data-wave="{esc(values)}">
        <svg viewBox="0 0 {last} 100" preserveAspectRatio="none" class="pp-wave" aria-hidden="true">{grid}{lines}</svg>
        <div class="pp-cursor" hidden></div>
      </div>
      <div class="pp-xlab" aria-hidden="true">{xlab}</div>
    </div>
    <p class="pp-axis"><span class="pp-time">Trục ngang: mốc thời gian, {SAMPLING_HZ} Hz</span><span>Đơn vị: gia tốc g, vận tốc góc rad/s</span></p>
    """


def metrics_html(cur):
    if cur is None:
        return '<div class="pp-metrics none">Chưa có dữ liệu để phân loại</div>'
    n = np.asarray(cur["x"]).shape[1]
    windows = f"<span><b>{(n - SEQ_LEN) // 64 + 1}</b> cửa sổ, lấy xác suất trung bình</span>" if cur["source"] == "recording" else ""
    return f"""
    <div class="pp-metrics">
      <span><b>{n}</b> mốc ({n / SAMPLING_HZ:.2f} giây)</span>{windows}<span><b>9</b> kênh đưa vào mô hình</span>
    </div>
    """


def pipeline_html(stage):
    """stage 0: chưa có dữ liệu, 1: đã nạp & tiền xử lý xong, 2: đã phân loại."""
    done_upto = {0: 0, 1: 3, 2: 6}[stage]
    items = ""
    for i, name in enumerate(PIPELINE_STEPS, start=1):
        state = "done" if i <= done_upto else ("active" if i == done_upto + 1 else "")
        mark = icon(ICON_CHECK, 13, 3) if state == "done" else ""
        items += f'<li class="{state}"><span class="n">{mark}</span><span class="t">{name}</span></li>'
    return f'<ol class="pp-steps" aria-label="Tiến trình: đã hoàn thành {done_upto}/6 bước">{items}</ol>'


def confidence_level(p):
    if p >= 80:
        return "high", "Độ tin cậy cao"
    if p >= 50:
        return "mid", "Độ tin cậy trung bình"
    return "low", "Độ tin cậy thấp"


def result_html(pred):
    if pred is None:
        return f"""
        <div class="pp-result empty">
          <div class="pp-empty">{icon(ICON_CHART, 34, 1.6)}
            <b>Chưa có kết quả</b>
            <span>Khi đã có tín hiệu, nhấn <em>Phân loại tư thế</em>. Hoạt động dự đoán sẽ hiện tại đây.</span>
          </div>
        </div>"""
    probs = np.asarray(pred["probs"])
    order = np.argsort(-probs)
    best, second = int(order[0]), int(order[1])
    c = CLASSES[best]
    conf = probs[best] * 100
    lvl, lvl_txt = confidence_level(conf)
    truth_html = ""
    truth_name = "hoạt động bạn đã chọn" if pred.get("windows") else "nhãn thật UCI-HAR"
    if pred.get("truth") is not None:
        t = CLASSES[pred["truth"]]
        if pred["truth"] == best:
            truth_html = f'<div class="pp-truth ok">{icon(ICON_CHECK, 16, 2.8)}<span>Khớp {truth_name}: <b>{t["vi"]}</b></span></div>'
        else:
            truth_html = f'<div class="pp-truth bad">{icon(ICON_ALERT, 16)}<span>Khác {truth_name}: <b>{t["vi"]}</b></span></div>'
    tip = ""
    if pred.get("suspicious"):
        tip += '<div class="pp-note warn">' + icon(ICON_ALERT, 16) + "<span>Dự đoán thay đổi khi làm mượt tín hiệu. Đầu vào có thể bị nhiễu hoặc can thiệp có chủ đích, hãy kiểm tra lại nguồn dữ liệu.</span></div>"
    if pred.get("windows"):
        rows = "".join(
            f'<li><span>{i * 64 / SAMPLING_HZ:.1f}–{(i * 64 + SEQ_LEN) / SAMPLING_HZ:.1f} giây</span>'
            f'<span><i class="pp-dot" style="background:{CLASSES[v["pred"]]["color"]}"></i>{CLASSES[v["pred"]]["vi"]}</span><b>{max(v["probs"]) * 100:.0f}%</b></li>'
            for i, v in enumerate(pred["windows"])
        )
        tip += f'<h3 class="pp-h3 pp-win-h">Từng cửa sổ 2,56 giây</h3><ol class="pp-wins">{rows}</ol>'
    if lvl == "low":
        tip += '<div class="pp-note warn">' + icon(ICON_ALERT, 16) + "<span>Độ tin cậy thấp. Hãy kiểm tra lại tệp, thứ tự kênh và đơn vị đo (g, rad/s).</span></div>"
    return f"""
    <div class="pp-result" style="--c:{c['color']}">
      <i class="pp-corners"></i>
      <div class="pp-result-top">
        {posture_tile(c, 46)}
        <div>
          <div class="pp-result-k">Hoạt động được nhận diện</div>
          <div class="pp-result-name">{c['vi']}</div>
        </div>
      </div>
      <div class="pp-result-conf"><b>{conf:.1f}%</b><span class="pp-level {lvl}">{lvl_txt}</span></div>
      {truth_html}
      <div class="pp-result-sub">Khả năng thứ hai: {CLASSES[second]['vi']} ({probs[second] * 100:.1f}%). Suy luận trong {pred['ms']:.0f} ms, lúc {esc(pred['time'])}.</div>
    </div>
    {tip}
    """


def distribution_html(pred):
    """Dải 100% chia theo xác suất của 6 lớp, đặt ngay dưới kết quả."""
    if pred is None:
        return ""
    probs = np.asarray(pred["probs"]) * 100
    order = np.argsort(-probs)
    segs = "".join(
        f'<i style="flex-grow:{max(probs[i], 0.01):.2f};background:{CLASSES[i]["color"]}" title="{CLASSES[i]["vi"]}: {probs[i]:.1f}%"></i>'
        for i in order
    )
    aria = "; ".join(f"{CLASSES[i]['vi']} {probs[i]:.1f}%" for i in order)
    return f'<div class="pp-strip" role="img" aria-label="Phân bố xác suất: {esc(aria)}">{segs}</div>'


def ranking_html(pred):
    if pred is None:
        rows = "".join(
            f'<li class="none"><i class="pp-dot" style="background:{c["color"]}"></i><span>{c["vi"]}</span>'
            '<div class="track"></div><b aria-label="chưa có">–</b></li>'
            for c in CLASSES
        )
        return f'<h3 class="pp-h3">Xếp hạng sáu hoạt động</h3><ol class="pp-rank">{rows}</ol>'
    probs = np.asarray(pred["probs"]) * 100
    order = np.argsort(-probs)
    rows = "".join(
        f'<li><i class="pp-dot" style="background:{CLASSES[i]["color"]}"></i><span>{CLASSES[i]["vi"]}</span>'
        f'<div class="track"><div class="fill" style="width:{max(probs[i], 0.8):.1f}%;background:{CLASSES[i]["color"]}"></div></div>'
        f"<b>{probs[i]:.1f}%</b></li>"
        for i in order
    )
    return f"""
    <h3 class="pp-h3">Xếp hạng sáu hoạt động</h3>
    <ol class="pp-rank">{rows}</ol>
    <p class="pp-src">Nguồn: {esc(pred['name'])}</p>
    """


def history_html(history):
    if not history:
        return f"""
        <div class="pp-empty tall">{icon(ICON_HISTORY, 34, 1.6)}
          <b>Chưa có lượt phân loại nào trong phiên này</b>
          <span>Mỗi lần nhấn <em>Phân loại tư thế</em>, kết quả sẽ được thêm vào đây để so sánh.</span>
        </div>"""
    total = len(history)
    avg = sum(h["conf"] for h in history) / total
    labeled = [h for h in history if h["truth"] is not None]
    match = sum(1 for h in labeled if h["truth"] == h["pred"])
    acc_txt = f"{match}/{len(labeled)}" if labeled else "–"
    rows = ""
    for n, h in enumerate(reversed(history), start=1):
        c = CLASSES[h["pred"]]
        if h["truth"] is None:
            verdict = "Không có nhãn"
        elif h["truth"] == h["pred"]:
            verdict = f'<span class="pp-tag ok">{icon(ICON_CHECK, 14, 2.8)}Khớp</span>'
        else:
            verdict = f'<span class="pp-tag bad">{icon(ICON_ALERT, 14)}Lệch</span>'
        truth = CLASSES[h["truth"]]["vi"] if h["truth"] is not None else "–"
        rows += f"""
        <tr>
          <td>{total - n + 1}</td><td class="nowrap">{esc(h['time'])}</td>
          <td class="name" title="{esc(h['name'])}">{esc(h['name'])}</td>
          <td class="nowrap"><i class="pp-dot" style="background:{c['color']}"></i><b>{c['vi']}</b></td>
          <td class="num">{h['conf']:.1f}%</td><td class="nowrap">{truth}</td><td class="nowrap">{verdict}</td>
        </tr>"""
    return f"""
    <dl class="pp-totals">
      <div><dt>Tổng lượt phân loại</dt><dd>{total}</dd></div>
      <div><dt>Độ tin cậy trung bình</dt><dd>{avg:.1f}%</dd></div>
      <div><dt>Khớp nhãn thật</dt><dd>{acc_txt}</dd></div>
    </dl>
    <div class="pp-table-wrap" tabindex="0" role="region" aria-label="Bảng lịch sử phân loại">
      <table class="pp-table">
        <thead><tr><th>#</th><th>Thời gian</th><th>Nguồn dữ liệu</th><th>Dự đoán</th><th class="num">Độ tin cậy</th><th>Nhãn thật</th><th>Đánh giá</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """


def data_guide_html():
    ch_rows = "".join(
        f'<tr><td class="num">{i + 1}</td><td class="nowrap"><i class="pp-dot" style="background:{c["color"]}"></i><code>{c["key"]}</code></td><td>{c["desc"]}</td><td class="nowrap">{c["unit"]}</td></tr>'
        for i, c in enumerate(CHANNELS)
    )
    return f"""
    <div class="pp-guide">
      <dl class="pp-rules">
        <div><dt>Kích thước cửa sổ</dt><dd>{SEQ_LEN} mốc thời gian × 9 kênh, lấy mẫu {SAMPLING_HZ} Hz, tương đương {SEQ_LEN / SAMPLING_HZ:.2f} giây chuyển động.</dd></div>
        <div><dt>Bố cục bảng</dt><dd>Mỗi hàng là một mốc thời gian, mỗi cột là một kênh. Nên có dòng tiêu đề với tên kênh như bảng bên dưới.</dd></div>
        <div><dt>Định dạng hỗ trợ</dt><dd><code>.csv</code>, <code>.txt</code> (dấu phẩy, chấm phẩy, tab hoặc khoảng trắng), <code>.json</code> (đối tượng theo tên kênh hoặc mảng), <code>.npy</code>. Tối đa {MAX_FILE_MB} MB.</dd></div>
        <div><dt>Tự động xử lý</dt><dd>Tệp dài hơn {SEQ_LEN} mốc sẽ dùng {SEQ_LEN} mốc đầu. Bảng 9 × {SEQ_LEN} (kênh theo hàng) cũng được chấp nhận.</dd></div>
      </dl>
      <h3 class="pp-h3">Chín kênh tín hiệu, đúng thứ tự đầu vào mô hình</h3>
      <div class="pp-table-wrap" tabindex="0" role="region" aria-label="Bảng chín kênh tín hiệu">
        <table class="pp-table">
          <thead><tr><th class="num">Thứ tự</th><th>Tên cột</th><th>Ý nghĩa</th><th>Đơn vị</th></tr></thead>
          <tbody>{ch_rows}</tbody>
        </table>
      </div>
      <h3 class="pp-h3">Ví dụ tệp CSV</h3>
      <pre class="pp-code" tabindex="0" aria-label="Ví dụ nội dung tệp CSV">body_acc_x,body_acc_y,body_acc_z,body_gyro_x,body_gyro_y,body_gyro_z,total_acc_x,total_acc_y,total_acc_z
0.000181,0.010767,0.055561,0.030191,0.066014,0.022859,1.012817,-0.123217,0.102934
0.010139,0.006579,0.055125,0.043711,0.042699,0.010316,1.022833,-0.126876,0.105687
… (tổng cộng {SEQ_LEN} hàng dữ liệu)</pre>
    </div>
    """


def phone_html():
    return f"""
    <div class="pp-phone">
      <img src="phone/qr.svg" width="240" height="240" alt="Mã QR mở PhonePose trên điện thoại">
      <div>
        <ol class="pp-phone-steps">
          <li><b>Mở kết nối.</b> Trên máy tính này, chạy <code>python app.py --phone</code>. Cửa sổ lệnh in ra địa chỉ HTTPS và mật khẩu.</li>
          <li><b>Quét mã QR</b> bằng điện thoại, nhập mật khẩu, rồi bấm Ghi trực tiếp.</li>
          <li><b>Chọn chỗ để máy:</b> túi quần trước (không cần dây đeo) hoặc hông trái.</li>
          <li><b>Bấm Bắt đầu</b> và làm theo tiếng báo. Máy ghi 15 giây rồi cho phân loại ngay.</li>
        </ol>
        <p class="pp-phone-links"><a href="phone/summary" target="_blank" rel="noopener">Xem kết quả tổng hợp</a><a href="phone" target="_blank" rel="noopener">Mở trang ghi</a></p>
      </div>
    </div>
    """


# -------------------- Xử lý sự kiện --------------------
def render_data(cur, channels):
    stage = 0 if cur is None else 1
    return (
        cur,
        None,
        file_card_html(cur),
        waveform_html(cur, channels),
        metrics_html(cur),
        pipeline_html(stage),
        result_html(None),
        distribution_html(None),
        *with_export(ranking_html(None), None),
    )


def on_use_sample(choice, cur, channels):
    if SAMPLES is None:
        raise gr.Error("Không tìm thấy bộ dữ liệu mẫu (samples/uci_har_test_samples.npz).")
    pool = list(range(len(SAMPLES["y"])))
    if choice and choice != "Ngẫu nhiên":
        cls = next(i for i, c in enumerate(CLASSES) if c["vi"] == choice)
        pool = [i for i in pool if int(SAMPLES["y"][i]) == cls]
    if cur is not None and cur.get("sample_idx") in pool and len(pool) > 1:
        pool.remove(cur["sample_idx"])
    rec = sample_record(random.choice(pool))
    gr.Info(f"Đã nạp mẫu UCI-HAR: {CLASSES[rec['truth']]['vi']} (người tham gia #{rec['subject']}).")
    return render_data(rec, channels)


def upload_failed(name, reason, channels):
    """Báo lỗi, bỏ dữ liệu cũ và đưa giao diện về trạng thái chọn tệp."""
    gr.Warning(f"Không tải được tệp {name}: {reason}", duration=8)
    outputs = list(render_data(None, channels))
    outputs[2] = upload_error_html(name, reason)
    return tuple(outputs)


def _reset_parse_pool():
    global PARSE_POOL
    with _POOL_LOCK:
        old, PARSE_POOL = PARSE_POOL, ThreadPoolExecutor(max_workers=2)
    old.shutdown(wait=False, cancel_futures=True)


def too_large(name, size_mb, channels):
    return upload_failed(
        name,
        f"Tệp nặng {size_mb:.1f} MB, vượt giới hạn {MAX_FILE_MB} MB. "
        f"Chỉ cần {SEQ_LEN} mốc × 9 kênh, hãy cắt bớt tệp trước khi tải lên.",
        channels,
    )


def on_file(payload, channels):
    """Bản không trạng thái của on_upload: trình duyệt gửi JSON {name, size, data (base64)} (xem LOAD_FILE_JS)."""
    try:
        d = json.loads(payload)
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(d["name"]))[-100:].lstrip(".") or "tệp"
        if float(d["size"]) > MAX_FILE_MB * 1024 * 1024:
            return too_large(name, float(d["size"]) / (1024 * 1024), channels)
        data = base64.b64decode(d["data"], validate=True)
    except (ValueError, KeyError, TypeError):
        return upload_failed("tệp", "Không nhận được nội dung tệp, hãy thử lại.", channels)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = os.path.join(tmp, name)
        with open(path, "wb") as f:
            f.write(data)
        return on_upload(path, channels)


def on_upload(file_obj, channels):
    path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", "")
    name = os.path.basename(path) or "tệp"
    try:
        size_mb = os.path.getsize(path) / (1024 * 1024)
    except OSError:
        return upload_failed(name, "Không truy cập được tệp vừa tải lên, hãy thử lại.", channels)
    if size_mb > MAX_FILE_MB:
        return too_large(name, size_mb, channels)
    future = PARSE_POOL.submit(parse_signal_file, path)
    try:
        x, n_steps, notes = future.result(timeout=PARSE_TIMEOUT_S)
    except FutureTimeout:
        future.cancel()
        _reset_parse_pool()  # A07: bỏ pool có luồng bị treo để người dùng sau không bị chặn
        return upload_failed(
            name,
            f"Quá {PARSE_TIMEOUT_S} giây vẫn chưa đọc xong tệp (tệp quá lớn hoặc cấu trúc phức tạp).",
            channels,
        )
    except UnicodeDecodeError:
        return upload_failed(name, "Tệp không phải dạng văn bản UTF-8 (có thể là tệp nhị phân hoặc sai định dạng).", channels)
    except Exception as exc:
        return upload_failed(name, f"Sai định dạng — {exc}", channels)
    rec = {
        "x": x,
        "name": os.path.basename(path),
        "source": "file",
        "steps": n_steps,
        "notes": notes,
        "truth": None,
        "subject": None,
        "sample_idx": None,
    }
    gr.Info(f"Đã nạp tệp {rec['name']}.")
    return render_data(rec, channels)


def on_recording(rid, channels, request: gr.Request = None):
    """Nạp bản ghi vừa lưu từ trang /phone (mở bằng nút Ghi trực tiếp) để xem và phân loại như tệp tải lên."""
    if not PHONE.may_use(request):
        raise gr.Error("Chức năng ghi cần chạy bằng: python app.py --phone")
    try:
        meta, x = PHONE.load(rid)
    except KeyError:
        raise gr.Error("Không tìm thấy bản ghi vừa rồi. Hãy ghi lại.")
    notes = [meta["wear"]["message"]] if not meta["wear"]["ok"] else []
    if meta.get("position") == "pocket" and meta["label"] in ("sit", "lie"):
        notes.append("Trong túi quần, ngồi và nằm cho tín hiệu gần giống nhau nên mô hình dễ nhầm hai hoạt động này.")
    gr.Info("Đã nạp bản ghi từ điện thoại.")
    return render_data({
        "x": x.astype(np.float32), "name": rid, "source": "recording", "steps": x.shape[1], "notes": notes,
        "truth": PHONE.keys.index(meta["label"]), "subject": meta["person"], "sample_idx": None,
        "position": meta.get("position", "hip"),
    }, channels)


def on_clear(channels):
    return render_data(None, channels)


def on_channels(cur, channels):
    return waveform_html(cur, channels)


def csv_safe(value):
    """A08: chặn CSV/formula injection khi mở bằng Excel/Sheets."""
    v = str(value)
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def export_path(name):
    """Mỗi lần xuất một thư mục riêng: hai người xuất cùng một giây không ghi đè tệp của nhau."""
    return os.path.join(tempfile.mkdtemp(dir=EXPORT_DIR), name)


def csv_holder(path):
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f'<i hidden class="pp-csv" data-name="{esc(os.path.basename(path))}" data-csv="{data}"></i>'


def with_export(markup, path):
    """→ (HTML, nút xuất CSV). Chế độ không trạng thái: nội dung CSV nằm luôn trong HTML và SAVE_CSV_JS lưu từ đó,
    vì lượt tải về có thể rơi vào container không có tệp."""
    if not STATELESS:
        return markup, gr.DownloadButton(value=path, interactive=bool(path))
    if path:
        markup += csv_holder(path)
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)
    return markup, gr.Button(interactive=bool(path))


def export_prediction_csv(pred):
    path = export_path(f"phonepose_ket_qua_{datetime.now():%Y%m%d_%H%M%S}.csv")
    probs = np.asarray(pred["probs"])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["hang", "hoat_dong", "nhan_mo_hinh", "xac_suat_pct"])
        for rank, i in enumerate(np.argsort(-probs), start=1):
            w.writerow([rank, CLASSES[i]["vi"], CLASSES[i]["en"], f"{probs[i] * 100:.2f}"])
    return path


def export_history_csv(history):
    path = export_path(f"phonepose_lich_su_{datetime.now():%Y%m%d_%H%M%S}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["thoi_gian", "nguon_du_lieu", "du_doan", "do_tin_cay_pct", "nhan_that", "khop"])
        for h in history:
            truth = CLASSES[h["truth"]]["vi"] if h["truth"] is not None else ""
            match = "" if h["truth"] is None else ("co" if h["truth"] == h["pred"] else "khong")
            w.writerow([h["time"], csv_safe(h["name"]), CLASSES[h["pred"]]["vi"], f"{h['conf']:.2f}", truth, match])
    return path


def _smooth(x, k=SQUEEZE_KERNEL):
    t = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0)
    w = torch.ones(9, 1, k) / k
    return torch.nn.functional.conv1d(torch.nn.functional.pad(t, (k // 2, k // 2), mode="replicate"), w, groups=9)


def predict_probs(x):
    """Suy luận một cửa sổ (9 x 128) → (xác suất 6 lớp, cờ 'đáng ngờ').

    A02: kiểm tra tính hợp lệ vật lý. A01: so sánh nhãn trên tín hiệu gốc và đã làm mượt (feature squeezing);
    lệch nhau là dấu hiệu của nhiễu đối kháng → cờ đáng ngờ.
    """
    x = validate_signal(np.asarray(x, dtype=np.float32))
    tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
        squeezed = torch.softmax(model(_smooth(x).to(device)), dim=1).cpu().numpy()[0]
    return probs, bool(np.argmax(probs) != np.argmax(squeezed))


_RATE = defaultdict(deque)
_RATE_LOCK = threading.Lock()


def reset_rate_limit():
    with _RATE_LOCK:
        _RATE.clear()


def check_rate_limit(key):
    """A04: cửa sổ trượt 60 giây cho mỗi client."""
    now = time.time()
    with _RATE_LOCK:
        q = _RATE[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_MIN:
            raise gr.Error(f"Bạn gửi quá {RATE_LIMIT_PER_MIN} yêu cầu/phút. Vui lòng thử lại sau ít giây.")
        q.append(now)


# Bản ghi điện thoại dùng chung predict_probs (gồm validate_signal và cờ đáng ngờ) và giới hạn lượt suy luận
PHONE = PhoneApp(
    CLASSES, CHANNELS, POSTURE_ICONS, predict_probs, check_rate_limit,
    data_dir=os.environ.get("PHONEPOSE_DATA_DIR") or os.path.join(BASE_DIR, "phone_recordings"),
    password=os.environ.get("PHONEPOSE_PASSWORD"),
)


def on_classify(cur, history, request: gr.Request = None):
    no_change = (gr.update(),) * 7
    if cur is None:
        if STATELESS:  # gr.Warning cần hàng đợi mới tới được trình duyệt
            raise gr.Error("Chưa có tín hiệu. Hãy chọn dữ liệu mẫu hoặc tải tệp lên trước.")
        gr.Warning("Chưa có tín hiệu. Hãy chọn dữ liệu mẫu hoặc tải tệp lên trước.")
        return no_change
    if model is None:
        raise gr.Error(f"Không tải được mô hình cotmix_uci_har.pt: {model_error}")
    windows = None
    if cur["source"] == "recording":
        if STATELESS and not PHONE.may_use(request):  # ở chế độ này mã bản ghi do trình duyệt gửi lên
            raise gr.Error("Không tìm thấy bản ghi vừa rồi. Hãy ghi lại.")
        # Phân loại từng cửa sổ rồi lấy trung bình; kết quả được lưu cùng bản ghi để tính vào thống kê
        try:
            saved = PHONE.post_classify({}, cur["name"])
        except Exception as exc:
            raise gr.Error(str(exc.args[0]) if exc.args else "Không phân loại được bản ghi.")
        probs, windows, ms = np.asarray(saved["probs"]), saved["windows"], saved["ms"]
        suspicious = any(w["suspicious"] for w in windows)
    else:
        check_rate_limit(getattr(getattr(request, "client", None), "host", None) or "local")
        start = time.perf_counter()
        try:
            probs, suspicious = predict_probs(cur["x"])
        except ValueError as exc:
            raise gr.Error(str(exc))
        ms = (time.perf_counter() - start) * 1000
    pred = {
        "probs": probs.tolist(),
        "ms": ms,
        "time": datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
        "name": cur["name"],
        "truth": cur["truth"],
        "suspicious": suspicious,
        "windows": windows,
    }
    best = int(np.argmax(probs))
    history = list(history or []) + [
        {"time": pred["time"], "name": cur["name"], "pred": best, "conf": float(probs[best]) * 100, "truth": cur["truth"]}
    ]
    return (
        pred,
        pipeline_html(2),
        result_html(pred),
        distribution_html(pred),
        *with_export(ranking_html(pred), export_prediction_csv(pred)),
        history,
    )


def on_history_change(history):
    return (
        *with_export(history_html(history), export_history_csv(history) if history else None),
        gr.Button(interactive=bool(history)),
    )


def freeze(v):
    """Tín hiệu trong trạng thái → danh sách số, để gửi được cho trình duyệt giữ."""
    return {**v, "x": np.round(v["x"], 6).tolist()} if isinstance(v, dict) and isinstance(v.get("x"), np.ndarray) else v


def thaw(v):
    if not (isinstance(v, dict) and "x" in v):
        return v
    try:
        x = np.asarray(v["x"], dtype=np.float32)
    except (ValueError, TypeError):
        x = np.empty(0)
    if x.ndim != 2 or x.shape[0] != len(CHANNELS):
        raise gr.Error("Tín hiệu không hợp lệ. Hãy nạp lại dữ liệu.")
    return {**v, "x": x}


def notice_html(message):
    return f'<div class="pp-notice" role="alert" data-t="{time.time()}">{esc(message)}</div>' if message else ""


def wire(trigger, fn, inputs, outputs, **kwargs):
    """Gắn hàm sự kiện. Chế độ không trạng thái: đổi trạng thái qua lại dạng JSON và tự hiện lỗi ở ô notice,
    vì thông báo của Gradio cần hàng đợi mới tới được trình duyệt."""
    if not STATELESS:
        return trigger(fn, inputs, outputs, **EVENT, **kwargs)

    @functools.wraps(fn)
    def run(*args, **kw):
        try:
            out = fn(*(thaw(a) for a in args), **kw)
            out, message = (out if isinstance(out, tuple) else (out,)), ""
        except gr.Error as exc:
            out, message = (gr.skip(),) * len(outputs), exc.message
        except Exception:
            traceback.print_exc()
            out, message = (gr.skip(),) * len(outputs), "Có lỗi khi xử lý. Hãy thử lại."
        return *(freeze(v) for v in out), notice_html(message)
    return trigger(run, inputs, [*outputs, notice], **EVENT, **kwargs)


def session_state(value):
    return gr.JSON(freeze(value), visible="hidden") if STATELESS else gr.State(value)


def show_view(name):
    views = ["analyze", "history", "prepare", "phone"]
    return [gr.Column(visible=(v == name)) for v in views] + [
        gr.Button(elem_classes=["pp-nav", "active"] if v == name else ["pp-nav"]) for v in views
    ]


# -------------------- CSS --------------------
# Gradio có luật ".prose * { color: ... }" đè màu lên mọi phần tử con, nên phần "Đặt lại" bên dưới
# trả màu về kế thừa và các màu riêng của PhonePose cần !important.
# Tương phản AA: màu trạng thái (#0E9F6E, #B26A00) chỉ dùng cho icon/viền, chữ dùng --pp-text.
CSS = r"""
:root, .dark {
  color-scheme: light;
  --pp-bg: #F4F7FC;
  --pp-surface: #FFFFFF;
  --pp-surface-2: #F6F9FE;
  --pp-border: #E3EAF5;
  --pp-border-strong: #C9D7EC;
  --pp-text: #0F2747;
  --pp-text-2: #4A5F7E;
  --pp-muted: #5F7290;
  --pp-primary: #1D6FE8;
  --pp-primary-hover: #155CC7;
  --pp-primary-soft: #E8F1FE;
  --pp-success: #0E9F6E;
  --pp-success-soft: #E3F7EF;
  --pp-danger: #D9363E;
  --pp-danger-soft: #FDECEC;
  --pp-warn: #B26A00;
  --pp-warn-soft: #FFF5E0;
  --pp-radius: 16px;
  --pp-radius-sm: 10px;
  --pp-gutter: clamp(16px, 3vw, 40px);
  --pp-shadow: 0 1px 2px rgba(15, 39, 71, .04), 0 4px 16px rgba(15, 39, 71, .05);
  --body-text-color: var(--pp-text);
  --body-background-fill: var(--pp-bg);
}

/* ---------- Đặt lại ---------- */
html { scroll-padding-top: 96px; }
body, gradio-app, .gradio-container, .main, .wrap, .contain { background: var(--pp-bg) !important; color: var(--pp-text) !important; }
.gradio-container { max-width: none !important; margin: 0 !important; padding: 0 !important; font-family: "Be Vietnam Pro", system-ui, -apple-system, "Segoe UI", sans-serif !important; }
.gradio-container main, .gradio-container .main, .gradio-container .app { max-width: none !important; margin: 0 !important; padding: 0 !important; }
footer { display: none !important; }
.gradio-container .prose, .gradio-container .html-container { padding: 0 !important; overflow: visible !important; }
html .gradio-container .prose * { color: inherit; }
.gradio-container .prose :is(h1, h2, h3, p, ul, ol, dl, dd, pre) { margin: 0 !important; }
.gradio-container .prose :is(ul, ol) { padding: 0 !important; list-style: none !important; }
.gradio-container .prose li { margin: 0 !important; }
.gradio-container button { white-space: nowrap; font-family: inherit !important; }
.ico { flex: none; vertical-align: middle; }
.gradio-container em { font-style: normal; font-weight: 600; }
.gradio-container :is(button, a, input, [tabindex]):focus-visible, .gradio-container label:has(input:focus-visible) { outline: 3px solid var(--pp-primary) !important; outline-offset: 2px !important; }

/* ---------- Thanh điều hướng ---------- */
#pp-topbar {
  position: sticky; top: 0; z-index: 50; align-items: center !important; gap: 4px !important; flex-wrap: nowrap !important;
  min-height: 72px; padding: 0 max(var(--pp-gutter), calc(50% - 640px)) !important;
  background: rgba(255, 255, 255, .95) !important; backdrop-filter: blur(8px);
  border: 0 !important; border-bottom: 1px solid var(--pp-border) !important; border-radius: 0 !important;
}
#pp-topbar > * { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
#pp-topbar > #pp-brand-col { flex: 1 1 auto !important; }
#pp-topbar :is(.block, .html-container) { background: transparent !important; border: 0 !important; box-shadow: none !important; padding: 0 !important; }
.pp-brand { display: flex; align-items: center; gap: 10px; font-size: 21px; letter-spacing: -.4px; }
.pp-brand b { font-weight: 800; }
.pp-brand i { color: var(--pp-primary) !important; font-style: normal; font-weight: 800; }
button.pp-nav {
  min-height: 44px; padding: 0 14px !important; border: 0 !important; border-radius: var(--pp-radius-sm) !important;
  background: transparent !important; box-shadow: none !important; color: var(--pp-text-2) !important;
  font-size: 15px !important; font-weight: 500 !important; cursor: pointer; transition: background-color .16s ease, color .16s ease;
}
button.pp-nav:hover { background: var(--pp-surface-2) !important; color: var(--pp-primary-hover) !important; }
button.pp-nav.active { background: var(--pp-primary-soft) !important; color: var(--pp-primary-hover) !important; font-weight: 600 !important; }
.pp-status { display: inline-flex; align-items: center; gap: 8px; margin-left: 12px; font-size: 14px; font-weight: 500; color: var(--pp-text-2) !important; white-space: nowrap; }
.pp-status .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--pp-success); }
.pp-status.err { color: var(--pp-text) !important; font-weight: 600; }
.pp-status.err .dot { background: var(--pp-danger); }

/* ---------- Khung trang ---------- */
.pp-view { width: 100%; max-width: calc(1280px + 2 * var(--pp-gutter)) !important; margin: 0 auto !important; padding: 28px var(--pp-gutter) 56px !important; gap: 20px !important; }
#pp-hero { align-items: center !important; gap: 24px 48px !important; }
.pp-hero h1 { font-size: clamp(24px, 2.5vw, 32px); font-weight: 700; letter-spacing: -.02em; line-height: 1.28; text-wrap: balance; }
.pp-hero p { margin-top: 6px !important; color: var(--pp-text-2) !important; font-size: 15px; line-height: 1.6; max-width: 62ch; }
#pp-main { gap: 20px !important; }
.pp-col { gap: 20px !important; }
.pp-card { padding: 22px !important; gap: 16px !important; background: var(--pp-surface) !important; border: 1px solid var(--pp-border) !important; border-radius: var(--pp-radius) !important; box-shadow: var(--pp-shadow) !important; }
.pp-view .block, .pp-view .form, .pp-view .html-container { background: transparent !important; border: 0 !important; box-shadow: none !important; padding: 0 !important; overflow: visible !important; }
.pp-head { display: flex; align-items: flex-start; gap: 12px; }
.pp-head h2 { font-size: 19px; font-weight: 700; line-height: 1.45; }
.pp-head p { font-size: 14px; line-height: 1.55; color: var(--pp-muted) !important; }
.pp-n { flex: none; display: grid; place-items: center; width: 28px; height: 28px; border-radius: 8px; background: var(--pp-primary-soft); color: var(--pp-primary-hover) !important; font-size: 15px; font-weight: 700; }
.pp-h3 { font-size: 16px; font-weight: 700; line-height: 1.45; }
/* Bốn góc khung ngắm, lấy từ logo */
.pp-corners::before, .pp-corners::after, .pp-result:not(.empty)::before, .pp-result:not(.empty)::after { content: ""; position: absolute; width: 24px; height: 24px; border: 3px solid var(--pp-primary); }
.pp-corners::before { left: -1px; top: -1px; border-width: 3px 0 0 3px; border-radius: 14px 0 0 0; }
.pp-result:not(.empty)::before { right: -1px; top: -1px; border-width: 3px 3px 0 0; border-radius: 0 14px 0 0; }
.pp-result:not(.empty)::after { left: -1px; bottom: -1px; border-width: 0 0 3px 3px; border-radius: 0 0 0 14px; }
.pp-corners::after { right: -1px; bottom: -1px; border-width: 0 3px 3px 0; border-radius: 0 0 14px 0; }

/* ---------- Nút ---------- */
.gradio-container button.pp-btn { min-height: 44px; padding: 0 18px !important; border-radius: var(--pp-radius-sm) !important; box-shadow: none !important; font-size: 15px !important; font-weight: 600 !important; cursor: pointer; transition: background-color .16s ease, border-color .16s ease, color .16s ease; }
.gradio-container button.pp-btn-primary { background: var(--pp-primary) !important; border: 1px solid var(--pp-primary) !important; color: #fff !important; }
.gradio-container button.pp-btn-primary:hover { background: var(--pp-primary-hover) !important; border-color: var(--pp-primary-hover) !important; }
.gradio-container button.pp-btn-soft { background: var(--pp-primary-soft) !important; border: 1px solid #CFE0FB !important; color: var(--pp-primary-hover) !important; }
.gradio-container button.pp-btn-soft:hover { background: #D9E8FD !important; }
.gradio-container button.pp-btn-ghost { background: var(--pp-surface) !important; border: 1px solid var(--pp-border-strong) !important; color: var(--pp-text) !important; }
.gradio-container button.pp-btn-ghost:hover { border-color: var(--pp-primary) !important; color: var(--pp-primary-hover) !important; }
.gradio-container button.pp-btn-quiet { padding: 0 10px !important; background: transparent !important; border: 1px solid transparent !important; color: var(--pp-text-2) !important; font-weight: 500 !important; text-decoration: underline; text-underline-offset: 3px; }
.gradio-container button.pp-btn-quiet:hover { background: var(--pp-surface-2) !important; color: var(--pp-primary-hover) !important; }
.gradio-container #pp-classify { width: 100%; min-height: 54px; font-size: 17px !important; }
.gradio-container button:disabled { opacity: .5 !important; cursor: not-allowed !important; }

/* ---------- Ghi bằng điện thoại ---------- */
.pp-phone { display: flex; flex-wrap: wrap; gap: 24px 36px; align-items: center; }
.pp-phone img { width: 240px; height: 240px; margin: 0 !important; border: 1px solid var(--pp-border); border-radius: 14px; }
.pp-phone > div { flex: 1 1 300px; }
.gradio-container .prose .pp-phone-steps { display: grid; gap: 12px; padding-left: 22px !important; list-style: decimal !important; font-size: 15px; line-height: 1.6; max-width: 62ch; }
.pp-phone code { padding: 2px 6px; border-radius: 6px; background: var(--pp-surface-2); font-size: .92em; }
.pp-phone-links { display: flex; flex-wrap: wrap; gap: 4px 24px; margin-top: 16px !important; }
.pp-phone-links a { display: inline-flex; align-items: center; min-height: 44px; color: var(--pp-primary-hover) !important; font-weight: 600; text-underline-offset: 3px; }

.pp-win-h { margin-top: 18px !important; }
.pp-wins { margin-top: 6px !important; font-size: 14px; }
.pp-wins li { display: grid; grid-template-columns: 108px 1fr 44px; gap: 8px; align-items: center; min-height: 34px; border-bottom: 1px solid var(--pp-border); }
.pp-wins li:last-child { border-bottom: 0; }
.pp-wins .pp-dot { margin-right: 8px; }
.pp-wins li span:first-child { color: var(--pp-muted) !important; font-variant-numeric: tabular-nums; }
.pp-wins li b { text-align: right; font-variant-numeric: tabular-nums; }

/* ---------- Bước 1: nạp dữ liệu ---------- */
#pp-input-card { scroll-margin-top: 92px; }
#pp-sources { gap: 20px 28px !important; align-items: stretch !important; }
#pp-sources > .column { gap: 12px !important; }
#pp-file-col { padding-left: 28px !important; border-left: 1px solid var(--pp-border) !important; }
.pp-lab b { display: block; font-size: 15px; font-weight: 600; line-height: 1.5; }
.pp-lab span { display: block; font-size: 14px; line-height: 1.55; color: var(--pp-muted) !important; }
#pp-current { align-items: center !important; gap: 8px !important; flex-wrap: nowrap !important; padding-top: 16px; border-top: 1px solid var(--pp-border); }
#pp-current > .column { flex: 1 1 0 !important; min-width: 0 !important; }
#pp-current > button { flex: 0 0 auto !important; width: auto !important; margin-right: -10px; }
#pp-current:has(.pp-file.empty, .pp-file.error) > button { display: none !important; }
.pp-file { display: flex; align-items: flex-start; gap: 14px; }
.pp-file-ico { flex: none; display: grid; place-items: center; width: 44px; height: 44px; border-radius: 12px; background: var(--pp-primary-soft); color: var(--pp-primary) !important; }
.pp-file-meta { min-width: 0; }
.pp-file-name { font-size: 15px; font-weight: 600; line-height: 1.5; overflow-wrap: anywhere; }
.pp-file-sub { font-size: 14px; line-height: 1.55; color: var(--pp-text-2) !important; overflow-wrap: anywhere; }
.pp-file.empty .pp-file-ico { background: var(--pp-surface-2); color: var(--pp-muted) !important; }
.pp-file.error { padding: 14px 16px; border: 1px solid var(--pp-danger); border-radius: 12px; background: var(--pp-danger-soft); }
.pp-file.error .pp-file-ico { background: #fff; color: var(--pp-danger) !important; }
.pp-file.error .pp-file-sub { color: var(--pp-text) !important; }
.pp-note { display: flex; gap: 10px; align-items: flex-start; margin-top: 12px; padding: 10px 14px; border-radius: var(--pp-radius-sm); background: var(--pp-surface-2); font-size: 14px; line-height: 1.55; }
.pp-note .ico { margin-top: 3px; color: var(--pp-primary) !important; }
.pp-note.warn { background: var(--pp-warn-soft); }
.pp-note.warn .ico { color: var(--pp-warn) !important; }

/* Chip chọn hoạt động mẫu và kênh */
.pp-chips .wrap { display: flex !important; flex-wrap: wrap !important; gap: 8px !important; background: transparent !important; }
.pp-chips .wrap[data-testid="status-tracker"] { display: none !important; }
.pp-chips label { display: inline-flex !important; align-items: center; gap: 8px; min-height: 40px; padding: 0 14px !important; border: 1px solid var(--pp-border-strong) !important; border-radius: 999px !important; background: var(--pp-surface) !important; box-shadow: none !important; color: var(--pp-text) !important; font-size: 14px !important; font-weight: 500 !important; cursor: pointer; transition: border-color .16s ease, background-color .16s ease; }
.pp-chips label > span { margin: 0 !important; color: inherit !important; }
.pp-chips label:hover { border-color: var(--pp-primary) !important; }
.pp-chips label.selected, .pp-chips label:has(input:checked) { border-color: var(--pp-primary) !important; background: var(--pp-primary-soft) !important; color: var(--pp-primary-hover) !important; font-weight: 600 !important; }
.pp-chips input { accent-color: var(--pp-primary); }
.pp-chips input[type="checkbox"]:not(:checked) { border: 1.5px solid var(--pp-muted) !important; background: #fff !important; }
.pp-chips [data-testid="block-info"] { display: block; margin-bottom: 8px !important; padding: 0 !important; border: 0 !important; background: transparent !important; color: var(--pp-text) !important; font-size: 14px !important; font-weight: 600 !important; }
#pp-sample input { position: absolute !important; width: 1px !important; height: 1px !important; opacity: 0; }
#pp-sample label { position: relative; }
#pp-channels label { --k: var(--pp-muted); }
#pp-channels label::after { content: ""; width: 14px; height: 4px; border-radius: 2px; background: var(--k); }
/*CHANNEL_DOTS*/

/* ---------- Bước 3: dạng sóng, chỉ hiện khi đã có kết quả phân loại ---------- */
#pp-main:not(:has(.pp-result:not(.empty))) :is(#pp-wave-view, #pp-wave-card > :has(#pp-channels), #pp-channels, #pp-wave-facts), #pp-main:has(.pp-result:not(.empty)) #pp-wave-wait { display: none !important; }
#pp-wave-wait .pp-empty { margin-top: 14px; }
.pp-legend { display: flex; flex-wrap: wrap; gap: 4px 20px; margin: 14px 0 12px; font-size: 14px; color: var(--pp-text-2) !important; }
.pp-legend span { display: inline-flex; align-items: center; gap: 8px; }
.pp-legend i { width: 18px; height: 4px; border-radius: 2px; }
.pp-legend b { color: var(--pp-text) !important; font-weight: 600; font-variant-numeric: tabular-nums; }
.pp-chart { display: grid; grid-template-columns: 46px 1fr; padding-top: 8px; }
.pp-ylab, .pp-xlab { position: relative; font-size: 12px; line-height: 1; color: var(--pp-muted) !important; font-variant-numeric: tabular-nums; }
.pp-ylab span { position: absolute; right: 10px; transform: translateY(-50%); }
.pp-xlab { grid-column: 2; height: 24px; }
.pp-xlab span { position: absolute; top: 9px; transform: translateX(-50%); }
.pp-xlab span:first-child { transform: none; }
.pp-xlab span:last-child { transform: translateX(-100%); }
.pp-plot { position: relative; height: clamp(200px, 24vw, 270px); cursor: crosshair; touch-action: pan-y; }
.pp-wave { display: block; width: 100%; height: 100%; overflow: visible; }
.pp-wave polyline { fill: none; stroke-width: 2; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
.pp-wave .grid { stroke: #E9EFF8; stroke-width: 1; vector-effect: non-scaling-stroke; }
.pp-wave .grid.zero { stroke: var(--pp-border-strong); }
.pp-cursor { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--pp-primary); pointer-events: none; }
.pp-axis { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 20px; margin-top: 6px !important; font-size: 13px; line-height: 1.6; color: var(--pp-muted) !important; }
.pp-time { font-variant-numeric: tabular-nums; }
.pp-metrics { display: flex; flex-wrap: wrap; gap: 6px 24px; padding-top: 16px; border-top: 1px solid var(--pp-border); font-size: 14px; color: var(--pp-text-2) !important; }
.pp-metrics b { color: var(--pp-text) !important; font-weight: 600; }

/* ---------- Tiến trình 6 bước ---------- */
.pp-steps { display: flex; }
.pp-steps li { position: relative; flex: 1 1 0; display: flex; flex-direction: column; align-items: center; gap: 6px; text-align: center; font-size: 13px; line-height: 1.35; color: var(--pp-muted) !important; }
.pp-steps li:not(:last-child)::after { content: ""; position: absolute; top: 10px; left: calc(50% + 15px); right: calc(-50% + 15px); height: 2px; background: var(--pp-border-strong); }
.pp-steps li.done:not(:last-child)::after { background: var(--pp-primary); }
.pp-steps .n { display: grid; place-items: center; width: 22px; height: 22px; border-radius: 50%; border: 2px solid var(--pp-border-strong); background: var(--pp-surface); }
.pp-steps li.done .n { border-color: var(--pp-primary); background: var(--pp-primary); color: #fff !important; }
.pp-steps li.active .n { border-color: var(--pp-primary); }
.pp-steps li:is(.done, .active) .t { color: var(--pp-text) !important; font-weight: 500; }

/* ---------- Bước 2: kết quả ---------- */
#pp-result-card { scroll-margin-top: 92px; }
.pp-result { position: relative; padding: 26px 24px 22px; border-radius: var(--pp-radius); background: color-mix(in srgb, var(--c) 9%, white); animation: pp-in .28s ease-out; }
.pp-result.empty { padding: 0; background: none; animation: none; }
@keyframes pp-in { from { opacity: 0; transform: translateY(6px); } }
.pp-tile { flex: none; display: grid; place-items: center; width: 80px; height: 80px; border-radius: 18px; background: #fff; color: var(--c) !important; }
.pp-result-top { display: flex; align-items: center; gap: 18px; }
.pp-result-k { font-size: 14px; color: var(--pp-text-2) !important; }
.pp-result-name { font-size: clamp(28px, 2.7vw, 36px); font-weight: 800; line-height: 1.2; letter-spacing: -.02em; text-wrap: balance; }
.pp-result-conf { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 14px; margin-top: 16px; }
.pp-result-conf b { font-size: 46px; font-weight: 700; line-height: 1.15; letter-spacing: -.02em; font-variant-numeric: tabular-nums; }
.pp-level { display: inline-flex; align-items: center; gap: 8px; font-size: 15px; font-weight: 600; }
.pp-level::before { content: ""; width: 10px; height: 10px; border-radius: 50%; background: var(--pp-success); }
.pp-level.mid::before { background: var(--pp-warn); }
.pp-level.low::before { background: var(--pp-danger); }
.pp-truth { display: flex; align-items: center; gap: 8px; margin-top: 12px; font-size: 15px; }
.pp-truth b { font-weight: 600; }
.pp-truth.ok .ico, .pp-tag.ok .ico { color: var(--pp-success) !important; }
.pp-truth.bad .ico, .pp-tag.bad .ico { color: var(--pp-danger) !important; }
.pp-result-sub { margin-top: 12px; font-size: 14px; line-height: 1.6; color: var(--pp-text-2) !important; }
.pp-strip { display: flex; gap: 2px; height: 12px; border-radius: 6px; overflow: hidden; }
.pp-strip i { flex: 0 1 0; min-width: 3px; }
.pp-rank { display: grid; gap: 2px; margin-top: 8px !important; }
.pp-rank li { display: grid; grid-template-columns: 10px 152px 1fr 50px; align-items: center; gap: 10px; min-height: 34px; font-size: 14px; }
.pp-rank .track { height: 10px; border-radius: 5px; background: #EDF2FA; overflow: hidden; }
.pp-rank .fill { height: 100%; border-radius: 5px; }
.pp-rank b { text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
.pp-rank li:first-child:not(.none) span { font-weight: 700; }
.pp-rank .none { color: var(--pp-muted) !important; }
.pp-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; }
.pp-src { margin-top: 10px !important; font-size: 13px; color: var(--pp-muted) !important; overflow-wrap: anywhere; }

/* ---------- Trạng thái trống và đang xử lý ---------- */
.pp-empty { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; min-height: 208px; padding: 26px 18px; border: 1.5px dashed var(--pp-border-strong); border-radius: var(--pp-radius); background: var(--pp-surface-2); text-align: center; }
.pp-empty.tall { min-height: 260px; margin-top: 14px; }
.pp-empty b { font-size: 16px; font-weight: 600; }
.pp-empty span { max-width: 42ch; font-size: 14px; line-height: 1.6; color: var(--pp-text-2) !important; }
.pp-empty .ico { margin-bottom: 4px; color: var(--pp-primary) !important; }
.pp-busy { display: flex; align-items: center; justify-content: center; gap: 14px; min-height: 208px; border-radius: var(--pp-radius); background: var(--pp-primary-soft); font-size: 16px; font-weight: 600; }
.pp-busy.slim { min-height: 62px; }
.pp-busy::before { content: ""; width: 22px; height: 22px; border: 3px solid #B9D3FA; border-top-color: var(--pp-primary); border-radius: 50%; animation: pp-spin .9s linear infinite; }
@keyframes pp-spin { to { transform: rotate(1turn); } }
body:not([data-pp-busy="classify"]) #pp-busy-classify, body:not([data-pp-busy="file"]) #pp-busy-file, #pp-dist:not(:has(.pp-strip)) { display: none !important; }
body[data-pp-busy="classify"] :is(#pp-result, #pp-dist), body[data-pp-busy="file"] #pp-current { display: none !important; }
body[data-pp-busy] #pp-classify { pointer-events: none; opacity: .6; }

/* ---------- Lịch sử, chuẩn bị dữ liệu ---------- */
.pp-totals { display: flex; flex-wrap: wrap; gap: 16px 56px; margin-bottom: 18px !important; }
.pp-totals dt { font-size: 14px; color: var(--pp-text-2) !important; }
.pp-totals dd { font-size: 28px; font-weight: 700; line-height: 1.35; font-variant-numeric: tabular-nums; }
.pp-table-wrap { overflow-x: auto; border: 1px solid var(--pp-border); border-radius: 12px; }
.gradio-container .pp-table :is(thead, tbody, tr) { border: 0 !important; }
.gradio-container .pp-table { width: 100%; margin: 0 !important; border: 0 !important; border-collapse: collapse; font-size: 14px; }
.gradio-container .pp-table :is(th, td) { padding: 12px 16px !important; border: 0 !important; border-bottom: 1px solid var(--pp-border) !important; text-align: left; vertical-align: middle; }
.gradio-container .pp-table th { background: var(--pp-surface-2); color: var(--pp-text-2) !important; font-size: 13px; font-weight: 600; white-space: nowrap; }
.gradio-container .pp-table tr:last-child td { border-bottom: 0 !important; }
.gradio-container .pp-table .num { text-align: right; font-variant-numeric: tabular-nums; }
.gradio-container .pp-table th.num:first-child, .gradio-container .pp-table td.num:first-child { width: 80px; }
.pp-table .nowrap { white-space: nowrap; }
.pp-table td.name { max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pp-table .pp-dot { margin-right: 10px; }
.pp-table b { font-weight: 600; }
.pp-tag { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }
.pp-guide { display: grid; gap: 14px; }
.pp-guide .pp-h3 { margin-top: 16px !important; }
.pp-rules { display: grid; grid-template-columns: 1fr 1fr; gap: 20px 48px; }
.pp-rules dt { font-size: 15px; font-weight: 600; }
.pp-rules dd { font-size: 15px; line-height: 1.65; color: var(--pp-text-2) !important; }
.gradio-container .pp-guide code { padding: 1px 6px; border: 0; border-radius: 5px; background: var(--pp-primary-soft); color: var(--pp-text) !important; font-size: 13px; }
.gradio-container .pp-code { padding: 16px 18px; border: 1px solid var(--pp-border); border-radius: 12px; background: var(--pp-surface-2); font: 13px/1.7 ui-monospace, "Cascadia Mono", Consolas, monospace; overflow-x: auto; white-space: pre; }
.pp-toolbar { align-items: center !important; }

/* ---------- Thông báo nổi ---------- */
.toast-wrap { top: auto !important; left: 20px !important; bottom: 20px !important; right: auto !important; width: min(380px, calc(100vw - 32px)) !important; }
.toast-body { border: 1px solid var(--pp-border-strong) !important; border-radius: 12px !important; background: var(--pp-surface) !important; box-shadow: 0 8px 28px rgba(15, 39, 71, .14) !important; }
.toast-title { font-size: 0 !important; }
.toast-title::after { content: "Thông báo"; font-size: 15px; font-weight: 600; color: var(--pp-text); }
.toast-title.warning::after { content: "Cảnh báo"; }
.toast-title.error::after { content: "Có lỗi"; }

/* ---------- Màn hình nhỏ ---------- */
@media (max-width: 1040px) {
  #pp-hero { flex-direction: column !important; align-items: stretch !important; }
  #pp-hero > * { min-width: 0 !important; }
  #pp-main { flex-direction: column !important; }
  #pp-main > * { width: 100% !important; min-width: 0 !important; }
  /* Một cột: nạp dữ liệu, phân loại, rồi mới tới dạng sóng */
  #pp-main > .pp-col { display: contents !important; }
  #pp-main .pp-card { width: 100% !important; }
  #pp-wave-card { order: 3; }
}
@media (max-width: 860px) {
  #pp-topbar { display: grid !important; grid-template-columns: repeat(4, auto) 1fr; row-gap: 6px !important; padding-block: 10px 8px !important; }
  #pp-topbar > #pp-brand-col { grid-column: 1 / 5; }
  #pp-topbar > :last-child { grid-column: 5; grid-row: 1; justify-self: end; }
  #pp-topbar > button { grid-row: 2; }
}
@media (max-width: 640px) {
  .pp-view { padding-top: 20px !important; }
  .pp-card { padding: 18px 16px !important; }
  #pp-topbar { grid-template-columns: repeat(4, 1fr); }
  #pp-topbar > #pp-brand-col { grid-column: 1 / 3; }
  #pp-topbar > :last-child { grid-column: 3 / 5; }
  button.pp-nav { width: 100% !important; padding: 0 4px !important; font-size: 13px !important; letter-spacing: -.01em; white-space: normal !important; line-height: 1.25 !important; }
  .pp-status { margin: 0; font-size: 13px; }
  #pp-file-col { padding: 18px 0 0 !important; border-left: 0 !important; border-top: 1px solid var(--pp-border) !important; }
  #pp-current { flex-direction: column !important; align-items: stretch !important; }
  #pp-current > button { align-self: flex-start; margin: 0 0 0 48px; }
  .pp-steps li { font-size: 12px; }
  #pp-channels .wrap { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  #pp-channels label { gap: 6px; padding: 0 9px !important; font-size: 13px !important; min-height: 44px; }
  #pp-channels label::after { margin-left: auto; }
  .pp-rules { grid-template-columns: 1fr; }
  .pp-totals { gap: 12px 32px; }
  .pp-chart { grid-template-columns: 40px 1fr; }
  .pp-rank li { grid-template-columns: 10px 142px 1fr 48px; gap: 8px; }
  .pp-tile { width: 68px; height: 68px; }
  .pp-toolbar button { flex: 1 1 auto !important; }
}
@media (max-width: 370px) {
  .pp-brand { gap: 7px; font-size: 18px; }
  .pp-brand svg { width: 32px; height: 32px; }
  .pp-status { gap: 6px; font-size: 12px; }
  button.pp-nav { white-space: normal !important; line-height: 1.25 !important; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
""".replace(
    "/*CHANNEL_DOTS*/",
    "\n".join(f"#pp-channels label:nth-of-type({i}) {{ --k: {c['color']}; }}" for i, c in enumerate(CHANNELS, start=1)),
)

# Chạy một lần khi tải trang: ép giao diện sáng, bổ sung ARIA, con trỏ đọc giá trị trên biểu đồ
ON_LOAD_JS = """
() => {
  document.documentElement.lang = 'vi';
  document.body.classList.remove('dark');
  document.querySelector('gradio-app')?.classList.remove('dark');
  document.getElementById('pp-result')?.setAttribute('aria-live', 'polite');

  const syncNav = () => document.querySelectorAll('button.pp-nav').forEach(b =>
    b.classList.contains('active') ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current'));
  syncNav();
  const bar = document.getElementById('pp-topbar');
  if (bar) new MutationObserver(syncNav).observe(bar, { subtree: true, attributes: true, attributeFilter: ['class'] });

  // Ghi trực tiếp: điện thoại thì mở trang ghi phủ toàn màn hình, máy tính (không có cảm biến) thì sang mục có mã QR
  let layer = null;
  const closeRecorder = () => { layer?.remove(); layer = null; document.documentElement.classList.remove('pp-rec-open'); };
  window.ppOpenRecorder = async () => {
    const guide = () => [...document.querySelectorAll('button.pp-nav')].at(-1)?.click();
    if (!window.matchMedia('(pointer: coarse)').matches) return guide();
    // Hỏi trước: nếu máy chủ không bật ghi (403) thì chỉ sang trang hướng dẫn, đừng phủ màn hình bằng trang lỗi
    const status = await fetch('phone', { cache: 'no-store' }).then(r => r.status, () => 0);
    if (status === 401) { location.assign('phone/login?next=/'); return; }
    if (status !== 200) return guide();
    closeRecorder();
    layer = document.createElement('iframe');
    layer.id = 'pp-recorder'; layer.title = 'Ghi trực tiếp từ cảm biến';
    layer.allow = 'accelerometer; gyroscope; magnetometer; screen-wake-lock; autoplay; vibrate';
    layer.src = 'phone';
    document.body.append(layer);
    document.documentElement.classList.add('pp-rec-open');
    layer.focus();
  };
  window.addEventListener('message', e => {
    if (e.origin !== location.origin || !layer || e.source !== layer.contentWindow || !e.data?.phonepose) return;
    closeRecorder();
    if (e.data.phonepose === 'use') { window.ppRecId = String(e.data.id); document.getElementById('pp-rec-load')?.click(); }
    document.getElementById('pp-input-card')?.scrollIntoView({ block: 'start' });
  });

  // Chế độ không trạng thái: tự đọc tệp rồi gửi nội dung, không qua kho tệp tạm của máy chủ (xem LOAD_FILE_JS)
  const picker = Object.assign(document.createElement('input'), { type: 'file', accept: '.csv,.txt,.json,.npy', hidden: true });
  window.ppPickFile = () => picker.click();
  picker.addEventListener('change', () => {
    if (!picker.files[0]) return;
    window.ppFile = picker.files[0]; picker.value = '';
    document.getElementById('pp-file-load')?.click();
  });
  if (document.getElementById('pp-file-load')) document.body.append(picker);

  const probe = (plot, t) => {
    const w = JSON.parse(plot.dataset.wave), last = w.v[0].length - 1;
    t = Math.max(0, Math.min(last, t));
    const cursor = plot.querySelector('.pp-cursor'), host = plot.closest('.prose');
    cursor.hidden = false;
    cursor.style.left = (100 * t / last) + '%';
    host.querySelectorAll('.pp-legend b').forEach((b, i) => { b.textContent = w.v[i][t].toFixed(3); });
    const when = `Mốc ${t} (${(t / w.hz).toFixed(2)} giây)`;
    host.querySelector('.pp-time').textContent = when;
    plot.setAttribute('aria-valuenow', t);
    plot.setAttribute('aria-valuetext', when + ': ' + w.ch.map((c, i) => c + ' ' + w.v[i][t]).join(', '));
  };
  const point = e => {
    const plot = e.target.closest?.('.pp-plot');
    if (!plot) return;
    const r = plot.getBoundingClientRect();
    probe(plot, Math.round((e.clientX - r.left) / r.width * plot.getAttribute('aria-valuemax')));
  };
  document.addEventListener('pointermove', point);
  document.addEventListener('pointerdown', point);
  document.addEventListener('keydown', e => {
    const plot = e.target.closest?.('.pp-plot');
    const move = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10, Home: -999, End: 999 }[e.key];
    if (!plot || !move) return;
    e.preventDefault();
    probe(plot, Number(plot.getAttribute('aria-valuenow')) + move);
  });
}
"""

# Mã bản ghi do trang /phone gửi sang, không phải do người dùng gõ
LOAD_REC_JS = "(_, channels) => [window.ppRecId || '', channels]"
LOAD_FILE_JS = """
async (_, channels) => {
  const f = window.ppFile, size = f?.size ?? 0;
  const data = !f || size > %d ? '' : await new Promise(done => {
    const r = new FileReader();
    r.onload = () => done(r.result.split(',')[1] || ''); r.onerror = () => done('');
    r.readAsDataURL(f);
  });
  return [f ? JSON.stringify({ name: f.name, size, data }) : '', channels];
}
""" % (MAX_FILE_MB * 1024 * 1024)
SAVE_CSV_JS = """
() => {
  const src = document.querySelector('#%s .pp-csv');
  if (!src) return;
  const url = URL.createObjectURL(new Blob([Uint8Array.from(atob(src.dataset.csv), c => c.charCodeAt(0))], { type: 'text/csv' }));
  Object.assign(document.createElement('a'), { href: url, download: src.dataset.name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}
"""
BUSY_CLASSIFY_JS = "() => { document.body.dataset.ppBusy = 'classify'; }"
BUSY_FILE_JS = "() => { document.body.dataset.ppBusy = 'file'; }"

# Phân loại xong: bỏ trạng thái chờ; trên màn hình nhỏ thì cuộn tới kết quả nếu nó nằm ngoài khung nhìn
AFTER_CLASSIFY_JS = """
() => {
  delete document.body.dataset.ppBusy;
  const box = document.getElementById('pp-result');
  if (!box?.querySelector('.pp-result-name')) return;
  const r = box.getBoundingClientRect();
  if (r.top >= 0 && r.bottom <= window.innerHeight) return;
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.getElementById('pp-result-card')?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
}
"""

# Khi tải tệp lỗi: cuộn về khu vực chọn tệp và đặt focus vào nút "Chọn tệp"
AFTER_UPLOAD_JS = """
() => {
  delete document.body.dataset.ppBusy;
  if (!document.querySelector('#pp-input-card .pp-file.error')) return;
  const card = document.getElementById('pp-input-card');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  card?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
  const btn = document.getElementById('pp-upload-btn');
  (btn?.tagName === 'BUTTON' ? btn : btn?.querySelector('button'))?.focus({ preventScroll: true });
}
"""

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
#pp-recorder { position: fixed; inset: 0; z-index: 1000; width: 100%; height: 100%; border: 0; background: #F4F7FC; }
#pp-notice, #pp-notice * { overflow: visible; }
#pp-notice { position: fixed; top: 16px; right: 16px; left: auto; width: min(420px, calc(100vw - 32px)); z-index: 900; height: 0; min-height: 0; padding: 0; pointer-events: none; }
.pp-notice { box-sizing: border-box; width: fit-content; max-width: 100%; margin-left: auto; padding: 14px 18px; background: #FDECEC; color: #0F2747;
  border: 1px solid #F3B4B4; border-radius: 10px; box-shadow: 0 4px 16px rgba(15,39,71,.12); font: 500 15px/1.5 "Be Vietnam Pro", system-ui, sans-serif;
  animation: pp-notice 8s forwards; }
@keyframes pp-notice { 0%, 92% { opacity: 1; } 100% { opacity: 0; visibility: hidden; } }
html.pp-rec-open, html.pp-rec-open body { overflow: hidden; }
#pp-rec-load, #pp-file-load { display: none !important; }
/* Gradio thêm tiền tố ".contain" vào mọi luật @media của CSS, nên luật cho phần tử nằm ngoài vùng đó đặt ở đây. */
@media (max-width: 640px) {
  /* Thông báo nằm trên thanh điều hướng để không che kết quả */
  body .toast-wrap { top: 8px !important; bottom: auto !important; left: 16px !important; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
</style>
"""

THEME = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    font=["Be Vietnam Pro", "system-ui", "sans-serif"],
)

# Gradio 6 chuyển css/theme/js/head từ Blocks sang launch()
GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6
UI_KWARGS = dict(css=CSS, theme=THEME, js=ON_LOAD_JS, head=HEAD)

INITIAL = sample_record(int(np.where(SAMPLES["y"] == 4)[0][1])) if SAMPLES is not None else None
SAMPLE_CHOICES = ["Ngẫu nhiên"] + [c["vi"] for c in CLASSES]
CHANNEL_CHOICES = [(c["key"], c["key"]) for c in CHANNELS]

ExportButton = gr.Button if STATELESS else gr.DownloadButton
template_value = {} if STATELESS else {"value": TEMPLATE_CSV}
# Hàng đợi của Gradio cần hai yêu cầu (gửi rồi nghe kết quả) tới cùng một container
EVENT = dict(show_progress="hidden", **({"queue": False} if STATELESS else {}))

with gr.Blocks(title="PhonePose · Nhận diện hoạt động từ cảm biến", **({} if GRADIO_6 else UI_KWARGS)) as demo:
    current_state = session_state(INITIAL)
    pred_state = session_state(None)
    history_state = session_state([])
    notice = gr.HTML("", elem_id="pp-notice", visible=STATELESS)

    # -------------------- Thanh điều hướng --------------------
    with gr.Row(elem_id="pp-topbar", equal_height=True):
        with gr.Column(elem_id="pp-brand-col", scale=1, min_width=160):
            # Thanh này luôn hiện nên giữ luôn tệp CSV mẫu cho nút tải ở các trang
            gr.HTML(brand_html() + (csv_holder(TEMPLATE_CSV) if STATELESS and TEMPLATE_CSV else ""))
        nav_analyze = gr.Button("Phân tích tín hiệu", elem_classes=["pp-nav", "active"], scale=0, min_width=0)
        nav_history = gr.Button("Lịch sử phân loại", elem_classes=["pp-nav"], scale=0, min_width=0)
        nav_prepare = gr.Button("Chuẩn bị dữ liệu", elem_classes=["pp-nav"], scale=0, min_width=0)
        nav_phone = gr.Button("Ghi bằng điện thoại", elem_classes=["pp-nav"], scale=0, min_width=0)
        gr.HTML(status_pill_html())

    # -------------------- Trang Phân tích tín hiệu --------------------
    with gr.Column(visible=True, elem_classes=["pp-view"]) as view_analyze:
        with gr.Row(elem_id="pp-hero"):
            with gr.Column(scale=1, min_width=300):
                gr.HTML(
                    '<div class="pp-hero"><h1>Nhận diện hoạt động từ tín hiệu cảm biến</h1>'
                    "<p>Nạp một cửa sổ tín hiệu rồi bấm phân loại để biết đây là hoạt động nào trong sáu hoạt động, kèm dạng sóng để đối chiếu.</p></div>"
                )
            with gr.Column(scale=1, min_width=300):
                pipeline = gr.HTML(pipeline_html(1 if INITIAL is not None else 0))

        with gr.Row(elem_id="pp-main", equal_height=False):
            # Cột trái: nạp dữ liệu, xem sóng (sau khi phân loại)
            with gr.Column(scale=8, min_width=480, elem_classes=["pp-col"]):
                with gr.Column(elem_classes=["pp-card"], elem_id="pp-input-card"):
                    gr.HTML(head_html("Nạp dữ liệu", n=1))
                    with gr.Row(elem_id="pp-sources"):
                        with gr.Column(scale=6, min_width=280):
                            gr.HTML('<div class="pp-lab"><b>Dữ liệu mẫu</b><span>Cửa sổ thật từ tập kiểm thử UCI-HAR.</span></div>')
                            sample_choice = gr.Radio(
                                SAMPLE_CHOICES,
                                value="Ngẫu nhiên",
                                label="Hoạt động của dữ liệu mẫu",
                                show_label=False,
                                elem_id="pp-sample",
                                elem_classes=["pp-chips"],
                            )
                            btn_sample = gr.Button("Dùng dữ liệu mẫu", elem_classes=["pp-btn", "pp-btn-soft"])
                        with gr.Column(scale=4, min_width=220, elem_id="pp-file-col"):
                            gr.HTML(
                                '<div class="pp-lab"><b>Dữ liệu của bạn</b>'
                                "<span>Ghi thẳng từ cảm biến điện thoại, bỏ túi quần hoặc cài ở hông.</span></div>"
                            )
                            btn_record = gr.Button("Ghi trực tiếp", elem_classes=["pp-btn", "pp-btn-soft"], elem_id="pp-rec-btn")
                            gr.HTML(
                                f'<div class="pp-lab"><span>Hoặc tải tệp CSV, TXT, JSON, NPY, tối đa {MAX_FILE_MB}&nbsp;MB, {SEQ_LEN} mốc ×&nbsp;9 kênh.</span></div>'
                            )
                            upload_look = dict(elem_classes=["pp-btn", "pp-btn-ghost"], elem_id="pp-upload-btn")
                            if STATELESS:
                                btn_upload = gr.Button("Chọn tệp", **upload_look)
                            else:
                                btn_upload = gr.UploadButton(
                                    "Chọn tệp", file_types=[".csv", ".txt", ".json", ".npy"], file_count="single", **upload_look
                                )
                            btn_template = ExportButton(
                                "Tải tệp CSV mẫu", **template_value, elem_classes=["pp-btn", "pp-btn-quiet"]
                            )
                    gr.HTML('<div class="pp-busy slim" role="status">Đang đọc tệp…</div>', elem_id="pp-busy-file")
                    rec_id = gr.Textbox(visible=False)
                    btn_rec_load = gr.Button("Nạp bản ghi", elem_id="pp-rec-load")
                    if STATELESS:
                        file_payload = gr.Textbox(visible=False)
                        btn_file_load = gr.Button("Nạp tệp", elem_id="pp-file-load")
                    with gr.Row(elem_id="pp-current"):
                        with gr.Column(scale=1, min_width=200):
                            file_card = gr.HTML(file_card_html(INITIAL))
                        btn_clear = gr.Button("Xóa dữ liệu", elem_classes=["pp-btn", "pp-btn-quiet"], scale=0, min_width=0)

                with gr.Column(elem_classes=["pp-card"], elem_id="pp-wave-card"):
                    gr.HTML(wave_wait_html(), elem_id="pp-wave-wait")
                    wave_html = gr.HTML(waveform_html(INITIAL, DEFAULT_CHANNELS), elem_id="pp-wave-view")
                    channel_pick = gr.CheckboxGroup(
                        CHANNEL_CHOICES,
                        value=DEFAULT_CHANNELS,
                        label="Kênh hiển thị",
                        elem_id="pp-channels",
                        elem_classes=["pp-chips"],
                    )
                    metrics = gr.HTML(metrics_html(INITIAL), elem_id="pp-wave-facts")

            # Cột phải: phân loại, đọc kết quả
            with gr.Column(scale=5, min_width=360, elem_classes=["pp-col"]):
                with gr.Column(elem_classes=["pp-card"], elem_id="pp-result-card"):
                    gr.HTML(head_html("Phân loại và đọc kết quả", n=2))
                    btn_classify = gr.Button("Phân loại tư thế", elem_classes=["pp-btn", "pp-btn-primary"], elem_id="pp-classify")
                    gr.HTML('<div class="pp-busy" role="status">Đang phân loại tín hiệu…</div>', elem_id="pp-busy-classify")
                    result = gr.HTML(result_html(None), elem_id="pp-result")
                    dist = gr.HTML(distribution_html(None), elem_id="pp-dist")
                    rank = gr.HTML(ranking_html(None), elem_id="pp-rank")
                    btn_export = ExportButton(
                        "Xuất kết quả CSV", interactive=False, elem_classes=["pp-btn", "pp-btn-ghost"]
                    )

    # -------------------- Trang Lịch sử phân loại --------------------
    with gr.Column(visible=False, elem_classes=["pp-view"]) as view_history:
        with gr.Row(elem_classes=["pp-toolbar"]):
            with gr.Column(scale=1, min_width=280):
                gr.HTML(
                    '<div class="pp-hero"><h1>Lịch sử phân loại</h1>'
                    "<p>Các lượt phân loại trong phiên làm việc này. Tải lại trang sẽ xóa danh sách.</p></div>"
                )
            btn_hist_clear = gr.Button(
                "Xóa lịch sử", interactive=False, elem_classes=["pp-btn", "pp-btn-ghost"], scale=0, min_width=120
            )
            btn_hist_export = ExportButton(
                "Xuất lịch sử CSV", interactive=False, elem_classes=["pp-btn", "pp-btn-primary"], scale=0, min_width=170
            )
        with gr.Column(elem_classes=["pp-card"]):
            hist_html = gr.HTML(history_html([]), elem_id="pp-history")

    # -------------------- Trang Chuẩn bị dữ liệu --------------------
    with gr.Column(visible=False, elem_classes=["pp-view"]) as view_prepare:
        with gr.Row(elem_classes=["pp-toolbar"]):
            with gr.Column(scale=1, min_width=280):
                gr.HTML(
                    '<div class="pp-hero"><h1>Chuẩn bị dữ liệu</h1>'
                    "<p>Cách sắp xếp tệp tín hiệu để mô hình đọc đúng.</p></div>"
                )
            btn_template_2 = ExportButton(
                "Tải tệp CSV mẫu", **template_value, elem_classes=["pp-btn", "pp-btn-primary"], scale=0, min_width=170
            )
        with gr.Column(elem_classes=["pp-card"]):
            gr.HTML(data_guide_html())

    # -------------------- Trang Ghi bằng điện thoại --------------------
    with gr.Column(visible=False, elem_classes=["pp-view"]) as view_phone:
        gr.HTML(
            '<div class="pp-hero"><h1>Ghi bằng điện thoại</h1>'
            "<p>Ghi cảm biến thật, phân loại ngay và lưu lại để kiểm thử mô hình. Dữ liệu này không dùng để huấn luyện.</p></div>"
        )
        with gr.Column(elem_classes=["pp-card"]):
            gr.HTML(phone_html())

    # -------------------- Sự kiện --------------------
    data_outputs = [current_state, pred_state, file_card, wave_html, metrics, pipeline, result, dist, rank, btn_export]
    classify_outputs = [pred_state, pipeline, result, dist, rank, btn_export, history_state]

    wire(btn_sample.click, on_use_sample, [sample_choice, current_state, channel_pick], data_outputs)
    if STATELESS:
        btn_upload.click(None, None, None, js="() => window.ppPickFile()")
        btn_file_load.click(None, None, None, js=BUSY_FILE_JS)
        loaded = wire(btn_file_load.click, on_file, [file_payload, channel_pick], data_outputs, js=LOAD_FILE_JS)
        btn_export.click(None, None, None, js=SAVE_CSV_JS % "pp-rank")
        btn_hist_export.click(None, None, None, js=SAVE_CSV_JS % "pp-history")
        for b in (btn_template, btn_template_2):
            b.click(None, None, None, js=SAVE_CSV_JS % "pp-brand-col")
    else:
        btn_upload.upload(None, None, None, js=BUSY_FILE_JS)
        loaded = btn_upload.upload(on_upload, [btn_upload, channel_pick], data_outputs, **EVENT)
    loaded.then(None, None, None, js=AFTER_UPLOAD_JS)
    btn_record.click(None, None, None, js="() => window.ppOpenRecorder()")
    wire(btn_rec_load.click, on_recording, [rec_id, channel_pick], data_outputs, js=LOAD_REC_JS)
    wire(btn_clear.click, on_clear, [channel_pick], data_outputs)
    wire(channel_pick.change, on_channels, [current_state, channel_pick], [wave_html])
    btn_classify.click(None, None, None, js=BUSY_CLASSIFY_JS)
    wire(btn_classify.click, on_classify, [current_state, history_state], classify_outputs).then(
        None, None, None, js=AFTER_CLASSIFY_JS
    )

    wire(history_state.change, on_history_change, history_state, [hist_html, btn_hist_export, btn_hist_clear])
    btn_hist_clear.click(lambda: [], None, history_state, **EVENT)

    nav_outputs = [view_analyze, view_history, view_prepare, view_phone, nav_analyze, nav_history, nav_prepare, nav_phone]
    nav_analyze.click(lambda: show_view("analyze"), None, nav_outputs, **EVENT)
    nav_history.click(lambda: show_view("history"), None, nav_outputs, **EVENT)
    nav_prepare.click(lambda: show_view("prepare"), None, nav_outputs, **EVENT)
    nav_phone.click(lambda: show_view("phone"), None, nav_outputs, **EVENT)

interface = demo


def run_phone(launch_kwargs, port, tunnel):
    """Mở địa chỉ HTTPS cho điện thoại, luôn có mật khẩu. Dùng đường hầm thì chỉ nghe trên 127.0.0.1;
    --tunnel lan thì nghe trong mạng nội bộ bằng chứng chỉ tự ký, không cần phần mềm đường hầm."""
    password = PHONE.sessions.password or phone_tunnel.new_password()
    PHONE.sessions.password = password
    exe = phone_tunnel.find_cloudflared()
    if tunnel == "auto":
        tunnel = "cloudflared" if exe else "gradio"
    if tunnel == "cloudflared" and not exe:
        sys.exit("Chưa cài cloudflared. Cài bằng: winget install Cloudflare.cloudflared, hoặc dùng --tunnel gradio")
    cert = key = fingerprint = None
    if tunnel == "lan":
        ip = phone_tunnel.lan_ip()
        cert, key, fingerprint = phone_tunnel.self_signed_cert(ip)
        launch_kwargs = {**launch_kwargs, "ssl_certfile": cert, "ssl_keyfile": key, "ssl_verify": False}
    else:
        launch_kwargs = {**launch_kwargs, "server_name": "127.0.0.1"}
    demo.launch(**launch_kwargs, share=tunnel == "gradio", prevent_thread_lock=True)
    if tunnel == "lan":
        base = f"https://{ip}:{port}"
    elif tunnel == "cloudflared":
        base = phone_tunnel.start_cloudflared(exe, port)
    else:
        base = demo.share_url if tunnel == "gradio" else None
    if tunnel != "none" and not (base and phone_tunnel.reachable(base, cert)):
        sys.exit("Địa chỉ cho điện thoại không phản hồi. Nếu phần mềm bảo mật chặn đường hầm, cho điện thoại vào cùng "
                 "Wi-Fi với máy tính rồi chạy: python app.py --phone --tunnel lan")
    print("\n" + "=" * 60)
    if base:
        PHONE.public_url = base.rstrip("/") + "/"
        print(phone_tunnel.qr_ascii(PHONE.public_url))
        print("Điện thoại :", PHONE.public_url)
    print(f"Máy tính   : {'https' if cert else 'http'}://localhost:{port}")
    print("Mật khẩu   :", password)
    if tunnel == "lan":
        print("Vân tay    :", fingerprint)
        note = ("Điện thoại phải vào cùng Wi-Fi. Trình duyệt sẽ cảnh báo vì chứng chỉ do máy này tự ký: "
                "chỉ bấm tiếp tục khi địa chỉ đúng như trên. ")
    else:
        note = "Đây là địa chỉ công khai. " if base else "Chưa mở đường hầm nên điện thoại chưa vào được. "
    print(note + "Nhấn Ctrl+C để đóng khi ghi xong.\n" + "=" * 60, flush=True)
    demo.block_thread()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhonePose")
    parser.add_argument("--phone", action="store_true", help="mở địa chỉ HTTPS có mật khẩu để ghi bằng điện thoại")
    parser.add_argument("--tunnel", choices=["auto", "cloudflared", "gradio", "lan", "none"], default="auto")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows cp1252
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=QUEUE_MAX_SIZE, default_concurrency_limit=QUEUE_CONCURRENCY)
    launch_kwargs = dict(
        server_name="0.0.0.0",
        server_port=port,
        max_file_size=HARD_UPLOAD_LIMIT,
        app_kwargs=PHONE.app_kwargs(),
        **(UI_KWARGS if GRADIO_6 else {}),
    )
    if args.phone:
        run_phone(launch_kwargs, port, args.tunnel)
    else:
        demo.launch(**launch_kwargs)
