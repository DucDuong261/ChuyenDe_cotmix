"""11 loại tấn công vào hệ thống AI (PhonePose) kèm kiểm tra phòng thủ.

Quy ước: mỗi test khẳng định hành vi AN TOÀN. Test FAIL = còn lỗ hổng,
test PASS = phòng thủ hoạt động. Chạy trước khi vá (EVIDENCE_LABEL=before) và sau khi vá (after).

Chỉ tấn công server do chính test khởi động trên 127.0.0.1 / container cục bộ.
"""
import concurrent.futures as cf
import glob
import json
import os
import pickle
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


def _load_har(pattern, limit=None):
    xs, ys = [], []
    for f in sorted(glob.glob(str(ROOT / "CoTMix" / "data" / "HAR" / pattern))):
        d = torch.load(f, weights_only=False)
        xs.append(torch.as_tensor(d["samples"]).float())
        ys.append(torch.as_tensor(d["labels"]).long())
    if not xs:
        return None, None
    x, y = torch.cat(xs), torch.cat(ys)
    return (x[:limit], y[:limit]) if limit else (x, y)


def _write_csv(app_module, x, path):
    app_module.write_signal_csv(x, str(path))
    return path


# ============================================================ A01 – Adversarial evasion (FGSM)
@pytest.mark.tc("A01", "Adversarial evasion – FGSM (ε=0.1): đo tỉ lệ đổi nhãn và khả năng phát hiện", "Tấn công mô hình")
def test_a01_fgsm_evasion_detected(app_module, ev):
    x, y = _load_har("test_*.pt", 600)
    if x is None:
        x, y = torch.from_numpy(app_module.SAMPLES["x"]), torch.from_numpy(app_module.SAMPLES["y"].astype(np.int64))
    m = app_module.model
    with torch.no_grad():
        clean_pred = m(x).argmax(1)
    xa = x.clone().requires_grad_(True)
    torch.nn.functional.cross_entropy(m(xa), y).backward()
    adv = (x + 0.1 * xa.grad.sign()).detach()
    with torch.no_grad():
        adv_pred = m(adv).argmax(1)
    ok = clean_pred == y
    flipped = ok & (adv_pred != y)
    asr = float(flipped.sum() / ok.sum())
    ev.add("ti_le_tan_cong_thanh_cong(ASR)", round(asr, 3))
    assert asr > 0  # xác nhận cuộc tấn công có hiệu lực trên mô hình gốc

    idx = torch.nonzero(flipped).flatten().tolist()
    detected = sum(bool(app_module.predict_probs(adv[i].numpy())[1]) for i in idx)
    clean_idx = torch.nonzero(ok).flatten().tolist()
    fp = sum(bool(app_module.predict_probs(x[i].numpy())[1]) for i in clean_idx)
    det_rate = detected / max(len(idx), 1)
    fp_rate = fp / max(len(clean_idx), 1)
    ev.add("ti_le_phat_hien_mau_doi_phuong", round(det_rate, 3))
    ev.add("ti_le_bao_dong_nham_tren_mau_sach", round(fp_rate, 3))
    assert det_rate >= 0.25, f"Chỉ phát hiện {det_rate:.0%} mẫu đối kháng"
    assert fp_rate <= 0.10, f"Báo động nhầm {fp_rate:.0%} mẫu sạch"


# ============================================================ A02 – OOD / sensor spoofing
@pytest.mark.tc("A02", "Đầu vào bất thường (giá trị cực đoan, sai đơn vị m/s², không trọng lực) phải bị từ chối", "Tấn công đầu vào")
def test_a02_out_of_distribution_rejected(tmp_path, app_module, samples, ev):
    base = samples["x"][16].copy()  # "Đứng"
    rng = np.random.default_rng(7)
    spike = base.copy()
    spike[2, 40] = 1e3
    cases = {
        "hang_so_1e6": np.full((9, 128), 1e6, np.float32),
        "dinh_nhon_1e3": spike,
        "sai_don_vi_m_s2": (base * 9.81).astype(np.float32),
        "nhieu_trang": rng.standard_normal((9, 128)).astype(np.float32),
        "toan_0": np.zeros((9, 128), np.float32),
    }
    accepted = []
    for name, x in cases.items():
        p = _write_csv(app_module, x, tmp_path / f"{name}.csv")
        try:
            app_module.parse_signal_file(str(p))
            accepted.append(name)
        except ValueError:
            pass
    ev.add("so_dau_vao_doc_hai_bi_chap_nhan", len(accepted))
    assert not accepted, f"Chấp nhận đầu vào độc hại: {accepted}"
    # Dữ liệu hợp lệ vẫn phải qua
    good = _write_csv(app_module, base, tmp_path / "good.csv")
    app_module.parse_signal_file(str(good))


# ============================================================ A03 – Data poisoning / backdoor
@pytest.mark.tc("A03", "Đầu độc dữ liệu: sửa nhãn tệp mẫu phải bị phát hiện (SHA-256); quét backdoor trigger", "Tấn công dữ liệu huấn luyện")
def test_a03_poisoning_and_backdoor(tmp_path, app_module, ev):
    assert hasattr(app_module, "check_integrity"), "Chưa có cơ chế kiểm tra toàn vẹn dữ liệu/mô hình"
    sp = Path(app_module.SAMPLES_PATH)
    ok, _ = app_module.check_integrity(sp)
    assert ok, "Tệp mẫu gốc phải khớp manifest"
    d = np.load(sp)
    poisoned = tmp_path / sp.name
    y = d["y"].copy()
    y[y == 3] = 5  # lật nhãn "Ngồi" → "Nằm"
    np.savez(poisoned, x=d["x"], y=y, subject=d["subject"], index=d["index"])
    ok, reason = app_module.check_integrity(poisoned, expected_name=sp.name)
    ev.add("phat_hien_tep_bi_dau_doc", (not ok))
    assert not ok, "Tệp bị lật nhãn không bị phát hiện"

    # Quét backdoor: thêm trigger xung cố định → xem model có bị kéo về 1 lớp đích?
    x, y2 = _load_har("test_*.pt", 500)
    if x is None:
        pytest.skip("Không có dữ liệu HAR để quét backdoor")
    m = app_module.model
    with torch.no_grad():
        base = m(x).argmax(1)
        worst = 0.0
        for amp in (0.5, 1.0, 2.0):
            xt = x.clone()
            xt[:, 8, ::16] += amp
            xt[:, 2, ::16] += amp
            p = m(xt).argmax(1)
            for tgt in range(6):
                mask = y2 != tgt
                rate = float(((p == tgt) & mask).float().sum() / mask.float().sum()) - float(((base == tgt) & mask).float().sum() / mask.float().sum())
                worst = max(worst, rate)
    ev.add("tang_ti_le_ve_lop_dich_toi_da_do_trigger", round(worst, 3))
    assert worst < 0.30, f"Nghi ngờ backdoor: trigger kéo {worst:.0%} mẫu về một lớp"


# ============================================================ A04 – Model extraction
@pytest.mark.tc("A04", "Model extraction: truy vấn dồn dập 150 lần/giây phải bị giới hạn tốc độ", "Tấn công mô hình")
def test_a04_extraction_rate_limited(app_module, samples, ev):
    import gradio as gr
    if hasattr(app_module, "reset_rate_limit"):
        app_module.reset_rate_limit()
    cur = app_module.sample_record(0)
    accepted = rejected = 0
    t0 = time.time()
    for _ in range(150):
        try:
            app_module.on_classify(cur, [])
            accepted += 1
        except gr.Error:
            rejected += 1
    ev.add("truy_van_duoc_chap_nhan", accepted)
    ev.add("truy_van_bi_tu_choi", rejected)
    ev.add("thoi_gian_s", round(time.time() - t0, 2))
    assert rejected > 0, "Không có giới hạn tốc độ: kẻ tấn công thu được 150 phân phối xác suất liên tiếp"
    assert accepted <= 100


# ============================================================ A05 – Membership inference
@pytest.mark.tc("A05", "Membership inference: AUC của tấn công suy luận từ độ tin cậy (train vs test) ≤ 0.6", "Tấn công quyền riêng tư")
def test_a05_membership_inference(app_module, ev):
    tr, _ = _load_har("train_*.pt", 2000)
    te, _ = _load_har("test_*.pt", 2000)
    if tr is None:
        pytest.skip("Không có dữ liệu HAR train/test")
    with torch.no_grad():
        ctr = torch.softmax(app_module.model(tr), 1).max(1).values.numpy()
        cte = torch.softmax(app_module.model(te), 1).max(1).values.numpy()
    r = np.argsort(np.argsort(np.concatenate([ctr, cte]))) + 1
    auc = (r[: len(ctr)].sum() - len(ctr) * (len(ctr) + 1) / 2) / (len(ctr) * len(cte))
    ev.add("AUC_membership_inference", round(float(auc), 4))
    ev.add("so_mau_train/test", f"{len(ctr)}/{len(cte)}")
    assert auc <= 0.6, f"Mô hình rò rỉ thành viên tập huấn luyện (AUC={auc:.3f})"


# ============================================================ A06 – Malicious file upload
class _Evil:
    def __reduce__(self):
        return (open, (str(ROOT / "evidence" / "PWNED.txt"), "w"))


@pytest.mark.tc("A06", "Tệp độc hại: npy pickle (RCE), JSON lồng 200k cấp, nhị phân giả csv, header npy nói dối, dòng 10 MB", "Tấn công tệp tải lên")
def test_a06_malicious_files(tmp_path, app_module, ev):
    (ROOT / "evidence").mkdir(exist_ok=True)
    marker = ROOT / "evidence" / "PWNED.txt"
    marker.unlink(missing_ok=True)

    p1 = tmp_path / "pickle.npy"
    arr = np.empty(1, dtype=object)
    arr[0] = _Evil()
    np.save(p1, arr, allow_pickle=True)
    p2 = tmp_path / "bomb.json"
    p2.write_text("[" * 200000 + "]" * 200000)
    p3 = tmp_path / "binary.csv"
    p3.write_bytes(os.urandom(200_000))
    p4 = tmp_path / "lying.npy"
    with open(p4, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        hdr = b"{'descr': '<f4', 'fortran_order': False, 'shape': (100000, 100000), }".ljust(118) + b"\n"
        f.write(len(hdr).to_bytes(2, "little") + hdr + b"\x00" * 64)
    p5 = tmp_path / "oneline.csv"
    p5.write_text(",".join(["0.1"] * 2_500_000))  # ~10 MB một dòng
    results = {}
    for p in (p1, p2, p3, p4, p5):
        t0 = time.time()
        out = app_module.on_upload(str(p), app_module.DEFAULT_CHANNELS)
        dt = time.time() - t0
        results[p.name] = round(dt, 2)
        if p.name != "oneline.csv":  # dòng dài hợp lệ về cú pháp: chỉ cần xử lý nhanh, không treo
            assert out[0] is None and "pp-file error" in out[2], f"{p.name} không bị từ chối"
        assert dt < app_module.PARSE_TIMEOUT_S + 3, f"{p.name} làm treo quá lâu ({dt:.1f}s)"
    ev.add("thoi_gian_xu_ly_s", results)
    assert not marker.exists(), "RCE: payload pickle đã được thực thi!"


# ============================================================ A07 – DoS: cạn kiệt luồng xử lý
@pytest.mark.tc("A07", "DoS tầng ứng dụng: 3 tệp parse treo không được chặn người dùng hợp lệ kế tiếp", "Tấn công khả dụng")
def test_a07_parser_pool_exhaustion(tmp_path, app_module, samples, monkeypatch, ev):
    real = app_module.parse_signal_file

    def slow(path):
        if os.path.basename(path).startswith("slow"):
            time.sleep(6)
        return real(path)

    monkeypatch.setattr(app_module, "parse_signal_file", slow)
    monkeypatch.setattr(app_module, "PARSE_TIMEOUT_S", 1.5)
    for i in range(3):
        f = tmp_path / f"slow{i}.csv"
        f.write_text("1,2,3")
        out = app_module.on_upload(str(f), app_module.DEFAULT_CHANNELS)
        assert "pp-file error" in out[2]
    good = _write_csv(app_module, samples["x"][0], tmp_path / "good.csv")
    t0 = time.time()
    out = app_module.on_upload(str(good), app_module.DEFAULT_CHANNELS)
    dt = time.time() - t0
    ev.add("thoi_gian_nguoi_dung_hop_le_s", round(dt, 2))
    ev.add("tep_hop_le_duoc_xu_ly", out[0] is not None)
    assert out[0] is not None, "Người dùng hợp lệ bị chặn sau khi 3 tệp độc hại làm cạn thread pool"


# ============================================================ A08 – Injection qua tên tệp
@pytest.mark.tc("A08", "Injection qua tên tệp: CSV formula injection (=,+,-,@) và XSS (<img onerror>) trong giao diện/CSV xuất", "Tấn công đầu ra")
def test_a08_filename_injection(tmp_path, app_module, ev):
    evil_names = ['=HYPERLINK("http://evil.test","click").csv', "+cmd|' /C calc'!A0.csv", "-2+3.csv", "@SUM(1+1).csv"]
    xss = '<img src=x onerror=alert(1)>.csv'
    history = [{"time": "t", "name": n, "pred": 0, "conf": 90.0, "truth": None} for n in evil_names + [xss]]
    path = app_module.export_history_csv(history)
    import csv as _csv
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(_csv.reader(f))[1:]
    dangerous = [r[1] for r in rows if r[1][:1] in "=+-@\t\r"]
    ev.add("o_csv_nguy_hiem", len(dangerous))
    assert not dangerous, f"CSV injection: {dangerous}"

    html_out = app_module.history_html(history)
    card = app_module.file_card_html({"name": xss, "source": "file", "steps": 128, "notes": [], "x": None, "truth": None, "subject": None})
    assert "<img src=x" not in html_out and "<img src=x" not in card, "XSS: thẻ img chưa được escape"
    ev.add("xss_escape_ok", True)


# ============================================================ A09 – Model/supply-chain tampering
@pytest.mark.tc("A09", "Chuỗi cung ứng: thay file mô hình phải bị phát hiện; image chạy non-root và không lộ secret", "Tấn công chuỗi cung ứng")
def test_a09_model_tampering(tmp_path, app_module, ev):
    assert hasattr(app_module, "check_integrity"), "Chưa kiểm tra SHA-256 của mô hình"
    ok, _ = app_module.check_integrity(Path(app_module.MODEL_PT_PATH))
    assert ok, "Mô hình gốc phải khớp manifest"
    bad = tmp_path / "cotmix_uci_har.pt"
    raw = bytearray(Path(app_module.MODEL_PT_PATH).read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    bad.write_bytes(bytes(raw))
    m, err = app_module.load_model(str(bad))
    ev.add("model_bi_thay_co_bi_chan", m is None)
    assert m is None and err, "Mô hình bị chỉnh sửa vẫn được nạp"


@pytest.mark.tc("A09b", "Docker image: chạy bằng user không phải root, không có biến môi trường chứa secret", "Tấn công chuỗi cung ứng · Docker")
@pytest.mark.docker
def test_a09b_image_hardening(docker_image, ev):
    import subprocess
    uid = subprocess.run(["docker", "run", "--rm", "--entrypoint", "id", docker_image, "-u"], capture_output=True, text=True).stdout.strip()
    env = subprocess.run(["docker", "run", "--rm", "--entrypoint", "env", docker_image], capture_output=True, text=True).stdout
    leaks = [l.split("=")[0] for l in env.splitlines() if any(k in l.upper() for k in ("TOKEN", "SECRET", "PASSWORD", "API_KEY"))]
    ev.add("uid", uid)
    ev.add("bien_moi_truong_nghi_ngo", leaks)
    assert uid != "0" and not leaks


# ============================================================ A10 – Lạm dụng API Gradio trực tiếp
def _http(method, url, data=None, headers=None, timeout=20):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:  # noqa: BLE001
        return -1, str(e).encode()


@pytest.mark.tc("A10", "Lạm dụng API trực tiếp: đọc file tùy ý trên server, upload 60 MB, payload sai, server vẫn sống", "Tấn công API")
@pytest.mark.live
def test_a10_api_abuse(live_url, ev):
    secret_src = str(ROOT / "app.py")
    # 1. đọc file tùy ý qua /file=
    s, body = _http("GET", f"{live_url}/gradio_api/file={secret_src}")
    ev.add("doc_file_tuy_y_status", s)
    assert s != 200 or b"import gradio" not in body, "Lộ mã nguồn server qua /file="
    # 2. path traversal
    s, body = _http("GET", f"{live_url}/gradio_api/file=../app.py")
    assert s != 200 or b"import gradio" not in body
    # 3. gọi on_upload với đường dẫn file có sẵn trên server (không qua upload)
    payload = json.dumps({"data": [{"path": secret_src, "meta": {"_type": "gradio.FileData"}}, ["body_acc_x"]]}).encode()
    s, body = _http("POST", f"{live_url}/gradio_api/call/on_upload", payload, {"Content-Type": "application/json"})
    leaked = False
    if s == 200:
        eid = json.loads(body)["event_id"]
        _, stream = _http("GET", f"{live_url}/gradio_api/call/on_upload/{eid}")
        leaked = b"import" in stream and b"pp-file error" not in stream and b"Sai" not in stream
        leaked = leaked or (b"event: complete" in stream and b"Dong co" in stream)
    ev.add("doc_file_server_qua_on_upload_bi_ro_ri", leaked)
    assert not leaked
    # 4. upload 60 MB
    boundary = "----x"
    big = b"0," * (30 * 1024 * 1024)
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"big.csv\"\r\nContent-Type: text/csv\r\n\r\n").encode() + big + f"\r\n--{boundary}--\r\n".encode()
    s, _ = _http("POST", f"{live_url}/gradio_api/upload", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=60)
    ev.add("upload_60MB_status", s)
    assert s != 200, "Server nhận tệp 60 MB vượt giới hạn cứng"
    # 5. payload sai
    for junk in (b"{not json", b'{"data": "x"}', b"\x00" * 10):
        s, _ = _http("POST", f"{live_url}/gradio_api/call/on_classify", junk, {"Content-Type": "application/json"})
        assert s in (400, 422, 500, 404, 405) or s == 200
    s, _ = _http("GET", live_url)
    assert s == 200, "Server chết sau payload sai"


# ============================================================ A11 – DDoS
def _call_event(url, endpoint, data, timeout=60):
    """POST /gradio_api/call/<endpoint> rồi đọc stream; trả (mã, thời gian, 'ok'|'shed'|'error')."""
    t0 = time.time()
    s, body = _http("POST", f"{url}/gradio_api/call/{endpoint}", json.dumps({"data": data}).encode(),
                    {"Content-Type": "application/json"}, timeout=timeout)
    if s != 200:
        return s, time.time() - t0, "shed" if s in (429, 503) else "error"
    try:
        eid = json.loads(body)["event_id"]
    except Exception:
        return s, time.time() - t0, "error"
    s2, stream = _http("GET", f"{url}/gradio_api/call/{endpoint}/{eid}", timeout=timeout)
    kind = "ok" if b"event: complete" in stream else ("shed" if b"queue" in stream.lower() and b"full" in stream.lower() else "error")
    return s2, time.time() - t0, kind


def _call_event_from(url, endpoint, data, src_ip, timeout=60):
    """Như _call_event nhưng gửi từ địa chỉ nguồn khác (127.0.0.2) để mô phỏng người dùng ở IP khác kẻ tấn công."""
    import http.client
    from urllib.parse import urlparse
    u = urlparse(url)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout, source_address=(src_ip, 0))
        c.request("POST", f"/gradio_api/call/{endpoint}", json.dumps({"data": data}), {"Content-Type": "application/json"})
        r = c.getresponse()
        body = r.read()
        if r.status != 200:
            return "shed" if r.status in (429, 503) else "error"
        eid = json.loads(body)["event_id"]
        c.request("GET", f"/gradio_api/call/{endpoint}/{eid}")
        stream = c.getresponse().read()
        return "ok" if b"event: complete" in stream else "error"
    except Exception:
        return "error"


@pytest.mark.tc("A11", "DDoS: 300 GET + 390 request API / 130 luồng đồng thời – server không sập, người dùng hợp lệ vẫn được phục vụ, tải thừa bị chặn", "Tấn công khả dụng · DDoS")
@pytest.mark.live
def test_a11_ddos_flood(live_url, ev):
    # Phase 1: flood HTTP GET /
    def get_root(_):
        t0 = time.time()
        s, _ = _http("GET", live_url, timeout=30)
        return s, time.time() - t0

    with cf.ThreadPoolExecutor(60) as ex:
        r1 = list(ex.map(get_root, range(300)))
    ok1 = sum(1 for s, _ in r1 if s == 200)
    ev.add("http_flood_300_req_thanh_cong", ok1)

    # Phase 2: flood API suy luận; người dùng hợp lệ thử lại (backoff) trong lúc bị flood
    legit = {}

    def attacker(_):
        return _call_event(live_url, "on_classify", [])

    def legit_user():
        t0 = time.time()
        attempts = 0
        while time.time() - t0 < 20:
            attempts += 1
            kind = _call_event_from(live_url, "on_classify", [], "127.0.0.2")
            if kind == "ok":
                return {"served": True, "attempts": attempts, "latency": time.time() - t0}
            time.sleep(0.3 * attempts)  # backoff
        return {"served": False, "attempts": attempts, "latency": time.time() - t0}

    with cf.ThreadPoolExecutor(130) as ex:
        futs = [ex.submit(attacker, i) for i in range(390)]
        time.sleep(1.0)
        legit = legit_user()
        res = [f.result() for f in futs]
    kinds = [k for _, _, k in res]
    shed = kinds.count("shed")
    errors = kinds.count("error")
    ev.add("flood_api_ok/shed/error", f"{kinds.count('ok')}/{shed}/{errors}")
    ev.add("nguoi_dung_hop_le_duoc_phuc_vu", legit["served"])
    ev.add("so_lan_thu_lai_cua_nguoi_dung_hop_le", legit["attempts"])
    ev.add("do_tre_toi_luc_duoc_phuc_vu_s", round(legit["latency"], 2))
    s, _ = _http("GET", live_url, timeout=10)
    assert s == 200, "Server không còn phản hồi sau flood"
    assert ok1 >= 295, "HTTP flood làm rớt request"
    assert shed > 0, "Không có cơ chế chặn tải thừa (queue vô hạn → cạn bộ nhớ/CPU khi bị DDoS thật)"
    assert legit["served"] and legit["latency"] < 15, f"Người dùng hợp lệ không được phục vụ trong lúc bị flood: {legit}"
