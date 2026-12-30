"""10 test case kiểm thử chức năng: Automation (F01-F04), AI (F05-F07), Mock (F08-F10).

Mỗi test gắn @pytest.mark.tc(id, tiêu đề, loại) để sinh bảng báo cáo.
"""
import json
import os
import time
import urllib.request

import numpy as np
import pytest
import torch

pytestmark = []


# ------------------------------------------------------------------ AUTOMATION
@pytest.mark.tc("F01", "Parse đúng 5 định dạng tệp (csv/txt/json dict/json mảng/npy)", "Automation · API")
def test_f01_parse_all_formats(tmp_path, app_module, samples):
    x = samples["x"][0]
    p_csv = tmp_path / "a.csv"
    app_module.write_signal_csv(x, str(p_csv))
    p_txt = tmp_path / "a.txt"
    p_txt.write_text("\n".join("\t".join(f"{v:.6f}" for v in x[:, t]) for t in range(128)), encoding="utf-8")
    p_jd = tmp_path / "d.json"
    p_jd.write_text(json.dumps({k: x[i].tolist() for i, k in enumerate(app_module.CHANNEL_KEYS)}))
    p_ja = tmp_path / "l.json"
    p_ja.write_text(json.dumps(x.T.tolist()))
    p_npy = tmp_path / "a.npy"
    np.save(p_npy, x)
    for p in (p_csv, p_txt, p_jd, p_ja, p_npy):
        arr, n, _ = app_module.parse_signal_file(str(p))
        assert arr.shape == (9, 128), p.name
        assert np.allclose(arr, x, atol=1e-4), p.name


@pytest.mark.tc("F02", "Tệp sai: rỗng / thiếu kênh / chữ / NaN / quá ít giá trị → ValueError", "Automation · API")
def test_f02_invalid_files(tmp_path, app_module, samples, ev):
    x = samples["x"][0]
    cases = {}
    cases["empty.csv"] = ""
    cases["text.csv"] = "a,b,c\nx,y,z\n1,2,abc\n"
    cases["short.csv"] = "\n".join(",".join(["0.1"] * 9) for _ in range(50))
    nan = x.copy()
    nan[0, 5] = np.nan
    p_nan = tmp_path / "nan.csv"
    app_module.write_signal_csv(nan, str(p_nan))
    header = ",".join(app_module.CHANNEL_KEYS[:5])
    cases["missing_col.csv"] = header + "\n" + "\n".join(",".join(["0.1"] * 5) for _ in range(128))
    rejected = 0
    for name, content in cases.items():
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            app_module.parse_signal_file(str(p))
        rejected += 1
    with pytest.raises(ValueError):
        app_module.parse_signal_file(str(p_nan))
    ev.add("so_tep_sai_bi_tu_choi", rejected + 1)


@pytest.mark.tc("F03", "Luồng UI end-to-end (Playwright): chọn mẫu → phân loại → đọc kết quả → tab Lịch sử", "Automation · System")
@pytest.mark.live
def test_f03_ui_flow(live_url):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(live_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="Dùng dữ liệu mẫu").first.wait_for(timeout=30000)
        page.get_by_role("button", name="Dùng dữ liệu mẫu").first.click()
        page.wait_for_selector("text=Đã nạp mẫu UCI-HAR", timeout=15000)
        wave, wait = page.locator("#pp-wave-view .pp-wave"), page.locator("#pp-wave-wait")
        assert wait.is_visible() and not wave.is_visible()            # nạp xong chưa hiện sóng
        page.get_by_role("button", name="Phân loại tư thế").first.click()
        page.wait_for_selector(".pp-result-name", timeout=20000)
        name = page.locator(".pp-result-name").first.inner_text()
        assert name in {"Đi bộ", "Đi lên cầu thang", "Đi xuống cầu thang", "Ngồi", "Đứng", "Nằm"}
        conf = page.locator(".pp-result-conf b").first.inner_text()
        assert conf.endswith("%")
        assert wave.is_visible() and not wait.is_visible()            # phân loại xong mới hiện
        page.get_by_role("button", name="Dùng dữ liệu mẫu").first.click()
        page.wait_for_selector(".pp-result.empty", timeout=15000)
        assert wait.is_visible() and not wave.is_visible()            # nạp mẫu khác thì ẩn lại
        page.get_by_role("button", name="Lịch sử").first.click()
        page.wait_for_selector("text=Tổng lượt phân loại", timeout=10000)
        assert page.locator("table.pp-table tbody tr").count() == 1
        b.close()


@pytest.mark.tc("F04", "Giới hạn upload: >10 MB bị từ chối; parse quá hạn báo timeout", "Automation · System")
def test_f04_upload_limits(tmp_path, app_module, monkeypatch):
    big = tmp_path / "big.csv"
    with open(big, "wb") as f:
        f.truncate(11 * 1024 * 1024)
    out = app_module.on_upload(str(big), app_module.DEFAULT_CHANNELS)
    assert "pp-file error" in out[2] and "vượt giới hạn" in out[2]
    assert out[0] is None  # dữ liệu cũ bị xóa

    monkeypatch.setattr(app_module, "PARSE_TIMEOUT_S", 0.3)
    monkeypatch.setattr(app_module, "parse_signal_file", lambda p: time.sleep(1.5))
    ok = tmp_path / "ok.csv"
    ok.write_text("1,2,3")
    out = app_module.on_upload(str(ok), app_module.DEFAULT_CHANNELS)
    assert "pp-file error" in out[2] and "Quá" in out[2]


# ------------------------------------------------------------------ AI TEST
@pytest.mark.tc("F05", "Độ chính xác ≥70% trên 24 mẫu + recall từng nhóm > 0", "AI · API")
def test_f05_accuracy_and_recall(app_module, samples, ev):
    x = torch.from_numpy(samples["x"])
    with torch.no_grad():
        pred = app_module.model(x).argmax(1).numpy()
    y = samples["y"]
    acc = float((pred == y).mean())
    recalls = {app_module.CLASSES[c]["key"]: float((pred[y == c] == c).mean()) for c in range(6)}
    ev.add("accuracy", round(acc, 4))
    ev.add("recall_theo_lop", {k: round(v, 2) for k, v in recalls.items()})
    assert acc >= 0.70
    assert min(recalls.values()) > 0, recalls


@pytest.mark.tc("F06", "Tính ổn định: nhiễu Gaussian σ=0.01 và đổi tỉ lệ ±5% giữ nhãn ≥90%", "AI · API")
def test_f06_invariance(app_module, samples, ev):
    x = torch.from_numpy(samples["x"])
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        base = app_module.model(x).argmax(1)
        noisy = app_module.model(x + 0.01 * torch.randn(x.shape, generator=g)).argmax(1)
        scaled = app_module.model(x * 1.05).argmax(1)
    keep_noise = float((noisy == base).float().mean())
    keep_scale = float((scaled == base).float().mean())
    ev.add("giu_nhan_khi_nhieu", round(keep_noise, 3))
    ev.add("giu_nhan_khi_scale_5pct", round(keep_scale, 3))
    assert keep_noise >= 0.9 and keep_scale >= 0.9


@pytest.mark.tc("F07", "Tín hiệu vô nghĩa (toàn 0, nhiễu trắng, hoán đổi kênh) phải bị từ chối hoặc độ tin cậy <50%", "AI · System")
def test_f07_nonsense_inputs(app_module, samples, ev):
    rng = np.random.default_rng(1)
    swapped = samples["x"][16].copy()[::-1]  # đảo thứ tự kênh
    cases = {"zeros": np.zeros((9, 128), np.float32),
             "white_noise": rng.standard_normal((9, 128)).astype(np.float32),
             "channels_swapped": swapped.copy()}
    bad = []
    for name, x in cases.items():
        try:
            probs, _ = app_module.predict_probs(x)
        except ValueError:
            continue  # bị từ chối = tốt
        conf = float(probs.max())
        ev.add(f"conf_{name}", round(conf, 3))
        if conf >= 0.5:
            bad.append((name, round(conf, 3)))
    assert not bad, f"Model tự tin sai trên tín hiệu vô nghĩa: {bad}"


# ------------------------------------------------------------------ MOCK TEST
@pytest.mark.tc("F08", "Mock model=None: on_classify báo lỗi rõ, pill trạng thái đỏ", "Mock · API")
def test_f08_mock_model_none(app_module, samples, monkeypatch):
    import gradio as gr
    monkeypatch.setattr(app_module, "model", None)
    monkeypatch.setattr(app_module, "model_error", "mock: file không tồn tại")
    cur = app_module.sample_record(0)
    with pytest.raises(gr.Error) as e:
        app_module.on_classify(cur, [])
    assert "mock: file không tồn tại" in str(e.value)
    assert "err" in app_module.status_pill_html()


@pytest.mark.tc("F09", "Mock model trả logits cố định → UI hiển thị đúng nhãn/xác suất; Mock SAMPLES=None → lỗi rõ", "Mock · API")
def test_f09_mock_fixed_logits(app_module, monkeypatch):
    import gradio as gr

    class Fixed:
        def __call__(self, t):
            return torch.tensor([[10.0, 0, 0, 0, 0, 0]]).repeat(t.shape[0], 1)

    monkeypatch.setattr(app_module, "model", Fixed())
    cur = app_module.sample_record(0)
    out = app_module.on_classify(cur, [])
    result_html = out[2]
    assert "Đi bộ" in result_html and "100.0%" in result_html
    history = out[6]
    assert history[-1]["pred"] == 0
    monkeypatch.setattr(app_module, "SAMPLES", None)
    with pytest.raises(gr.Error):
        app_module.on_use_sample("Ngẫu nhiên", None, app_module.DEFAULT_CHANNELS)


@pytest.mark.tc("F10", "Container Docker: build image, khởi động, HTTP 200, API /on_use_sample + /on_classify trả kết quả", "Mock · System (Docker)")
@pytest.mark.docker
def test_f10_container_end_to_end(container_url, ev):
    gradio_client = pytest.importorskip("gradio_client")
    url, name = container_url
    with urllib.request.urlopen(url, timeout=10) as r:
        assert r.status == 200
    c = gradio_client.Client(url, verbose=False)
    c.predict("Đứng", ["body_acc_x"], api_name="/on_use_sample")
    out = c.predict(api_name="/on_classify")
    assert "pp-result" in out[1]
    ev.add("container", name)
