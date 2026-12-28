"""Kiểm thử API, mật khẩu và giao diện mobile với cảm biến GIẢ LẬP. Không thay cho thử trên điện thoại thật."""
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest
from conftest import ROOT, free_port, wait_http
from test_03_phone_dsp import handling, times

from phone import dsp

PASSWORD = "mat-khau-test"
UA_HDR = "test-agent"


class Client:
    def __init__(self, base, headers=None):
        self.base, self.headers = base, dict(headers or {})
        self.opener = urllib.request.build_opener(NoRedirect)

    def __call__(self, path, body=None, form=None, **headers):
        data = json.dumps(body).encode() if body is not None else (form.encode() if form is not None else None)
        req = urllib.request.Request(self.base + path, data=data, headers={**self.headers, **headers})
        try:
            r = self.opener.open(req, timeout=30)
        except urllib.error.HTTPError as e:
            r = e
        raw = r.read()
        try:
            return r.status, json.loads(raw), r.headers
        except ValueError:
            return r.status, raw.decode("utf-8", "replace"), r.headers


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def serve(tmp, password):
    port = free_port()
    env = {**os.environ, "PORT": str(port), "PHONEPOSE_DATA_DIR": str(tmp), "GRADIO_ANALYTICS_ENABLED": "False"}
    env.pop("PHONEPOSE_PASSWORD", None)
    if password:
        env["PHONEPOSE_PASSWORD"] = password
    proc = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    if not wait_http(base + ("/phone/login" if password else "/"), timeout=180):
        proc.kill()
        pytest.fail("Server không khởi động được")
    return proc, base


@pytest.fixture(scope="module")
def locked(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rec")
    proc, base = serve(tmp, PASSWORD)
    yield base, tmp
    proc.terminate(); proc.wait(10)


@pytest.fixture(scope="module")
def client(locked):
    base, _ = locked
    c = Client(base)
    status, _, h = c("/phone/login", form=f"password={PASSWORD}&next=/phone")
    assert status == 303
    c.headers["Cookie"] = h["Set-Cookie"].split(";")[0]
    return c


DEVICE = {"model": "Máy thử", "os": "Android 15", "ua": UA_HDR}


def recording(**over):
    t = times()
    rng = np.random.default_rng(5)
    acc = np.tile([dsp.G, -1.6, -0.2], (t.size, 1)) + rng.normal(0, 0.03, (t.size, 3))
    return {"label": "stand", "person": "P01", "device": DEVICE, "t": t.tolist(),
            "acc": acc.tolist(), "rot": rng.normal(0, 0.3, (t.size, 3)).tolist(), **over}


# ------------------------------------------------------------ mật khẩu
def test_everything_needs_password(locked):
    c = Client(locked[0])
    for path in ("/", "/config", "/phone", "/phone/summary", "/phone/qr.svg", "/phone/api/summary", "/gradio_api/info", "/gradio_api/queue/join"):
        assert c(path)[0] == 401, path
    assert c("/phone/api/recordings", {})[0] == 401
    status, _, h = c("/phone", Accept="text/html")
    assert status == 303 and h["Location"].startswith("/phone/login")
    status, _, h = c("/phone/login", form="password=sai")
    assert status == 401 and "Set-Cookie" not in h
    assert c("/", Cookie="phonepose_session=gia")[0] == 401


def test_gradio_api_names_cannot_bypass_password(client, locked):
    """Gradio chọn hàm theo fn_index, không theo tên trong đường dẫn: tên giống startup-events không được mở cửa."""
    rid = client("/phone/api/recordings", recording())[1]["id"]
    c = Client(locked[0])
    for path in ("/gradio_api/run/startup-events", "/gradio_api/api/startup-events", "/run/startup-events", "/gradio_api/call/startup-events"):
        for fn in range(12):
            status, body, _ = c(path, {"data": [rid, []], "fn_index": fn, "session_hash": "x"})
            assert status == 401 and rid not in str(body), (path, fn)
    assert c("/gradio_api/startup-events", {})[0] == 401          # chỉ GET được mở
    assert not (locked[1] / "recordings" / rid / "prediction.json").exists()


def test_login_limits_and_password_whitespace():
    from phone.server import LOGIN_TRIES_PER_MIN, ApiError, Sessions
    s = Sessions(" mat-khau-test ")
    for _ in range(LOGIN_TRIES_PER_MIN):
        assert s.login("sai", "ke-la") is None
    with pytest.raises(ApiError):
        s.login("mat-khau-test", "ke-la")
    assert s.valid(s.login("mat-khau-test", "nguoi-dung"))        # người lạ thử sai không khóa người khác


def test_login_cookie_flags_and_no_open_redirect(locked):
    c = Client(locked[0])
    _, _, h = c("/phone/login", form=f"password={PASSWORD}&next=//evil.com", **{"X-Forwarded-Proto": "https"})
    assert h["Location"] == "/phone"
    cookie = h["Set-Cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=lax" in cookie


def test_gradio_still_works_after_login(client):
    assert client("/")[0] == 200 and client("/config")[0] == 200


def test_without_password_phone_is_local_only(tmp_path):
    proc, base = serve(tmp_path, None)
    try:
        c = Client(base)
        assert c("/")[0] == 200 and c("/phone")[0] == 200
        for h in ({"X-Forwarded-For": "1.2.3.4"}, {"Cf-Connecting-Ip": "1.2.3.4"}):
            assert c("/phone", **h)[0] == 403
            assert c("/phone/api/summary", **h)[0] == 403
    finally:
        proc.terminate(); proc.wait(10)


def test_gradio_uses_public_https_address_behind_tunnel(client):
    """cloudflared chuyển tiếp Host và X-Forwarded-Proto: Gradio phải sinh URL https của đường hầm."""
    _, cfg, _ = client("/config", **{"Host": "abc.trycloudflare.com", "X-Forwarded-Proto": "https", "X-Forwarded-Host": "abc.trycloudflare.com"})
    assert cfg["root"].startswith("https://abc.trycloudflare.com")


def test_cloudflared_url_and_qr(tmp_path, monkeypatch):
    """cloudflared giả: python chạy tệp tên "tunnel", in ra log giống bản thật."""
    from phone import tunnel
    (tmp_path / "tunnel").write_text("import sys,time\nprint('INF Requesting https://api.trycloudflare.com',file=sys.stderr)\n"
                                     "print('INF |  https://ab-cd-ef.trycloudflare.com  |',file=sys.stderr,flush=True)\ntime.sleep(20)")
    monkeypatch.chdir(tmp_path)
    url = tunnel.start_cloudflared(sys.executable, 1)
    assert url == "https://ab-cd-ef.trycloudflare.com"
    assert "<path" in tunnel.qr_svg(url) and len(tunnel.qr_ascii(url)) > 200
    (tmp_path / "tunnel").write_text("raise SystemExit('loi mang')")
    with pytest.raises(RuntimeError, match="loi mang"):
        tunnel.start_cloudflared(sys.executable, 1)
    assert len({tunnel.new_password() for _ in range(50)}) == 50


def test_lan_certificate_and_reachable(tmp_path):
    """HTTPS nội bộ: chứng chỉ khớp IP, dùng lại được, và reachable() phân biệt máy chủ sống với chết."""
    pytest.importorskip("cryptography")
    import http.server
    import ssl
    import threading

    from phone import tunnel
    crt, key, fp = tunnel.self_signed_cert("127.0.0.1", tmp_path)
    assert tunnel.self_signed_cert("127.0.0.1", tmp_path)[2] == fp and len(fp) == 95

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"PhonePose")

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(crt, key)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"https://127.0.0.1:{srv.server_port}"
    assert tunnel.reachable(base, crt, timeout=10)
    assert not tunnel.reachable(base, None, timeout=2)            # không tin chứng chỉ lạ
    srv.shutdown(); srv.server_close()
    assert not tunnel.reachable(base, crt, timeout=2)


# ------------------------------------------------------------ API
def test_record_classify_summary(client, locked):
    before = client("/phone/api/summary")[1]["positions"]["hip"]["n"]
    status, d, _ = client("/phone/api/recordings", recording())
    assert status == 200, d
    assert d["n_windows"] == 8 and d["wear"]["ok"] and 59 < d["stats"]["rate_hz"] < 61
    assert "pred" not in d                                       # không lộ kết quả trước khi bấm Phân loại
    status, p, _ = client(f"/phone/api/recordings/{d['id']}/classify", {})
    assert status == 200 and len(p["windows"]) == 8 and sum(p["probs"]) == pytest.approx(1, abs=1e-3)
    assert np.allclose(np.mean([w["probs"] for w in p["windows"]], 0), p["probs"], atol=1e-4)
    assert client(f"/phone/api/recordings/{d['id']}/classify", {})[1] == p
    assert client(f"/phone/api/recordings/{d['id']}/discard", {})[0] == 422
    assert client("/phone/api/summary")[1]["positions"]["hip"]["n"] == before + 1
    folder = locked[1] / "recordings" / d["id"]
    assert {f.name for f in folder.iterdir()} == {"raw.csv", "processed.csv", "meta.json", "prediction.json"}
    status, text, h = client(f"/phone/api/recordings/{d['id']}/processed.csv")
    assert status == 200 and text.splitlines()[0].startswith("body_acc_x,") and "attachment" in h["Content-Disposition"]


def test_axis_mismatch_is_reported_not_hidden(client):
    part = lambda **k: dict(zip(("t", "acc", "rot"), (v.tolist() for v in handling(**k))))  # noqa: E731
    assert client("/phone/api/recordings", recording(motion=part()))[1]["axes"] == "match"
    assert client("/phone/api/recordings", recording(motion=part(order=(1, 2, 0))))[1]["axes"] == "mismatch"
    # iPhone ngược dấu: cùng tư thế đứng, sau chuẩn hóa vẫn +1 g
    r = recording(device={**DEVICE, "os": "iOS 18.2"})
    r["acc"] = [[-v for v in a] for a in r["acc"]]
    assert client("/phone/api/recordings", r)[1]["wear"]["total_acc_mean_g"][0] == pytest.approx(1, abs=0.02)


def test_exported_csv_loads_in_existing_upload(client, app_module, locked):
    _, d, _ = client("/phone/api/recordings", recording())
    x, n, _ = app_module.parse_signal_file(str(locked[1] / "recordings" / d["id"] / "processed.csv"))
    assert x.shape == (9, 128) and n == d["stats"]["n_processed"]


@pytest.mark.parametrize("over,status", [
    ({"label": "bay"}, 422), ({"person": "../x"}, 422), ({"person": ""}, 422), ({"t": []}, 422), ({"t": None}, 422),
    ({"position": "vai"}, 422), ({"position": "pocket"}, 422),
    ({"device": {"model": "", "ua": "x"}}, 422), ({"motion": {"t": 1}}, 422)])
def test_bad_recordings_rejected(client, locked, over, status):
    n = len(list((locked[1] / "recordings").glob("*")))
    assert client("/phone/api/recordings", recording(**over))[0] == status
    assert len(list((locked[1] / "recordings").glob("*"))) == n


def test_bad_paths_and_sizes(client):
    assert client("/phone/api/recordings/..%2f..%2fapp/raw.csv")[0] in (400, 404)
    assert client("/phone/api/recordings/khong-co/meta.csv")[0] == 404
    assert client("/phone/login", form="password=" + "x" * 5000)[0] == 413
    assert client("/phone/api/recordings", form="{" * 10)[0] == 400
    assert client("/phone/api/recordings", form="x" * (3 * 1024 * 1024 + 10))[0] == 413


# ------------------------------------------------------------ giao diện, cảm biến giả lập
FAKE = """
(() => {
  // Kiểu iPhone: gia tốc ngược dấu, alpha beta gamma = x y z
  class DME extends Event {}
  DME.requestPermission = () => { window.__asked = navigator.userActivation.isActive; return Promise.resolve(window.__deny ? 'denied' : 'granted'); };
  window.DeviceMotionEvent = DME;
  const S = window.__s = { mute: false };
  const noise = () => (Math.random() - .5) * .004;
  setInterval(() => {
    if (S.mute) return;
    let u = S.pose || [1, -.16, -.02], w = [0, 0, 0];         // mặc định: đeo ở hông, đứng yên
    const e = new DME('devicemotion'), a = u.map(q => -9.80665 * (q + noise())), d = w.map(q => q * 57.29578 + noise());
    Object.defineProperty(e, 'accelerationIncludingGravity', { value: { x: a[0], y: a[1], z: a[2] } });
    Object.defineProperty(e, 'rotationRate', { value: { alpha: d[0], beta: d[1], gamma: d[2] } });
    dispatchEvent(e);
  }, 10);
})();
"""


IPHONE = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
          "Version/18.2 Mobile/15E148 Safari/604.1")


@pytest.fixture(scope="module")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch()
        yield b
        b.close()


def open_phone(browser, base, width=390, script=""):
    ctx = browser.new_context(viewport={"width": width, "height": 800}, has_touch=True, is_mobile=True, device_scale_factor=2, user_agent=IPHONE)
    page = ctx.new_page()
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.add_init_script(FAKE + script)
    page.goto(base + "/phone")
    page.fill("#pw", PASSWORD)
    page.click("button")
    page.wait_for_selector("#start")
    return page


def shot(page, name):
    out = os.environ.get("PHONE_SHOTS")
    if out:
        page.screenshot(path=os.path.join(out, name + ".png"), full_page=name[0] != "k")


def fill(page, label="Đứng", pos="hip"):
    page.locator(".act", has_text=label).locator("input").check()   # nút này do script vẽ, nên chờ nó trước
    page.locator(f"[name=pos][value={pos}]").check(force=True)
    page.fill("#person", "P01")
    page.fill("#model", "Máy giả lập")


@pytest.mark.live
def test_ui_full_flow(browser, locked):
    page = open_phone(browser, locked[0])
    page.click("#start")
    assert "chọn hoạt động" in page.inner_text("#cancelled")
    fill(page)
    shot(page, "1_chuan_bi")
    page.click("#start")
    assert page.evaluate("window.__asked") is True                # quyền được xin ngay trong thao tác bấm
    page.wait_for_selector("#lock:not([hidden])")
    page.wait_for_timeout(600)
    shot(page, "k3_dem_nguoc")
    page.wait_for_selector("#lock.rec", timeout=8000)
    page.wait_for_timeout(1500)
    shot(page, "k4_dang_ghi")
    assert page.evaluate("document.querySelector('main').inert") is True
    page.touchscreen.tap(195, 300)                                # chạm nhầm không có tác dụng
    page.wait_for_selector("#r-body:not([hidden])", timeout=20000)
    assert page.locator(".plot polyline").count() == 9
    shot(page, "5_ket_qua")
    page.click("#classify")
    page.wait_for_selector("#r-pred .pred", timeout=15000)
    assert page.locator(".wins li").count() == 8
    shot(page, "6_phan_loai")
    page.goto(locked[0] + "/phone/summary")
    page.wait_for_selector("#cm td")
    shot(page, "7_tong_hop")
    assert not page.errors


@pytest.mark.live
def test_ui_record_in_pocket_from_main_page(browser, client, locked):
    """Trang chính → Ghi trực tiếp → túi quần, đầu máy chúc xuống → Dùng bản ghi này → Phân loại tư thế."""
    page = open_phone(browser, locked[0])
    page.goto(locked[0] + "/")
    page.get_by_role("button", name="Ghi trực tiếp").click(timeout=30000)
    page.wait_for_selector("#pp-recorder")
    frame = page.frame(url="**/phone")
    frame.wait_for_selector("#start")
    fill(frame, "Ngồi", "pocket")
    assert "đoán thành Nằm" in frame.inner_text("#pos-warn")
    shot(page, "k8_ghi_truc_tiep")
    fill(frame, "Đứng", "pocket")
    assert not frame.is_visible("#pos-warn")
    frame.evaluate("__s.pose = [.05, -.97, .22]")
    frame.click("#start")
    frame.wait_for_selector("#lk-title:has-text('Bỏ máy vào túi trước')", timeout=8000)
    shot(page, "k9_bo_tui")
    frame.wait_for_selector("#lk-title:has-text('Đứng yên')", timeout=15000)
    frame.wait_for_selector("#lock.rec", timeout=20000)
    frame.wait_for_selector("#use:visible", timeout=30000)
    assert not frame.is_visible("#classify") and not frame.is_visible("#r-wear")
    shot(page, "k10_dung_ban_ghi")
    frame.click("#use")
    page.wait_for_selector("#pp-recorder", state="detached")
    page.wait_for_selector(".pp-file-sub:has-text('túi quần')", timeout=15000)
    assert "603" in page.inner_text(".pp-metrics") or "60" in page.inner_text(".pp-metrics")
    page.get_by_role("button", name="Phân loại tư thế").click()
    page.wait_for_selector(".pp-wins li", timeout=20000)
    assert page.locator(".pp-wins li").count() == 8 and "hoạt động bạn đã chọn" in page.inner_text(".pp-truth")
    shot(page, "11_trang_chinh")
    out = client("/phone/api/summary")[1]
    assert out["positions"]["pocket"]["n"] == 1
    rid = next(r["id"] for r in out["recordings"] if r["position"] == "pocket")
    assert (locked[1] / "recordings" / rid / "still.csv").is_file()
    assert not page.errors


@pytest.mark.live
def test_ui_pocket_must_stand_still(browser, client, locked):
    page = open_phone(browser, locked[0])
    fill(page, "Đứng", "pocket")
    page.evaluate("setInterval(() => { const a = Math.sin(performance.now() / 150) * .4; __s.pose = [a, Math.cos(a), .1]; }, 10)")
    page.click("#start")
    page.wait_for_selector("#cancelled:not([hidden])", timeout=25000)
    assert "chưa đứng yên" in page.inner_text("#cancelled")


def test_main_page_hides_recordings_without_password(app_module):
    class Req:
        def __init__(self, host, headers=()):
            self.client, self.headers = type("C", (), {"host": host}), dict(headers)
    assert not app_module.PHONE.sessions.password
    assert app_module.PHONE.may_use(Req("127.0.0.1"))
    assert not app_module.PHONE.may_use(Req("192.168.1.9"))
    assert not app_module.PHONE.may_use(Req("127.0.0.1", {"x-forwarded-for": "1.2.3.4"}))
    assert not app_module.PHONE.may_use(None)


@pytest.mark.live
@pytest.mark.parametrize("how,reason", [
    ("hide", "Trang bị ẩn"), ("mute", "Mất tín hiệu"), ("gap", "Mất mẫu"), ("hold", "Bạn đã hủy")])
def test_ui_cancels_with_reason(browser, client, locked, how, reason):
    page = open_phone(browser, locked[0])
    fill(page)
    n = len(list((locked[1] / "recordings").glob("*")))
    page.click("#start")
    page.wait_for_selector("#lock.rec", timeout=10000)
    page.wait_for_timeout(500)
    if how == "hide":
        page.evaluate("Object.defineProperty(document, 'hidden', { value: true, configurable: true }); document.dispatchEvent(new Event('visibilitychange'))")
    elif how == "mute":
        page.evaluate("__s.mute = true")
    elif how == "gap":
        page.evaluate("__s.mute = true; setTimeout(() => { __s.mute = false }, 450)")
    else:
        box = page.locator("#hold").bounding_box()
        page.mouse.move(box["x"] + 40, box["y"] + 20)
        page.mouse.down(); page.wait_for_timeout(600); page.mouse.up()
        assert page.is_visible("#lock")                           # chạm ngắn không hủy
        page.mouse.down(); page.wait_for_timeout(2300); page.mouse.up()
    page.wait_for_selector("#cancelled:not([hidden])", timeout=20000)
    assert reason in page.inner_text("#cancelled")
    assert not page.is_visible("#lock")
    assert len(list((locked[1] / "recordings").glob("*"))) == n


@pytest.mark.live
def test_ui_permission_denied(browser, client, locked):
    page = open_phone(browser, locked[0], script="window.__deny = true;")
    fill(page)
    page.click("#start")
    page.wait_for_selector("#cancelled:not([hidden])")
    assert "chưa cho phép" in page.inner_text("#cancelled")


@pytest.mark.live
@pytest.mark.parametrize("width", [360, 390, 430])
def test_ui_no_horizontal_overflow(browser, locked, width):
    page = open_phone(browser, locked[0], width)
    for go in (None, "/phone/summary", "/"):
        if go:
            page.goto(locked[0] + go)
            page.wait_for_timeout(1500)
        assert page.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0, go
        small = page.evaluate("[...document.querySelectorAll('main button, main .btn, header a.link')].filter(b => b.offsetParent && b.getBoundingClientRect().height < 40).length") if go != "/" else 0
        assert small == 0
