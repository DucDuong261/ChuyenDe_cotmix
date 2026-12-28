"""Trang /phone và API ghi cảm biến, gắn vào cùng máy chủ Gradio qua app_kwargs.

Mật khẩu: khi đặt, MỌI đường dẫn (kể cả giao diện Gradio) đều cần đăng nhập.
Khi không đặt, /phone chỉ mở cho chính máy tính này, không mở cho mạng LAN hay đường hầm.
"""
import hmac
import html
import json
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import parse_qs, quote

import numpy as np
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import HTTPConnection, Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from . import dsp
from .store import PERSON_RE, POSITIONS, Store
from .tunnel import qr_svg

WEB = Path(__file__).resolve().parent.parent / "web"
COOKIE = "phonepose_session"
SESSION_S = 12 * 3600
MAX_BODY = 3 * 1024 * 1024
MAX_SAMPLES = 20000
LOGIN_TRIES_PER_MIN = 20
MIN_PASSWORD = 8
FORWARD_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "cf-connecting-ip", "cf-ray", "forwarded", "x-real-ip")
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


class ApiError(Exception):
    def __init__(self, status, message, **extra):
        super().__init__(message)
        self.status, self.extra = status, extra


# ---------------------------------------------------------------- mật khẩu
class Sessions:
    def __init__(self, password):
        password = (password or "").strip()          # người dùng gõ cũng được bỏ khoảng trắng hai đầu
        if password and len(password) < MIN_PASSWORD:
            raise ValueError(f"Mật khẩu cần ít nhất {MIN_PASSWORD} ký tự.")
        self.password = password or None
        self._live, self._tries, self._lock = {}, defaultdict(deque), threading.Lock()

    def login(self, given, client=""):
        t = time.time()
        with self._lock:
            tries = self._tries[client]              # đếm riêng từng máy để người lạ không khóa được người dùng thật
            while tries and t - tries[0] > 60:
                tries.popleft()
            if len(tries) >= LOGIN_TRIES_PER_MIN:
                raise ApiError(429, "Thử quá nhiều lần. Chờ một phút rồi nhập lại.")
            if not hmac.compare_digest(given.encode(), self.password.encode()):
                tries.append(t)
                return None
            token = secrets.token_urlsafe(32)
            self._live = {k: v for k, v in self._live.items() if v > t}
            self._live[token] = t + SESSION_S
            return token

    def valid(self, token):
        return self._live.get(token or "", 0) > time.time()


class Guard:
    """ASGI middleware bảo vệ toàn bộ máy chủ."""

    def __init__(self, app, sessions):
        self.app, self.sessions = app, sessions

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        conn = HTTPConnection(scope)
        path = scope["path"]
        if self.sessions.password:
            # Gradio tự gọi GET startup-events khi khởi động, không trả dữ liệu. Phải so đúng cả phương thức lẫn đường dẫn:
            # /gradio_api/run/<tên bất kỳ> chạy được mọi hàm, nên so phần đuôi sẽ thành lối vào không cần mật khẩu.
            startup = scope["type"] == "http" and scope["method"] == "GET" and path == "/gradio_api/startup-events"
            open_path = path == "/phone/login" or startup
            if open_path or self.sessions.valid(conn.cookies.get(COOKIE)):
                return await self.app(scope, receive, send)
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            if scope["method"] == "GET" and "text/html" in conn.headers.get("accept", ""):
                resp = RedirectResponse("/phone/login?next=" + quote(path), status_code=303)
            else:
                resp = JSONResponse({"error": "Cần đăng nhập lại."}, status_code=401)
            return await resp(scope, receive, send)
        if path == "/phone" or path.startswith("/phone/"):
            if not is_local(conn):
                resp = HTMLResponse(message_page(
                    "Chưa bật ghi bằng điện thoại",
                    "Trên máy tính, chạy <code>python app.py --phone</code> rồi quét mã QR được in ra. "
                    "Chế độ đó mở địa chỉ HTTPS và có mật khẩu."), status_code=403)
                return await resp(scope, receive, send)
        await self.app(scope, receive, send)


def is_local(conn):
    """Yêu cầu đến thẳng từ chính máy tính này, không qua đường hầm."""
    host = conn.client.host if conn.client else ""
    return host in LOOPBACK and not any(h in conn.headers for h in FORWARD_HEADERS)


def safe_next(value):
    ok = value.startswith("/") and not value.startswith(("//", "/\\")) and "\n" not in value and "\r" not in value
    return value if ok else "/phone"


PAGE_CSS = """<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;padding:20px;background:#F4F7FC;color:#0F2747;
font:400 16px/1.6 "Be Vietnam Pro",system-ui,-apple-system,"Segoe UI",sans-serif}
main{width:min(400px,100%);padding:24px;background:#fff;border:1px solid #E3EAF5;border-radius:16px;box-shadow:0 4px 16px rgba(15,39,71,.05)}
h1{margin:0 0 8px;font-size:22px;line-height:1.35}p{margin:0 0 16px;color:#4A5F7E}label{display:block;font-weight:600;margin-bottom:6px}
input{width:100%;height:50px;padding:0 14px;font:inherit;border:1px solid #C9D7EC;border-radius:10px;color:inherit}
button{width:100%;height:52px;margin-top:14px;border:0;border-radius:10px;background:#1D6FE8;color:#fff;font:inherit;font-weight:600}
.err{padding:10px 14px;border-radius:10px;background:#FDECEC;color:#0F2747}:focus-visible{outline:3px solid #1D6FE8;outline-offset:2px}
code{font-size:.92em;background:#F6F9FE;padding:2px 6px;border-radius:6px}</style>"""


def message_page(title, body):
    return (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{title} · PhonePose</title>{PAGE_CSS}</head><body><main><h1>{title}</h1>{body}</main></body></html>")


def login_page(next_path, error=""):
    err = f'<p class="err" role="alert">{html.escape(error)}</p>' if error else ""
    return message_page("Đăng nhập PhonePose", f"""
      <p>Mật khẩu hiện trong cửa sổ dòng lệnh trên máy tính đang chạy PhonePose.</p>{err}
      <form method="post" action="/phone/login"><input type="hidden" name="next" value="{html.escape(next_path, quote=True)}">
      <label for="pw">Mật khẩu</label>
      <input id="pw" name="password" type="password" autocomplete="current-password" autocapitalize="off" autocorrect="off" required autofocus>
      <button>Đăng nhập</button></form>""")


# ---------------------------------------------------------------- route
def text(value, limit):
    return " ".join(str(value or "").split())[:limit]


class PhoneApp:
    """classes, channels: CLASSES, CHANNELS của app.py; classify(x 9x128) → (probs, đáng ngờ); rate_limit(client) ném lỗi khi quá ngưỡng."""

    def __init__(self, classes, channels, icons, classify, rate_limit, data_dir, password=None):
        self.classes = classes
        self.icons = icons
        self.classify_window, self.rate_limit = classify, rate_limit
        self.keys = [c["key"] for c in classes]
        self.colors = [c["color"] for c in channels]
        self.store = Store(data_dir, self.keys, [c["key"] for c in channels])
        self.sessions = Sessions(password)
        self.public_url = None

    def app_kwargs(self):
        r = lambda path, fn, *m: Route(path, fn, methods=list(m) or ["GET"])  # noqa: E731
        return {
            "routes": [
                r("/phone", self.page("phone.html")),
                r("/phone/summary", self.page("phone_summary.html")),
                r("/phone/login", self.login, "GET", "POST"),
                r("/phone/qr.svg", self.qr),
                r("/phone/api/summary", self.api(self.get_summary)),
                r("/phone/api/recordings", self.api(self.post_recording), "POST"),
                r("/phone/api/recordings/{rid}/classify", self.api(self.post_classify), "POST"),
                r("/phone/api/recordings/{rid}/discard", self.api(self.post_discard), "POST"),
                r("/phone/api/recordings/{rid}/{kind}.csv", self.get_csv),
            ],
            "middleware": [Middleware(Guard, sessions=self.sessions)],
        }

    # ------------------------------------------------ trang
    def page(self, name):
        async def handler(request):
            config = json.dumps({
                "classes": [{**c, "icon": self.icons[c["key"]]} for c in self.classes],
                "colors": self.colors, "recordS": dsp.RECORD_S, "stillS": dsp.STILL_S, "stillStd": dsp.STILL_MAX_STD_G * dsp.G, "maxGapMs": dsp.MAX_GAP_MS, "minHz": dsp.MIN_RATE_HZ, "fs": dsp.FS,
            }, ensure_ascii=False).replace("</", "<\\/")
            body = (WEB / name).read_text(encoding="utf-8").replace("/*CONFIG*/null", config)
            return HTMLResponse(body, headers={"Cache-Control": "no-store"})
        return handler

    async def login(self, request: Request):
        if not self.sessions.password:
            return RedirectResponse("/phone", status_code=303)
        if request.method == "GET":
            return HTMLResponse(login_page(safe_next(request.query_params.get("next", "/phone"))))
        try:
            form = parse_qs((await read_body(request, 4096)).decode("utf-8", "replace"))
        except ApiError as exc:
            return HTMLResponse(login_page("/phone", str(exc)), status_code=exc.status)
        next_path = safe_next(form.get("next", ["/phone"])[0])
        try:
            token = self.sessions.login(form.get("password", [""])[0].strip(), request.client.host if request.client else "")
        except ApiError as exc:
            return HTMLResponse(login_page(next_path, str(exc)), status_code=exc.status)
        if not token:
            return HTMLResponse(login_page(next_path, "Mật khẩu không đúng."), status_code=401)
        resp = RedirectResponse(next_path, status_code=303)
        https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        resp.set_cookie(COOKIE, token, max_age=SESSION_S, httponly=True, samesite="lax", secure=https)
        return resp

    async def qr(self, request):
        return Response(qr_svg(self.public_url), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------ API
    def api(self, fn):
        async def handler(request: Request):
            try:
                body = {}
                if request.method == "POST":
                    try:
                        body = json.loads(await read_body(request, MAX_BODY) or b"{}")
                    except ValueError:
                        raise ApiError(400, "Dữ liệu gửi lên không đọc được.")
                    if not isinstance(body, dict):
                        raise ApiError(400, "Dữ liệu gửi lên sai cấu trúc.")
                return JSONResponse(await run_in_threadpool(fn, body, **request.path_params))
            except ApiError as exc:
                return JSONResponse({"error": str(exc), **exc.extra}, status_code=exc.status)
            except KeyError as exc:
                return JSONResponse({"error": str(exc.args[0]) if exc.args else "Không tìm thấy."}, status_code=404)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=422)
        return handler

    def get_summary(self, body):
        return self.store.summary()

    @staticmethod
    def _device(body):
        d = body.get("device") if isinstance(body.get("device"), dict) else {}
        out = {"model": text(d.get("model"), 60), "os": text(d.get("os"), 60), "ua": text(d.get("ua"), 400)}
        if not out["model"] or not out["ua"]:
            raise ApiError(422, "Thiếu tên máy.")
        return out

    def post_recording(self, body):
        label, person = body.get("label"), str(body.get("person") or "")
        if label not in self.keys:
            raise ApiError(422, "Chưa chọn hoạt động thật.")
        if not PERSON_RE.match(person):
            raise ApiError(422, "Mã người ghi chỉ gồm chữ không dấu, số, gạch nối, tối đa 16 ký tự.")
        position = body.get("position", "hip")
        if position not in POSITIONS:
            raise ApiError(422, "Chưa chọn chỗ để máy.")
        device = self._device(body)
        calib = dsp.convention(device["os"])
        raw = {k: body.get(k) for k in ("t", "acc", "rot")}
        still, rotation = None, None
        limit_samples(raw)
        if position == "pocket":
            still = body.get("still") if isinstance(body.get("still"), dict) else {}
            still = {k: still.get(k) for k in ("t", "acc", "rot")}
            limit_samples(still)
            rotation = dsp.pocket_rotation(still["t"], still["acc"], still["rot"], calib)
        out = dsp.process(raw["t"], raw["acc"], raw["rot"], calib, rotation)
        motion = body.get("motion") if isinstance(body.get("motion"), dict) else None
        axes = "unknown"
        if motion:
            limit_samples(motion)
            axes = dsp.axis_agreement(motion["t"], motion["acc"], motion["rot"], calib)
        wear = dsp.wear_check(out["x9"], label, position)
        rid = self.store.save_recording(raw, out["x9"], {
            "label": label, "person": person, "position": position, "device": device,
            "rotation": None if rotation is None else np.round(rotation, 6).tolist(), "stats": out["stats"], "wear": wear,
            "started_at": text(body.get("started_at"), 40), "calib": calib, "axis_agreement": axes,
            "processing": {"fs": dsp.FS, "median": dsp.MEDIAN_K, "noise": "butter3 20 Hz", "gravity": "butter3 0.3 Hz một chiều",
                           "trim_s": dsp.TRIM_S, "window": dsp.WIN, "step": dsp.STEP},
        }, still)
        return {"id": rid, "stats": out["stats"], "wear": wear, "axes": axes, "n_windows": len(out["windows"]),
                "x9": np.round(out["x9"], 3).tolist()}

    def may_use(self, request):
        """Cho giao diện Gradio: chỉ đọc bản ghi khi máy chủ có mật khẩu hoặc người dùng ở chính máy này."""
        return bool(self.sessions.password) or (request is not None and is_local(request))

    def load(self, rid):
        d = self.store.dir_of(str(rid or "-"))
        return json.loads((d / "meta.json").read_text(encoding="utf-8")), self.store.windows_source(rid)

    def post_classify(self, body, rid):
        done = self.store.prediction(rid)
        if done:
            return done
        try:
            self.rate_limit("phone")
        except Exception as exc:
            raise ApiError(429, str(exc))
        windows = dsp.make_windows(self.store.windows_source(rid))
        rows, start = [], time.perf_counter()
        for w in windows:
            try:
                probs, suspicious = self.classify_window(w)
            except ValueError as exc:
                raise ApiError(422, f"Kiểm tra an toàn từ chối tín hiệu: {exc}")
            rows.append({"probs": [round(float(v), 5) for v in probs], "pred": int(np.argmax(probs)), "suspicious": bool(suspicious)})
        mean = np.mean([r["probs"] for r in rows], axis=0)
        return self.store.save_prediction(rid, {
            "pred": int(np.argmax(mean)), "probs": [round(float(v), 5) for v in mean], "windows": rows,
            "ms": round((time.perf_counter() - start) * 1000, 1)})

    def post_discard(self, body, rid):
        self.store.discard(rid, text(body.get("reason"), 200) or "Ghi lại trước khi xem kết quả")
        return {"ok": True}

    async def get_csv(self, request):
        rid, kind = request.path_params["rid"], request.path_params["kind"]
        try:
            if kind not in ("raw", "processed"):
                raise KeyError
            path = self.store.dir_of(rid) / f"{kind}.csv"
        except KeyError:
            return JSONResponse({"error": "Không tìm thấy bản ghi."}, status_code=404)
        return FileResponse(path, media_type="text/csv", filename=f"{rid}_{kind}.csv")


def limit_samples(*parts):
    for p in parts:
        if any(not isinstance(p.get(k), list) or len(p[k]) > MAX_SAMPLES for k in ("t", "acc", "rot")):
            raise ApiError(422, "Dữ liệu cảm biến thiếu hoặc quá dài.")


async def read_body(request, limit):
    data = b""
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise ApiError(413, "Dữ liệu gửi lên quá lớn.")
    return data
