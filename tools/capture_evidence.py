"""Chụp màn hình bằng chứng bằng Playwright → evidence/screenshots/*.png

  1. Giao diện thật (server app.py): luồng bình thường, tệp lỗi, đầu vào độc hại bị từ chối, cảnh báo mẫu đối kháng, lịch sử.
  2. Log pytest trước/sau khi vá (render dạng terminal).
  3. Thẻ kết quả từng test case (F01–F10, A01–A11) với trạng thái trước/sau + số liệu.

Chạy: python tools/capture_evidence.py   (cần: pip install playwright && playwright install chromium)
"""
import html
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
EV = ROOT / "evidence"
SHOTS = EV / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_inputs(tmp):
    import app
    x = app.SAMPLES["x"]
    y = app.SAMPLES["y"]
    files = {}
    app.write_signal_csv(x[16], tmp / "dung_hop_le.csv")
    files["good"] = tmp / "dung_hop_le.csv"
    rng = np.random.default_rng(1)
    app.write_signal_csv(rng.standard_normal((9, 128)).astype(np.float32), tmp / "nhieu_trang_tan_cong.csv")
    files["noise"] = tmp / "nhieu_trang_tan_cong.csv"
    app.write_signal_csv((x[16] * 9.81).astype(np.float32), tmp / "sai_don_vi_m_s2.csv")
    files["units"] = tmp / "sai_don_vi_m_s2.csv"
    with open(tmp / "qua_nang_11MB.csv", "wb") as f:
        f.truncate(11 * 1024 * 1024)
    files["big"] = tmp / "qua_nang_11MB.csv"
    (tmp / "nhi_phan_gia_csv.csv").write_bytes(os.urandom(50_000))
    files["binary"] = tmp / "nhi_phan_gia_csv.csv"
    # mẫu đối kháng bị cờ cảnh báo
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))
    xa = xt.clone().requires_grad_(True)
    torch.nn.functional.cross_entropy(app.model(xa), yt).backward()
    adv = (xt + 0.1 * xa.grad.sign()).detach().numpy()
    for i in range(len(x)):
        with torch.no_grad():
            wrong = int(app.model(torch.from_numpy(adv[i:i + 1])).argmax(1)) != int(y[i])
            right_before = int(app.model(xt[i:i + 1]).argmax(1)) == int(y[i])
        if wrong and right_before and app.predict_probs(adv[i])[1]:
            app.write_signal_csv(adv[i], tmp / "mau_doi_khang_FGSM.csv")
            files["adv"] = tmp / "mau_doi_khang_FGSM.csv"
            break
    return files


def ui_shots(pw, url, files):
    b = pw.chromium.launch()
    page = b.new_page(viewport={"width": 1440, "height": 1100})
    page.goto(url, wait_until="domcontentloaded")
    page.get_by_role("button", name="Dùng dữ liệu mẫu").first.wait_for(timeout=40000)
    time.sleep(1.5)

    def shot(name):
        time.sleep(1.0)
        page.screenshot(path=str(SHOTS / name), full_page=True)
        print("  ->", name)

    shot("ui_01_trang_chu.png")
    page.get_by_role("button", name="Phân loại tư thế").first.click()
    page.wait_for_selector(".pp-result-name", timeout=20000)
    shot("ui_02_ket_qua_phan_loai.png")

    def upload(key):
        page.set_input_files("input[type=file]", str(files[key]))
        time.sleep(2.5)

    for key, name in (("big", "ui_03_tep_qua_10MB_bi_tu_choi.png"), ("binary", "ui_04_tep_nhi_phan_bi_tu_choi.png"),
                      ("noise", "ui_05_A02_nhieu_trang_bi_tu_choi.png"), ("units", "ui_06_A02_sai_don_vi_bi_tu_choi.png")):
        upload(key)
        shot(name)
    if "adv" in files:
        upload("adv")
        page.get_by_role("button", name="Phân loại tư thế").first.click()
        page.wait_for_selector(".pp-result-name", timeout=20000)
        shot("ui_07_A01_canh_bao_mau_doi_khang.png")
    page.get_by_role("button", name="Lịch sử").first.click()
    time.sleep(1.5)
    shot("ui_08_lich_su.png")
    b.close()


def render_html(pw, body, out, width=1400, height=900):
    css = """body{margin:0;background:#0f172a;font-family:Segoe UI,Arial,sans-serif;color:#e2e8f0}
    .wrap{padding:24px 28px}h1{font-size:22px;margin:0 0 14px}
    pre{font:13px/1.45 Consolas,monospace;white-space:pre-wrap;margin:0}
    .ok{color:#4ade80}.bad{color:#f87171}.mut{color:#94a3b8}"""
    f = Path(tempfile.gettempdir()) / "pp_evidence.html"
    f.write_text(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body><div class='wrap'>{body}</div></body></html>", encoding="utf-8")
    b = pw.chromium.launch()
    p = b.new_page(viewport={"width": width, "height": height})
    p.goto(f.as_uri())
    p.screenshot(path=str(SHOTS / out), full_page=True)
    b.close()
    print("  ->", out)


def term_html(path, title):
    lines = []
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        cls = "ok" if "PASSED" in ln or " passed" in ln else ("bad" if "FAILED" in ln or "ERROR" in ln or " failed" in ln else "")
        lines.append(f"<span class='{cls}'>{html.escape(ln)}</span>")
    return f"<h1>{html.escape(title)}</h1><pre>" + "\n".join(lines) + "</pre>"


def term_shots(pw):
    for label, title in (("before", "pytest — TRƯỚC khi vá lỗ hổng"), ("after", "pytest — SAU khi vá lỗ hổng")):
        src = EV / f"pytest_{label}.txt"
        if not src.exists():
            continue
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
        # chỉ giữ phần liệt kê PASSED/FAILED + dòng tổng kết để ảnh gọn
        keep = [l for l in lines if "::" in l and ("PASSED" in l or "FAILED" in l or "ERROR" in l or "SKIPPED" in l)]
        keep += [l for l in lines if l.startswith("=") and ("passed" in l or "failed" in l)]
        tmp = EV / f"_term_{label}.txt"
        tmp.write_text("\n".join(keep), encoding="utf-8")
        render_html(pw, term_html(tmp, title), f"pytest_{label}.png", width=1100, height=600)
        tmp.unlink()


def card_shots(pw):
    def load(lbl):
        p = EV / f"results_{lbl}.json"
        return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}

    before, after = load("before"), load("after")
    css = """<style>.card{background:#1e293b;border-radius:10px;padding:18px 22px;margin-bottom:12px;max-width:1100px}
    .row{display:flex;gap:14px;margin-top:10px}.b{flex:1;border-radius:8px;padding:10px 14px;background:#0f172a}
    .pass{color:#4ade80;font-weight:700}.fail{color:#f87171;font-weight:700}.t{font-size:18px;font-weight:600}
    .k{color:#94a3b8;font-size:12px}code{color:#fbbf24;word-break:break-all}</style>"""

    def stat(r):
        if not r:
            return "<span class='k'>không chạy</span>"
        ok = r["outcome"] == "passed"
        m = "".join(f"<div><code>{html.escape(k)}</code> = {html.escape(str(v))}</div>" for k, v in r.get("metrics", {}).items())
        msg = "" if ok else f"<div class='k'>{html.escape((r['message'].strip().splitlines() or [''])[-1][:240])}</div>"
        return f"<div class='{'pass' if ok else 'fail'}'>{'✅ PASS' if ok else '❌ FAIL'}</div>{m}{msg}"

    for i in sorted(set(before) | set(after)):
        r = after.get(i) or before.get(i)
        body = (f"{css}<div class='card'><div class='k'>{html.escape(r['kind'])} · {i}</div><div class='t'>{html.escape(r['title'])}</div>"
                f"<div class='row'><div class='b'><div class='k'>TRƯỚC khi vá</div>{stat(before.get(i))}</div>"
                f"<div class='b'><div class='k'>SAU khi vá</div>{stat(after.get(i))}</div></div></div>")
        render_html(pw, body, f"case_{i}.png", width=1160, height=300)


def main():
    from playwright.sync_api import sync_playwright
    tmp = Path(tempfile.mkdtemp(prefix="pp_inputs_"))
    files = make_inputs(tmp)
    port = free_port()
    proc = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env={**os.environ, "PORT": str(port)},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    for _ in range(90):
        try:
            urllib.request.urlopen(url, timeout=2)
            break
        except Exception:
            time.sleep(1)
    try:
        with sync_playwright() as pw:
            print("Giao diện:")
            ui_shots(pw, url, files)
            print("Log pytest:")
            term_shots(pw)
            print("Thẻ test case:")
            card_shots(pw)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
