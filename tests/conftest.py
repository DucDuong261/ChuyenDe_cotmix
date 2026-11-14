"""Fixture dùng chung + thu thập bằng chứng (evidence) cho báo cáo kiểm thử.

Chạy:
    pytest tests/ -v                       # toàn bộ
    pytest tests/test_01_functional.py -v  # 10 test chức năng
    pytest tests/test_02_attacks.py -v     # 11 test tấn công
    pytest -m "not docker" -v              # bỏ qua test cần Docker

Kết quả từng test (kèm số liệu đo được) ghi vào evidence/results_<EVIDENCE_LABEL>.json
(EVIDENCE_LABEL mặc định "run"; dùng "before"/"after" để so sánh trước-sau khi vá).
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EVIDENCE_DIR = ROOT / "evidence"
LABEL = os.environ.get("EVIDENCE_LABEL", "run")
_RESULTS = {}
_METRICS = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "docker: cần Docker Desktop đang chạy")
    config.addinivalue_line("markers", "live: khởi động server app.py thật")
    config.addinivalue_line("markers", "tc(id, title, kind): metadata test case cho báo cáo")


class Evidence:
    """Ghi số liệu đo được vào báo cáo: ev.add("ti_le_doi_nhan", 0.55)."""

    def __init__(self, nodeid):
        self.nodeid = nodeid

    def add(self, key, value):
        _METRICS.setdefault(self.nodeid, {})[key] = value
        print(f"[evidence] {key} = {value}")


@pytest.fixture
def ev(request):
    return Evidence(request.node.nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call" or (rep.when == "setup" and rep.outcome != "passed"):
        m = item.get_closest_marker("tc")
        args = m.args if m else ()
        kw = m.kwargs if m else {}
        _RESULTS[item.nodeid] = {
            "id": kw.get("id") or (args[0] if args else item.name),
            "title": kw.get("title") or (args[1] if len(args) > 1 else item.name),
            "kind": kw.get("kind") or (args[2] if len(args) > 2 else ""),
            "nodeid": item.nodeid,
            "outcome": rep.outcome,
            "duration_s": round(rep.duration, 3),
            "message": (rep.longreprtext[-600:] if rep.failed else ""),
        }


def pytest_sessionfinish(session, exitstatus):
    if not _RESULTS:
        return
    EVIDENCE_DIR.mkdir(exist_ok=True)
    for nid, r in _RESULTS.items():
        r["metrics"] = _METRICS.get(nid, {})
    out = EVIDENCE_DIR / f"results_{LABEL}.json"
    # gộp với lần chạy trước cùng nhãn (chạy từng file riêng vẫn đủ báo cáo)
    old = {}
    if out.exists():
        try:
            old = {r["nodeid"]: r for r in json.loads(out.read_text(encoding="utf-8"))}
        except Exception:
            old = {}
    old.update(_RESULTS)
    out.write_text(json.dumps(sorted(old.values(), key=lambda r: r["id"]), ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ app & dữ liệu
@pytest.fixture(scope="session")
def app_module():
    import app
    return app


@pytest.fixture(scope="session")
def samples(app_module):
    return app_module.SAMPLES


@pytest.fixture
def good_csv(tmp_path, app_module, samples):
    p = tmp_path / "good.csv"
    app_module.write_signal_csv(samples["x"][0], str(p))
    return p


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


@pytest.fixture(scope="session")
def live_url():
    """Chạy `python app.py` thật trên cổng trống và trả về URL."""
    port = free_port()
    env = {**os.environ, "PORT": str(port), "GRADIO_ANALYTICS_ENABLED": "False"}
    proc = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    if not wait_http(url):
        proc.kill()
        pytest.fail("Server app.py không khởi động được")
    yield url
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


# ------------------------------------------------------------------ Docker
IMAGE = os.environ.get("TEST_IMAGE", "cotmix-uci-har:test")


def _docker_ok():
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


@pytest.fixture(scope="session")
def docker_image():
    if not _docker_ok():
        pytest.skip("Docker không chạy")
    if os.environ.get("SKIP_DOCKER_BUILD") != "1":
        r = subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(ROOT)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
    return IMAGE


@pytest.fixture(scope="session")
def container_url(docker_image):
    port = free_port()
    name = f"pp-test-{port}"
    r = subprocess.run(["docker", "run", "-d", "--name", name, "-p", f"{port}:7860", docker_image],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    url = f"http://127.0.0.1:{port}"
    ok = wait_http(url, timeout=120)
    if not ok:
        logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True).stdout[-800:]
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        pytest.fail("Container không phản hồi:\n" + logs)
    yield url, name
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
