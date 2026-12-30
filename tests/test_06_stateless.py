"""Chế độ PHONEPOSE_STATELESS=1 (Vercel): mỗi yêu cầu có thể rơi vào một container khác, không chung RAM hay ổ đĩa.

Test chạy hai tiến trình app.py với thư mục tạm riêng và gửi các bước của MỘT người dùng luân phiên vào hai bên.
"""
import base64
import itertools
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest
from conftest import ROOT, free_port, wait_http

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def call(tmp_path_factory):
    procs, urls = [], []
    for i in range(2):
        tmp, port = str(tmp_path_factory.mktemp(f"container{i}")), free_port()
        env = {**os.environ, "PORT": str(port), "PHONEPOSE_STATELESS": "1", "GRADIO_ANALYTICS_ENABLED": "False",
               "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}
        env.pop("PHONEPOSE_PASSWORD", None)
        procs.append(subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        urls.append(f"http://127.0.0.1:{port}")
    try:
        assert all(wait_http(u + "/config") for u in urls), "app.py không khởi động được"
        with urllib.request.urlopen(urls[0] + "/config", timeout=10) as r:
            deps = {d["api_name"]: d for d in json.load(r)["dependencies"]}
        turn = itertools.cycle(urls)

        def run(name, *data):
            assert deps[name]["queue"] is False, "sự kiện còn dùng hàng đợi thì cần hai yêu cầu tới cùng một container"
            body = json.dumps({"data": data, "fn_index": deps[name]["id"], "session_hash": "mot_nguoi_dung"}).encode()
            req = urllib.request.Request(next(turn) + "/gradio_api/run/predict", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)["data"]
        yield run
    finally:
        for p in procs:
            p.kill()
            p.wait()


def csv_in(markup):
    return base64.b64decode(re.search(r'data-csv="([^"]+)"', markup)[1]).decode("utf-8-sig").splitlines()


CH = ["body_acc_x"]


def test_sample_classify_history_across_containers(call):
    cur = call("on_use_sample", "Đứng", None, CH)[0]
    assert np.shape(cur["x"]) == (9, 128)
    out = call("on_classify", cur, [])
    pred, rank, history = out[0], out[4], out[6]
    assert len(pred["probs"]) == 6 and len(csv_in(rank)) == 7
    out = call("on_classify", cur, history)
    hist_html = call("on_history_change", out[6])[0]
    assert len(csv_in(hist_html)) == 3


def test_uploaded_file_travels_with_request(call, good_csv, samples):
    raw = good_csv.read_bytes()
    out = call("on_file", json.dumps({"name": "../a<b>.csv", "size": len(raw), "data": base64.b64encode(raw).decode()}), CH)
    assert np.allclose(out[0]["x"], samples["x"][0], atol=1e-4)
    assert not re.search(r"[<>/\\]", out[0]["name"])
    assert call("on_classify", out[0], [])[0]["probs"]


@pytest.mark.parametrize("payload, reason", [
    (json.dumps({"name": "to.csv", "size": 11e6, "data": ""}), "vượt giới hạn 3 MB"),
    ("khong phai json", "Không nhận được nội dung tệp"),
])
def test_bad_upload_is_explained(call, payload, reason):
    out = call("on_file", payload, CH)
    assert out[0] is None and reason in out[2]


@pytest.mark.parametrize("state, reason", [
    (None, "Chưa có tín hiệu"),
    ({"x": [[1, 2], [3]], "source": "file"}, "Tín hiệu không hợp lệ"),
    ({"x": np.zeros((9, 128)).tolist(), "source": "recording", "name": "../../x"}, "Không tìm thấy bản ghi"),
    ({"x": np.zeros((9, 128)).tolist()}, "Có lỗi khi xử lý"),
])
def test_bad_client_state_shows_notice(call, state, reason):
    """Trạng thái do trình duyệt gửi nên có thể bị sửa: phải báo lỗi gọn, không trả 500."""
    out = call("on_classify", state, [])
    assert reason in out[-1]
