"""Smoke test cho app.py: nạp mô hình TorchScript, dữ liệu mẫu và chạy suy luận.

Chạy: pytest -q tests/
"""
import os
import re
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402  (import app chỉ dựng giao diện, không launch server)


def test_model_loaded():
    assert app.model is not None, f"Không tải được mô hình: {app.model_error}"


def test_samples_loaded():
    assert app.SAMPLES is not None, "Thiếu samples/uci_har_test_samples.npz"
    x = app.SAMPLES["x"]
    assert x.ndim == 3 and x.shape[1:] == (9, app.SEQ_LEN)


def test_inference_shape_and_probs():
    x = torch.from_numpy(app.SAMPLES["x"][:1])
    with torch.no_grad():
        probs = torch.softmax(app.model(x), dim=1).numpy()
    assert probs.shape == (1, len(app.CLASSES))
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)


def test_accuracy_on_bundled_samples():
    # Mô hình hiện tại đạt ~83% trên 24 mẫu; chặn ở 70% để bắt lỗi hồi quy rõ rệt
    x = torch.from_numpy(app.SAMPLES["x"])
    with torch.no_grad():
        pred = app.model(x).argmax(dim=1).numpy()
    acc = float((pred == app.SAMPLES["y"]).mean())
    assert acc >= 0.70, f"Độ chính xác trên mẫu giảm còn {acc:.2%}"


@pytest.mark.parametrize("ext", [".csv", ".json"])
def test_parse_roundtrip(tmp_path, ext):
    x = app.SAMPLES["x"][0]
    path = tmp_path / f"signal{ext}"
    if ext == ".csv":
        app.write_signal_csv(x, str(path))
    else:
        import json
        path.write_text(json.dumps({k: x[i].tolist() for i, k in enumerate(app.CHANNEL_KEYS)}))
    arr, n_steps, _ = app.parse_signal_file(str(path))
    assert n_steps == app.SEQ_LEN
    assert np.allclose(arr, x, atol=1e-4)


def _wave_axis(cur, channels):
    """(giá trị thấp nhất, cao nhất) ghi trên trục đứng của biểu đồ sóng."""
    labels = re.findall(r'<span style="top:[^"]*">(-?[\d.]+)</span>', app.waveform_html(cur, channels))
    return float(labels[0]), float(labels[-1])


def test_wave_does_not_magnify_sensor_noise():
    """Ngồi yên chỉ rung cỡ 0,01 g: phải vẽ gần như phẳng, không kéo cao đầy khung như sóng đi bộ."""
    sit = app.sample_record(int(np.where(app.SAMPLES["index"] == 947)[0][0]))
    lo, hi = _wave_axis(sit, app.CHANNEL_KEYS[:3])
    assert hi - lo >= app.MIN_WAVE_SPAN
    assert np.ptp(np.asarray(sit["x"])[:3]) < 0.05 * (hi - lo)


def test_wave_axis_contains_whole_signal():
    for i in range(len(app.SAMPLES["y"])):
        cur = app.sample_record(i)
        for channels in (app.CHANNEL_KEYS, app.DEFAULT_CHANNELS, *[[k] for k in app.CHANNEL_KEYS]):
            v = np.asarray(cur["x"])[[app.CHANNEL_KEYS.index(k) for k in channels]]
            lo, hi = _wave_axis(cur, channels)
            assert lo <= v.min() + 5e-3 and hi >= v.max() - 5e-3      # nhãn trục đã làm tròn


def test_wave_opens_with_gravity_channels():
    assert app.DEFAULT_CHANNELS == ["total_acc_x", "total_acc_y", "total_acc_z"]
