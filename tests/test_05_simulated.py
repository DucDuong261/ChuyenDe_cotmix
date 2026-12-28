"""Kiểm thử bộ 100 mẫu MÔ PHỎNG từ UCI-HAR và công cụ tools/danh_gia_mo_phong.py.

Không đặt ngưỡng accuracy cho bộ mô phỏng: kết quả kém vẫn phải được báo cáo như thật.
"""
import csv
import json

import numpy as np
import pytest

from phone.store import metrics
from tools import danh_gia_mo_phong as dg

EXCLUDED = [2, 6, 7, 9, 11, 12, 13, 16, 18, 23]
STORED = dg.OUT / "ket_qua.json"


def save_npz(path, x, y, subject, split="test", index=None):
    n = len(x)
    np.savez(path, x=np.asarray(x, np.float32), y=np.asarray(y, np.int64), subject=np.asarray(subject, np.int64),
             source_split=np.array([split] * n, "<U5"), source_index=np.arange(n) if index is None else np.asarray(index),
             params_json=np.array(json.dumps({"seed": 0, "excluded_subjects": EXCLUDED})))
    return path


# ------------------------------------------------------------ bộ mẫu đúng quy ước
@pytest.fixture(scope="module")
def sim():
    if not dg.NPZ.is_file():
        pytest.skip(f"Chưa có {dg.NPZ.name}, tạo bằng tools/mo_phong_uci_har.py")
    with np.load(dg.NPZ, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def test_contract(sim):
    assert sim["x"].dtype == np.float32 and sim["x"].shape == (100, 9, 128)
    for k in ("y", "subject", "source_index"):
        assert sim[k].dtype == np.int64 and sim[k].shape == (100,), k
    assert sim["source_split"].dtype == np.dtype("<U5") and set(sim["source_split"]) <= {"train", "test"}
    assert sim["params_json"].shape == () and sim["params_json"].dtype.kind == "U"
    params = json.loads(str(sim["params_json"]))
    assert "seed" in params and sorted(params["excluded_subjects"]) == EXCLUDED


def test_balance_and_people(sim):
    assert np.bincount(sim["y"], minlength=6).tolist() == [17, 17, 17, 17, 16, 16]
    assert not set(sim["subject"].tolist()) & set(EXCLUDED)
    assert set(sim["subject"].tolist()) <= set(range(1, 31))


def test_physical_range(sim, app_module):
    x = sim["x"]
    assert np.isfinite(x).all()
    assert np.abs(x).max() <= app_module.MAX_ABS_VALUE
    norm = np.linalg.norm(x[:, 6:9].mean(axis=2), axis=1)
    assert norm.min() >= 0.7 and norm.max() <= 1.4, (norm.min(), norm.max())


def test_samples_distinct(sim, samples):
    """RMS khác biệt trên 9 kênh: không mẫu nào là bản sao của mẫu khác hoặc của 24 mẫu có sẵn."""
    x, ref = sim["x"].reshape(100, -1), samples["x"].reshape(len(samples["x"]), -1)
    rms = lambda a, b: np.sqrt(((a - b) ** 2).mean(axis=1))  # noqa: E731
    among = min(rms(x[i + 1:], x[i]).min() for i in range(99))
    assert among > 1e-3
    assert min(rms(x, r).min() for r in ref) > 1e-3


def test_source_rows(sim):
    """Nhãn và mã người khớp cửa sổ gốc (load_originals báo lỗi nếu lệch), và mẫu không phải bản chép của cửa sổ gốc."""
    org = dg.load_originals(sim)
    if org is None:
        pytest.skip("Không có bộ dữ liệu UCI-HAR gốc")
    assert np.sqrt(((sim["x"] - org) ** 2).mean(axis=(1, 2))).min() > 1e-3


# ------------------------------------------------------------ công cụ đánh giá, trên dữ liệu nhỏ
@pytest.fixture
def small(tmp_path, samples):
    """24 mẫu có sẵn, mẫu 0 bị xóa trọng lực nên kiểm tra an toàn phải từ chối."""
    x = samples["x"].copy()
    x[0, 6:9] = 0
    return save_npz(tmp_path / "small.npz", x, samples["y"], samples["subject"])


def test_wilson():
    assert dg.wilson(8, 10) == pytest.approx([0.4902, 0.9433], abs=1e-4)
    assert dg.wilson(0, 10)[0] == 0 and dg.wilson(10, 10)[1] == 1


def test_score_by_hand():
    rows = [{"pred": p, "suspicious": s} for p, s in ((0, False), (dg.REJECTED, False), (1, False), (0, True))]
    r = dg.score([0, 0, 1, 1], rows, np.array([1, 1, 3, 3]), ["a", "b"])
    assert (r["correct"], r["accuracy"], r["rejected"], r["suspicious"], r["suspicious_wrong"]) == (2, 0.5, 1, 1, 1)
    assert r["confusion"] == [[1, 0], [1, 1]]
    # F1 lớp a = 2/(2+2), lớp b = 2/(2+1)
    assert r["macro_f1"] == pytest.approx((1 / 2 + 2 / 3) / 2, abs=1e-4)
    assert [p["accuracy"] for p in r["by_person"]] == [0.5, 0.5]


def test_score_matches_phone_store():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 6, 80), rng.integers(0, 6, 80)
    a = dg.score(y, [{"pred": int(k), "suspicious": False} for k in p], y, list("abcdef"))
    b = metrics(y, p, 6)
    assert a["confusion"] == b["confusion"]
    assert (a["accuracy"], a["macro_f1"]) == pytest.approx((b["accuracy"], b["macro_f1"]), abs=1e-4)


def test_score_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 6, 80), rng.integers(-1, 6, 80)  # -1: bị từ chối
    assert (p == dg.REJECTED).any()
    r = dg.score(y, [{"pred": int(k), "suspicious": False} for k in p], y, list("abcdef"))
    lab = list(range(6))
    assert r["accuracy"] == pytest.approx(sk.accuracy_score(y, p), abs=1e-6)
    assert r["macro_f1"] == pytest.approx(sk.f1_score(y, p, labels=lab, average="macro"), abs=1e-6)
    assert [c["recall"] for c in r["per_class"]] == pytest.approx(sk.recall_score(y, p, labels=lab, average=None), abs=1e-6)
    assert r["confusion"] == sk.confusion_matrix(y, p, labels=lab).tolist()


def test_rejected_window_counts_as_wrong(small, tmp_path, app_module, samples):
    res, table = dg.evaluate(small, app_module, raw=tmp_path / "khong_co")
    r = res["mo_phong"]
    assert r["n"] == 24 and r["rejected"] == 1
    assert table[0]["du_doan"] == "tu_choi" and table[0]["dung"] == 0 and table[0]["ly_do_tu_choi"]
    expect = [int(np.argmax(app_module.predict_probs(x)[0])) for x in samples["x"][1:]]
    assert r["correct"] == int((np.array(expect) == samples["y"][1:]).sum())
    assert r["accuracy"] == round(r["correct"] / 24, 6)
    assert res["mo_hinh"]["khop_integrity_json"]


def test_output_identical_and_honest(small, tmp_path):
    for d in ("a", "b"):
        dg.main(["--npz", str(small), "--out", str(tmp_path / d), "--raw", str(tmp_path / "khong_co")])
    names = {"ket_qua.json", "du_doan.csv", "BAO_CAO.md"}
    assert {p.name for p in (tmp_path / "a").iterdir()} == names
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes(), n
    with open(tmp_path / "a" / "du_doan.csv", encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 24
    res = json.loads((tmp_path / "a" / "ket_qua.json").read_text(encoding="utf-8"))
    assert res["goc"] is None and res["so_sanh"] is None
    md = (tmp_path / "a" / "BAO_CAO.md").read_text(encoding="utf-8")
    for text in ("MÔ PHỎNG", "không phải bản ghi từ điện thoại thật", "không phải bằng chứng mới", "Trọng số giữ nguyên",
                 "Không huấn luyện", "Lớp yếu", "bỏ qua phần so sánh", "Mẫu bị từ chối"):
        assert text in md, text
    assert "\u2014" not in md


def test_paired_originals(tmp_path, app_module, samples):
    """Bộ UCI-HAR giả gồm 24 mẫu có sẵn, thứ tự dòng đảo ngược để bắt lỗi dùng sai source_index."""
    raw, x = tmp_path / "raw", samples["x"]
    (raw / "test" / "Inertial Signals").mkdir(parents=True)
    for c, s in enumerate(dg.SIGNALS):
        np.savetxt(raw / "test" / "Inertial Signals" / f"{s}_test.txt", x[::-1, c], fmt="%.9e")
    np.savetxt(raw / "test" / "y_test.txt", samples["y"][::-1] + 1, fmt="%d")
    np.savetxt(raw / "test" / "subject_test.txt", samples["subject"][::-1], fmt="%d")
    sim_x = x.copy()
    sim_x[0, 6:9] = 0
    index = np.arange(24)[::-1]
    npz = save_npz(tmp_path / "s.npz", sim_x, samples["y"], samples["subject"], index=index)
    assert np.array_equal(dg.load_originals(dg.load_npz(npz), raw), x)
    res, table = dg.evaluate(npz, app_module, raw=raw)
    assert res["goc"]["rejected"] == 0 and res["mo_phong"]["rejected"] == 1
    assert res["so_sanh"]["changed"] == 1
    assert res["goc"]["correct"] - res["mo_phong"]["correct"] == res["so_sanh"]["right_to_wrong"] == table[0]["goc_dung"]

    wrong = save_npz(tmp_path / "w.npz", sim_x, (samples["y"] + 1) % 6, samples["subject"], index=index)
    with pytest.raises(ValueError, match="không khớp"):
        dg.load_originals(dg.load_npz(wrong), raw)


# ------------------------------------------------------------ bằng chứng đã lưu khớp lần chạy mới
def test_stored_result_matches(sim, app_module):
    if not STORED.is_file():
        pytest.skip("Chưa có evidence/mo_phong_100/ket_qua.json, tạo bằng tools/danh_gia_mo_phong.py")
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    fresh, _ = dg.evaluate(dg.NPZ, app_module)
    for part in ("du_lieu", "mo_hinh", "mo_phong"):
        assert fresh[part] == stored[part], f"{part}: kết quả đã lưu không khớp, chạy lại tools/danh_gia_mo_phong.py"
    if fresh["goc"] and stored["goc"]:
        assert fresh["goc"] == stored["goc"] and fresh["so_sanh"] == stored["so_sanh"]
