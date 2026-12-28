"""Lưu bản ghi điện thoại làm dữ liệu KIỂM THỬ. Chỉ thêm tệp mới, không bao giờ ghi đè.

phone_recordings/
  recordings/<id>/raw.csv            tín hiệu thô đúng như trình duyệt trả
                  still.csv          (túi quần) đoạn đứng yên để hiệu chỉnh hướng máy
                  processed.csv      9 kênh sau xử lý, 50 Hz
                  meta.json          nhãn thật, mã người, máy, hệ điều hành, tần số, thời điểm, hệ trục
                  prediction.json    có sau khi bấm Phân loại
                  discarded.json     có nếu người ghi bỏ bản này TRƯỚC khi xem kết quả
"""
import csv
import json
import os
import re
import secrets
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

ID_RE = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")   # \Z: "$" vẫn nhận ký tự xuống dòng ở cuối
POSITIONS = ("pocket", "hip")
PERSON_RE = re.compile(r"[A-Za-z0-9_-]{1,16}\Z")

README = """Dữ liệu kiểm thử thật của PhonePose, ghi bằng điện thoại.

KHÔNG dùng thư mục này để huấn luyện, chọn mô hình hay chỉnh tham số.
Không sửa hoặc xóa từng bản ghi để làm đẹp kết quả. Dữ liệu gắn với người thật nên không đưa lên Git.
"""


class Store:
    def __init__(self, root, class_keys, channel_keys):
        self.root = Path(root)
        self.classes = list(class_keys)
        self.channels = list(channel_keys)
        self.rec = self.root / "recordings"
        self._lock = threading.Lock()

    # ------------------------------------------------ ghi
    def _prepare(self):
        self.rec.mkdir(parents=True, exist_ok=True)
        try:
            self._write(self.root / "README.txt", README)
        except FileExistsError:
            pass

    @staticmethod
    def _write(path, text):
        """Ghi trọn vẹn vào tệp tạm rồi mới đặt tên thật, lỗi FileExistsError nếu tên đã có."""
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
        with open(tmp, "x", encoding="utf-8", newline="") as f:
            f.write(text)
        try:
            os.link(tmp, path)                       # khác os.replace: không bao giờ ghi đè
        except FileExistsError:
            raise
        except OSError:                              # ổ đĩa không hỗ trợ liên kết cứng
            with open(path, "x", encoding="utf-8", newline="") as f:
                f.write(text)
        finally:
            tmp.unlink()

    def _json(self, path, obj):
        self._write(path, json.dumps(obj, ensure_ascii=False, indent=2))

    @staticmethod
    def _new_id(*parts):
        return "_".join([datetime.now().strftime("%Y%m%d_%H%M%S"), *parts, secrets.token_hex(3)])

    def save_recording(self, raw, x9, meta, still=None):
        self._prepare()
        rid = self._new_id(meta["person"], meta["label"])
        tmp = self.rec / f".tmp_{rid}"
        tmp.mkdir()  # lỗi nếu trùng
        for name, part in (("raw.csv", raw), ("still.csv", still)):
            if part is None:
                continue
            with open(tmp / name, "x", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t_ms", "acc_g_x_ms2", "acc_g_y_ms2", "acc_g_z_ms2", "rot_alpha", "rot_beta", "rot_gamma"])
                w.writerows([t, *a, *r] for t, a, r in zip(part["t"], part["acc"], part["rot"]))
        with open(tmp / "processed.csv", "x", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.channels)
            w.writerows([f"{v:.6f}" for v in row] for row in np.asarray(x9).T)
        self._json(tmp / "meta.json", {"id": rid, "created_at": now(), "purpose": "test_only", **meta})
        tmp.rename(self.rec / rid)  # chỉ xuất hiện khi đã ghi đủ
        return rid

    def dir_of(self, rid):
        d = self.rec / str(rid)
        if not ID_RE.match(str(rid)) or not (d / "meta.json").is_file():
            raise KeyError("Không tìm thấy bản ghi.")
        return d

    def windows_source(self, rid):
        """Đọc lại 9 kênh đã lưu, để kết quả phân loại luôn khớp tệp trên đĩa."""
        return np.loadtxt(self.dir_of(rid) / "processed.csv", delimiter=",", skiprows=1).T

    def prediction(self, rid):
        p = self.dir_of(rid) / "prediction.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def save_prediction(self, rid, pred):
        d = self.dir_of(rid)
        with self._lock:
            if (d / "discarded.json").exists():
                raise ValueError("Bản ghi này đã bị bỏ.")
            try:
                self._json(d / "prediction.json", {"created_at": now(), **pred})
            except FileExistsError:
                pass
        return self.prediction(rid)

    def discard(self, rid, reason):
        d = self.dir_of(rid)
        with self._lock:
            if (d / "prediction.json").exists():
                raise ValueError("Bản ghi đã phân loại nên được giữ trong thống kê, không bỏ được.")
            try:
                self._json(d / "discarded.json", {"created_at": now(), "reason": str(reason)[:200]})
            except FileExistsError:
                pass

    # ------------------------------------------------ tổng hợp
    def all(self):
        out = []
        for d in sorted(self.rec.glob("*/")) if self.rec.is_dir() else []:
            if d.name.startswith(".tmp_") or not (d / "meta.json").is_file():
                continue
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            p = self.prediction(d.name)
            state = "discarded" if (d / "discarded.json").exists() else ("classified" if p else "unclassified")
            out.append({"meta": m, "prediction": p, "state": state})
        return out

    def _summary_of(self, rows):
        done = [r for r in rows if r["state"] == "classified"]
        y = [self.classes.index(r["meta"]["label"]) for r in done]
        p = [r["prediction"]["pred"] for r in done]
        return {
            **metrics(y, p, len(self.classes)),
            "counts": {s: sum(r["state"] == s for r in rows) for s in ("classified", "unclassified", "discarded")},
            "people": len({r["meta"]["person"] for r in done}),
        }

    def summary(self):
        """Tách theo vị trí máy: túi quần khác cách đeo của UCI-HAR nên không gộp chung một con số."""
        rows = self.all()
        where = lambda r: r["meta"].get("position", "hip")  # noqa: E731
        return {
            "positions": {k: self._summary_of([r for r in rows if where(r) == k]) for k in POSITIONS},
            "recordings": [{
                "position": where(r),
                "id": r["meta"]["id"], "created_at": r["meta"]["created_at"], "label": self.classes.index(r["meta"]["label"]),
                "person": r["meta"]["person"], "device": r["meta"]["device"].get("model", ""), "os": r["meta"]["device"].get("os", ""),
                "rate_hz": r["meta"]["stats"]["rate_hz"], "wear_ok": r["meta"]["wear"]["ok"], "state": r["state"],
                "pred": r["prediction"]["pred"] if r["prediction"] else None,
                "conf": max(r["prediction"]["probs"]) if r["prediction"] else None,
            } for r in reversed(rows)],
        }


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def metrics(y_true, y_pred, n):
    """Accuracy, ma trận nhầm lẫn (hàng: nhãn thật, cột: dự đoán) và macro-F1.

    Macro-F1 lấy trung bình trên các lớp có mặt trong nhãn thật hoặc dự đoán, giống mặc định của scikit-learn."""
    cm = np.zeros((n, n), dtype=int)
    for a, b in zip(y_true, y_pred):
        cm[a, b] += 1
    total = int(cm.sum())
    if not total:
        return {"n": 0, "accuracy": None, "macro_f1": None, "confusion": cm.tolist(), "per_class": [], "classes_tested": 0}
    tp, sup, prd = np.diag(cm), cm.sum(1), cm.sum(0)
    per = []
    for i in range(n):
        den = sup[i] + prd[i]
        per.append({"support": int(sup[i]), "correct": int(tp[i]), "f1": round(float(2 * tp[i] / den), 4) if den else None})
    f1 = [c["f1"] for c in per if c["f1"] is not None]
    return {"n": total, "accuracy": round(float(tp.sum() / total), 4), "macro_f1": round(float(np.mean(f1)), 4),
            "confusion": cm.tolist(), "per_class": per, "classes_tested": int((sup > 0).sum())}
