"""Sinh evidence/TEST_LOG.md từ evidence/results_before.json và results_after.json.

Chạy: python tools/make_log.py
"""
import json
from datetime import datetime
from pathlib import Path

EV = Path(__file__).resolve().parent.parent / "evidence"


def load(label):
    p = EV / f"results_{label}.json"
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}


def mark(r):
    if not r:
        return "—"
    return {"passed": "✅ PASS", "failed": "❌ FAIL", "skipped": "⏭ SKIP"}.get(r["outcome"], r["outcome"])


def metrics(r):
    return "; ".join(f"{k}={v}" for k, v in (r or {}).get("metrics", {}).items()) or "—"


def main():
    before, after = load("before"), load("after")
    ids = sorted(set(before) | set(after))
    lines = [f"# Nhật ký kiểm thử & tấn công PhonePose\n", f"_Sinh lúc {datetime.now():%Y-%m-%d %H:%M}_\n"]
    for title, prefix in (("Phần 1 – Test chức năng (F01–F10)", "F"), ("Phần 2 – Tấn công (A01–A11)", "A")):
        lines += [f"\n## {title}\n", "| ID | Nội dung | Loại | Trước khi vá | Sau khi vá | Số liệu đo (sau vá) |", "|---|---|---|---|---|---|"]
        for i in ids:
            if not i.startswith(prefix):
                continue
            r = after.get(i) or before.get(i)
            lines.append(f"| {i} | {r['title']} | {r['kind']} | {mark(before.get(i))} | {mark(after.get(i))} | {metrics(after.get(i))} |")
    lines.append("\n## Chi tiết lỗi / lỗ hổng ghi nhận TRƯỚC khi vá\n")
    for i in ids:
        r = before.get(i)
        if r and r["outcome"] == "failed":
            lines += [f"### {i} – {r['title']}", f"- Số liệu: {metrics(r)}", f"- Thông báo: `{r['message'].strip().splitlines()[-1] if r['message'].strip() else ''}`\n"]
    still = [i for i, r in after.items() if r["outcome"] == "failed"]
    lines.append("\n## Còn tồn tại sau khi vá\n")
    for i in still:
        lines.append(f"- {i} – {after[i]['title']}: {after[i]['message'].strip().splitlines()[-1] if after[i]['message'].strip() else ''}")
    if not still:
        lines.append("- Không có.")
    lines += [
        "\n## Ghi chú trung thực về phương pháp\n",
        "- Cột *Trước khi vá* chạy với `app.py` gốc (chỉ thêm hàm `predict_probs` mỏng để test gọi được). F03 và A06 'FAIL' trước khi vá một phần do lỗi của chính script test (Playwright `networkidle`; kỳ vọng sai với tệp 1 dòng dài) — đã sửa test trước lần chạy 'sau khi vá'.",
        "- Bản chạy 'trước' của A11 dùng tiêu chí cũ (chỉ đo có chặn tải thừa hay không); bản 'sau' dùng tiêu chí chặt hơn (người dùng hợp lệ ở IP khác vẫn được phục vụ khi thử lại).",
        "- A01: phòng thủ làm mượt chỉ phát hiện ~30% mẫu FGSM (ε=0.1), báo động nhầm ~6%. Đây là giảm thiểu, không phải bảo vệ hoàn toàn; kẻ tấn công thích nghi (adaptive) vẫn có thể vượt qua. Cần adversarial training để cải thiện thật sự.",
        "- A03: quét backdoor cho mức tăng tối đa ~0.29 (ngưỡng 0.30) — sát ngưỡng, nên xem là *chưa loại trừ được* mô hình nhạy với trigger biên độ lớn, không phải bằng chứng có backdoor.",
        "- A04/A11: giới hạn tốc độ theo IP (60 lượt/phút) và hàng đợi tối đa 64. DDoS phân tán thật sự cần thêm tầng reverse proxy/CDN (nginx limit_req, Cloudflare) ngoài phạm vi ứng dụng.",
        "- A05: AUC≈0.50 nên không phát hiện rò rỉ thành viên; không cần phòng thủ bổ sung.",
        "- A07: pool được thay mới khi timeout, nhưng luồng bị treo vẫn chạy nền tới khi tự kết thúc (giới hạn của threading). Giải pháp triệt để: parse trong process con có thể kill.",
    ]
    (EV / "TEST_LOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("OK", EV / "TEST_LOG.md")


if __name__ == "__main__":
    main()
