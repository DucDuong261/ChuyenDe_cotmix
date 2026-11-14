"""Sinh PDF báo cáo từ evidence/results_*.json và evidence/screenshots/*.png (Chromium qua Playwright).

Chạy: python tools/make_pdf.py  →  Bao_cao_kiem_thu_va_tan_cong_PhonePose.pdf
"""
import base64
import html
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "evidence"
SH = EV / "screenshots"
OUT = ROOT / "Bao_cao_kiem_thu_va_tan_cong_PhonePose.pdf"


def load(lbl):
    p = EV / f"results_{lbl}.json"
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}


BEFORE, AFTER = load("before"), load("after")


def img(name, cap="", width="100%"):
    p = SH / name
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}" style="width:{width}"><figcaption>{html.escape(cap)}</figcaption></figure>'


def badge(r):
    if not r:
        return '<span class="b na">không chạy</span>'
    ok = r["outcome"] == "passed"
    return f'<span class="b {"ok" if ok else "bad"}">{"PASS" if ok else "FAIL"}</span>'


def metrics(r):
    if not r or not r.get("metrics"):
        return "—"
    return "<br>".join(f"<code>{html.escape(k)}</code> = {html.escape(str(v))}" for k, v in r["metrics"].items())


FUNC = {
    "F01": ("Parse 5 định dạng tệp (csv, txt, json dict, json mảng, npy) và so khớp với dữ liệu gốc.", "Tất cả định dạng cho mảng (9×128) khớp sai số 1e-4."),
    "F02": ("Tệp rỗng, có chữ, thiếu kênh, có NaN, quá ít giá trị.", "Cả 5 tệp bị từ chối bằng ValueError với thông báo tiếng Việt, không crash."),
    "F03": ("Chạy server thật, dùng Playwright: chọn dữ liệu mẫu → phân loại → đọc kết quả → mở tab Lịch sử.", "Kết quả hợp lệ (nhãn trong 6 lớp, độ tin cậy dạng %), lịch sử có đúng 1 dòng."),
    "F04": ("Tệp 11 MB bị từ chối; mock parse chậm hơn timeout.", "Hiện thẻ lỗi, dữ liệu cũ bị xóa; timeout báo rõ."),
    "F05": ("Độ chính xác trên 24 mẫu đi kèm repo, recall theo lớp.", "Accuracy 83,3% (≥70%); mọi lớp có recall > 0, riêng 'Đi bộ' chỉ 0,5."),
    "F06": ("Thêm nhiễu Gaussian σ=0,01 và đổi tỉ lệ ×1,05.", "Giữ nhãn 100% / 95,8% (≥90%)."),
    "F07": ("Tín hiệu vô nghĩa: toàn 0, nhiễu trắng, hoán đổi kênh.", "Trước vá: model tự tin 84–90% trên toàn 0 và nhiễu trắng. Sau vá: bị từ chối."),
    "F08": ("Mock model=None.", "on_classify ném gr.Error kèm nguyên nhân; trạng thái đỏ."),
    "F09": ("Mock model trả logits cố định; mock SAMPLES=None.", "UI hiển thị 'Đi bộ' 100%; lỗi 'không tìm thấy dữ liệu mẫu' rõ ràng."),
    "F10": ("Build Docker image, chạy container, gọi API /on_use_sample và /on_classify.", "HTTP 200 và kết quả phân loại trả về từ container."),
}

ATK = {
    "A01": ("Adversarial evasion (FGSM, ε=0,1)", "Tính gradient trên mô hình rồi cộng nhiễu dấu gradient để đổi nhãn.",
            "Tỉ lệ tấn công thành công 60% trên 600 mẫu test.",
            "Feature squeezing: so sánh nhãn trên tín hiệu gốc và đã làm mượt (kernel 5); lệch nhau thì gắn cờ cảnh báo trên giao diện.",
            "Phát hiện 31,8% mẫu đối kháng, báo nhầm 6% mẫu sạch. Chỉ là giảm thiểu; kẻ tấn công thích nghi vẫn có thể vượt qua."),
    "A02": ("Đầu vào bất thường / giả mạo cảm biến", "Hằng số 1e6, đỉnh nhọn 1e3, sai đơn vị (m/s²), nhiễu trắng, toàn 0.",
            "Cả 5 đầu vào đều được chấp nhận, model trả độ tin cậy cao.",
            "validate_signal: giá trị tuyệt đối ≤ 20 và chuẩn gia tốc trọng lực trung bình total_acc trong [0,7; 1,4] g (dữ liệu thật UCI-HAR nằm trong 0,92–1,08).",
            "5/5 đầu vào độc hại bị từ chối, dữ liệu hợp lệ vẫn qua."),
    "A03": ("Đầu độc dữ liệu / backdoor", "Lật nhãn 'Ngồi'→'Nằm' trong tệp mẫu; quét trigger xung cố định trên model đã triển khai.",
            "Không có cơ chế kiểm tra toàn vẹn.",
            "integrity.json chứa SHA-256 của model và tệp mẫu; app từ chối nạp khi lệch. Image đặt REQUIRE_INTEGRITY=1.",
            "Phát hiện tệp bị lật nhãn. Quét backdoor: mức tăng tối đa 0,286 (ngưỡng 0,30) — sát ngưỡng, chưa thể loại trừ hoàn toàn."),
    "A04": ("Model extraction", "Gửi 150 truy vấn dồn dập để thu phân phối xác suất huấn luyện model thay thế.",
            "150/150 truy vấn được chấp nhận trong 1,4 giây.",
            "Giới hạn 60 yêu cầu/phút theo IP (cửa sổ trượt).",
            "60 được chấp nhận, 90 bị từ chối."),
    "A05": ("Membership inference", "Dùng độ tin cậy để đoán mẫu có thuộc tập train (2000 train vs 2000 test).",
            "AUC = 0,505.", "Không cần phòng thủ bổ sung (AUC xấp xỉ ngẫu nhiên).", "Giữ nguyên, PASS."),
    "A06": ("Tệp tải lên độc hại", "npy chứa pickle (RCE), JSON lồng 200 000 cấp, tệp nhị phân đổi đuôi .csv, header npy nói dối kích thước, dòng 10 MB.",
            "Mã hiện có (allow_pickle=False, giới hạn 10 MB, timeout) đã chặn; test ban đầu FAIL do kỳ vọng sai với tệp một dòng dài.",
            "Giữ allow_pickle=False, timeout, giới hạn kích thước; sửa kỳ vọng test (tệp một dòng hợp lệ chỉ cần xử lý không treo).",
            "Payload pickle không được thực thi; mọi tệp xử lý < 3 giây."),
    "A07": ("DoS tầng ứng dụng – cạn thread pool", "Ba tệp parse treo chiếm hết 2 worker và chặn người dùng kế tiếp (future.cancel không dừng thread đang chạy).",
            "Người dùng hợp lệ sau đó bị timeout.",
            "Thay thread pool mới mỗi khi parse timeout.",
            "Người dùng hợp lệ được xử lý ngay (0,14 giây). Hạn chế: thread treo vẫn chạy nền."),
    "A08": ("Injection qua tên tệp", "Tên tệp bắt đầu bằng =, +, -, @ (CSV formula injection) và <img onerror> (XSS).",
            "4/4 ô CSV xuất ra nguy hiểm; HTML đã được escape.",
            "csv_safe(): thêm dấu ' trước ô bắt đầu bằng ký tự công thức.",
            "0 ô nguy hiểm; XSS đã được escape sẵn bằng html.escape."),
    "A09": ("Chuỗi cung ứng – thay file mô hình", "Lật 1 byte trong cotmix_uci_har.pt rồi nạp.",
            "Model bị chỉnh sửa vẫn được nạp.",
            "check_integrity trước torch.jit.load; load_model(path) từ chối khi SHA-256 lệch.",
            "Model bị thay bị chặn."),
    "A09b": ("Chuỗi cung ứng – độ cứng của Docker image", "Kiểm tra user chạy và biến môi trường chứa secret.", "Image chạy uid 1000 (không phải root), không lộ secret.",
            "Dockerfile đã có sẵn user không phải root; không thêm secret vào image.", "PASS."),
    "A10": ("Lạm dụng API Gradio trực tiếp", "Đọc file server qua /file=, path traversal, gọi on_upload với đường dẫn file server, upload 60 MB, payload sai.",
            "Gradio đã chặn: /file= trả 403, upload 60 MB trả 413, không rò rỉ nội dung file.", "Giữ cấu hình hiện tại (max_file_size, allowed_paths mặc định).", "Server vẫn sống sau payload sai."),
    "A11": ("DDoS – flood request đồng thời", "300 GET + 390 request API suy luận từ 130 luồng; người dùng hợp lệ (IP khác) thử lại trong lúc bị flood.",
            "Hàng đợi vô hạn: 390/390 request được xếp hàng, không có cơ chế chặn tải thừa.",
            "demo.queue(max_size=64, default_concurrency_limit=2) kèm giới hạn tốc độ theo IP: tải thừa bị từ chối nhanh.",
            "HTTP flood 300/300 thành công; API flood 60 xử lý / 296 bị chặn; người dùng hợp lệ được phục vụ sau 3 lần thử (3,4 giây). DDoS phân tán thật cần thêm proxy/CDN."),
}

CSS = """
@page{size:A4;margin:18mm 16mm}
body{font-family:'Segoe UI',Arial,sans-serif;font-size:11pt;line-height:1.45;color:#0f172a}
h1{font-size:26pt;margin:0 0 6px}h2{font-size:16pt;border-bottom:2px solid #1d6fe8;padding-bottom:4px;margin-top:26px;page-break-after:avoid}
h3{font-size:12.5pt;margin:16px 0 4px;page-break-after:avoid}
table{border-collapse:collapse;width:100%;font-size:9.5pt;margin:8px 0}th,td{border:1px solid #cbd5e1;padding:5px 7px;vertical-align:top;text-align:left}
th{background:#e8f1fe}code{font-size:8.5pt;color:#92400e}
.b{display:inline-block;padding:1px 8px;border-radius:10px;font-weight:700;font-size:9pt}.ok{background:#dcfce7;color:#166534}.bad{background:#fee2e2;color:#991b1b}.na{background:#e2e8f0}
figure{margin:8px 0;page-break-inside:avoid}figure img{border:1px solid #cbd5e1}figcaption{font-size:9pt;color:#475569;text-align:center}
.cover{text-align:center;margin-top:90px}.sub{color:#475569;font-size:13pt}.case{page-break-inside:avoid;margin-bottom:18px}
.box{background:#f1f5f9;border-left:4px solid #1d6fe8;padding:8px 12px;margin:8px 0;page-break-inside:avoid}
.pb{page-break-before:always}ul{margin:4px 0 4px 18px}
"""


def table_summary(ids, desc):
    rows = ""
    for i in ids:
        r = AFTER.get(i) or BEFORE.get(i)
        if not r:
            continue
        rows += f"<tr><td><b>{i}</b></td><td>{html.escape(r['title'])}</td><td>{html.escape(r['kind'])}</td><td>{badge(BEFORE.get(i))}</td><td>{badge(AFTER.get(i))}</td></tr>"
    return f"<table><tr><th>ID</th><th>Nội dung</th><th>Loại</th><th>Trước vá</th><th>Sau vá</th></tr>{rows}</table>"


def build():
    func_ids = [f"F{n:02d}" for n in range(1, 11)]
    atk_ids = ["A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "A09b", "A10", "A11"]
    n_before_fail = sum(1 for r in BEFORE.values() if r["outcome"] == "failed")
    n_after_pass = sum(1 for r in AFTER.values() if r["outcome"] == "passed")
    h = [f"<style>{CSS}</style>"]
    h.append(f"""<div class="cover"><div class="sub">BÁO CÁO KIỂM THỬ VÀ TẤN CÔNG HỆ THỐNG AI</div>
    <h1>PhonePose – Nhận diện tư thế từ cảm biến<br>(CoTMix + UCI-HAR)</h1>
    <p class="sub">10 test case kiểm thử (Automation · AI · Mock, cả API và System)<br>và 11 loại tấn công kèm biện pháp phòng thủ</p>
    <p style="margin-top:60px">Họ tên / MSSV: Dương Minh Đức - MSV 2351260646........................................<br>Ngày: {date.today():%d/%m/%Y}</p></div>""")

    h.append(f"""<h2 class="pb">1. Tổng quan hệ thống và phương pháp</h2>
    <p><b>Hệ thống:</b> ứng dụng Gradio (<code>app.py</code>) nạp mô hình TorchScript <code>cotmix_uci_har.pt</code>, nhận cửa sổ tín hiệu 9 kênh × 128 mốc (CSV/TXT/JSON/NPY hoặc dữ liệu mẫu) và phân loại 6 tư thế: đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm. Hệ thống được đóng gói bằng Docker và kiểm thử CI/CD qua GitHub Actions.</p>
    <p><b>Phương pháp:</b> toàn bộ test viết bằng <code>pytest</code>, chạy trên máy cục bộ và trên Docker image dựng từ Dockerfile của repo. Mỗi test tấn công khẳng định hành vi an toàn: <b>FAIL</b> nghĩa là còn lỗ hổng, <b>PASS</b> nghĩa là phòng thủ hoạt động. Mỗi test chạy hai lần: <i>trước khi vá</i> (ghi nhận lỗ hổng) và <i>sau khi vá</i> (xác nhận phòng thủ). Kết quả ghi ra <code>evidence/results_before.json</code>, <code>results_after.json</code> và <code>TEST_LOG.md</code>; ảnh chụp bằng Playwright.</p>
    <div class="box"><b>Kết quả tổng:</b> trước khi vá <b>{n_before_fail}</b>/{len(BEFORE)} test FAIL; sau khi vá <b>{n_after_pass}</b>/{len(AFTER)} test PASS.</div>
    <p>Lệnh chạy lại: <code>pytest tests/ -v</code> (cần Docker Desktop); <code>python tools/make_log.py</code>; <code>python tools/capture_evidence.py</code>.</p>""")

    h.append('<h2 class="pb">2. Mười test case kiểm thử chức năng</h2>')
    h.append("<p>Gồm Automation (F01–F04), AI test (F05–F07) và Mock test (F08–F10); mỗi nhóm kiểm thử cả tầng API (gọi hàm/endpoint) và System (giao diện, container).</p>")
    h.append(table_summary(func_ids, FUNC))
    for i in func_ids:
        r = AFTER.get(i) or BEFORE.get(i)
        if not r:
            continue
        what, expect = FUNC[i]
        h.append(f"""<div class="case"><h3>{i} – {html.escape(r['title'])}</h3>
        <p><b>Loại:</b> {html.escape(r['kind'])}<br><b>Cách thực hiện:</b> {html.escape(what)}<br><b>Kết quả:</b> {html.escape(expect)}<br>
        <b>Trước vá:</b> {badge(BEFORE.get(i))} &nbsp; <b>Sau vá:</b> {badge(AFTER.get(i))}</p><p>{metrics(AFTER.get(i))}</p></div>""")
    h.append(img("ui_02_ket_qua_phan_loai.png", "Hình 1. Giao diện sau khi chọn dữ liệu mẫu và nhấn 'Phân loại tư thế' (F03)", "85%"))
    h.append(img("ui_03_tep_qua_10MB_bi_tu_choi.png", "Hình 2. Tệp 11 MB bị từ chối (F04)", "70%"))
    h.append(img("ui_08_lich_su.png", "Hình 3. Tab Lịch sử phân loại (F03)", "70%"))

    h.append('<h2 class="pb">3. Mười một loại tấn công và biện pháp phòng thủ</h2>')
    h.append("<p>Các tấn công chỉ nhắm vào server do chính test khởi động trên 127.0.0.1 và container cục bộ. A09b là phép kiểm tra phụ của A09 trên Docker image, nên có 12 dòng cho 11 loại tấn công.</p>")
    h.append(table_summary(atk_ids, ATK))
    for i in atk_ids:
        name, how, before_s, defense, after_s = ATK[i]
        h.append(f"""<div class="case"><h3>{i} – {html.escape(name)}</h3>
        <p><b>Cách tấn công:</b> {html.escape(how)}<br><b>Hiện trạng trước khi vá:</b> {html.escape(before_s)}<br>
        <b>Phòng thủ:</b> {html.escape(defense)}<br><b>Sau khi vá:</b> {html.escape(after_s)}</p>
        {img(f"case_{i}.png", f"Kết quả test {i}: trước và sau khi vá")}</div>""")
    h.append(img("ui_05_A02_nhieu_trang_bi_tu_choi.png", "Hình 4. A02 – tệp nhiễu trắng bị từ chối với thông báo rõ ràng", "75%"))
    h.append(img("ui_07_A01_canh_bao_mau_doi_khang.png", "Hình 5. A01 – cảnh báo khi dự đoán thay đổi sau làm mượt (mẫu đối kháng FGSM)", "75%"))

    h.append('<h2 class="pb">4. Nhật ký chạy pytest</h2>')
    h.append(img("pytest_before.png", "Hình 6. pytest trước khi vá lỗ hổng"))
    h.append(img("pytest_after.png", "Hình 7. pytest sau khi vá lỗ hổng"))

    h.append("""<h2>5. Hạn chế và kết luận</h2><ul>
    <li><b>A01:</b> phòng thủ làm mượt chỉ phát hiện khoảng 32% mẫu FGSM; cần adversarial training để cải thiện thật sự.</li>
    <li><b>A03:</b> quét backdoor sát ngưỡng (0,286/0,30): chưa thể loại trừ hoàn toàn độ nhạy với trigger biên độ lớn.</li>
    <li><b>A07:</b> luồng parse bị treo vẫn chạy nền; giải pháp triệt để là parse bằng process con có thể kill.</li>
    <li><b>A04/A11:</b> giới hạn theo IP và hàng đợi chỉ là lớp trong ứng dụng; chống DDoS phân tán cần reverse proxy/CDN.</li>
    <li>F03 và A06 ghi FAIL ở lần chạy trước vá một phần do lỗi của chính script test (Playwright <code>networkidle</code>, kỳ vọng sai với tệp một dòng dài), đã sửa trước lần chạy sau vá.</li>
    <li>Bộ mẫu kiểm thử chức năng chỉ có 24 mẫu; kết luận về độ chính xác theo lớp có độ tin cậy thống kê hạn chế.</li></ul>
    <p><b>Kết luận:</b> hệ thống có 8/11 loại tấn công khai thác được trước khi vá; sau khi vá, toàn bộ 22 test đều đạt, kèm các hạn chế nêu trên.</p>""")
    return "\n".join(h)


def main():
    from playwright.sync_api import sync_playwright
    page_html = f"<html><head><meta charset='utf-8'></head><body>{build()}</body></html>"
    tmp = EV / "_report.html"
    tmp.write_text(page_html, encoding="utf-8")
    with sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception:  # chưa chạy `playwright install chromium` → dùng Edge/Chrome có sẵn trên máy
            try:
                b = pw.chromium.launch(channel="msedge")
            except Exception:
                b = pw.chromium.launch(channel="chrome")
        p = b.new_page()
        p.goto(tmp.as_uri())
        p.pdf(path=str(OUT), format="A4", print_background=True, margin={"top": "16mm", "bottom": "16mm", "left": "14mm", "right": "14mm"},
              display_header_footer=True, footer_template="<div style='font-size:8px;width:100%;text-align:center'><span class='pageNumber'></span>/<span class='totalPages'></span></div>", header_template="<div></div>")
        b.close()
    tmp.unlink()
    print("OK", OUT, round(OUT.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
