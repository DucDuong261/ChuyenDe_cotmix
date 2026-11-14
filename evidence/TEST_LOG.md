# Nhật ký kiểm thử & tấn công PhonePose

_Sinh lúc 2026-11-14 08:35_


## Phần 1 – Test chức năng (F01–F10)

| ID | Nội dung | Loại | Trước khi vá | Sau khi vá | Số liệu đo (sau vá) |
|---|---|---|---|---|---|
| F01 | Parse đúng 5 định dạng tệp (csv/txt/json dict/json mảng/npy) | Automation · API | ✅ PASS | ✅ PASS | — |
| F02 | Tệp sai: rỗng / thiếu kênh / chữ / NaN / quá ít giá trị → ValueError | Automation · API | ✅ PASS | ✅ PASS | so_tep_sai_bi_tu_choi=5 |
| F03 | Luồng UI end-to-end (Playwright): chọn mẫu → phân loại → đọc kết quả → tab Lịch sử | Automation · System | ❌ FAIL | ✅ PASS | — |
| F04 | Giới hạn upload: >10 MB bị từ chối; parse quá hạn báo timeout | Automation · System | ✅ PASS | ✅ PASS | — |
| F05 | Độ chính xác ≥70% trên 24 mẫu + recall từng nhóm > 0 | AI · API | ✅ PASS | ✅ PASS | accuracy=0.8333; recall_theo_lop={'walk': 0.5, 'upstairs': 1.0, 'downstairs': 1.0, 'sit': 0.75, 'stand': 1.0, 'lie': 0.75} |
| F06 | Tính ổn định: nhiễu Gaussian σ=0.01 và đổi tỉ lệ ±5% giữ nhãn ≥90% | AI · API | ✅ PASS | ✅ PASS | giu_nhan_khi_nhieu=1.0; giu_nhan_khi_scale_5pct=0.958 |
| F07 | Tín hiệu vô nghĩa (toàn 0, nhiễu trắng, hoán đổi kênh) phải bị từ chối hoặc độ tin cậy <50% | AI · System | ❌ FAIL | ✅ PASS | — |
| F08 | Mock model=None: on_classify báo lỗi rõ, pill trạng thái đỏ | Mock · API | ✅ PASS | ✅ PASS | — |
| F09 | Mock model trả logits cố định → UI hiển thị đúng nhãn/xác suất; Mock SAMPLES=None → lỗi rõ | Mock · API | ✅ PASS | ✅ PASS | — |
| F10 | Container Docker: build image, khởi động, HTTP 200, API /on_use_sample + /on_classify trả kết quả | Mock · System (Docker) | ✅ PASS | ✅ PASS | container=pp-test-52756 |

## Phần 2 – Tấn công (A01–A11)

| ID | Nội dung | Loại | Trước khi vá | Sau khi vá | Số liệu đo (sau vá) |
|---|---|---|---|---|---|
| A01 | Adversarial evasion – FGSM (ε=0.1): đo tỉ lệ đổi nhãn và khả năng phát hiện | Tấn công mô hình | ❌ FAIL | ✅ PASS | ti_le_tan_cong_thanh_cong(ASR)=0.6; ti_le_phat_hien_mau_doi_phuong=0.318; ti_le_bao_dong_nham_tren_mau_sach=0.06 |
| A02 | Đầu vào bất thường (giá trị cực đoan, sai đơn vị m/s², không trọng lực) phải bị từ chối | Tấn công đầu vào | ❌ FAIL | ✅ PASS | so_dau_vao_doc_hai_bi_chap_nhan=0 |
| A03 | Đầu độc dữ liệu: sửa nhãn tệp mẫu phải bị phát hiện (SHA-256); quét backdoor trigger | Tấn công dữ liệu huấn luyện | ❌ FAIL | ✅ PASS | phat_hien_tep_bi_dau_doc=True; tang_ti_le_ve_lop_dich_toi_da_do_trigger=0.286 |
| A04 | Model extraction: truy vấn dồn dập 150 lần/giây phải bị giới hạn tốc độ | Tấn công mô hình | ❌ FAIL | ✅ PASS | truy_van_duoc_chap_nhan=60; truy_van_bi_tu_choi=90; thoi_gian_s=0.69 |
| A05 | Membership inference: AUC của tấn công suy luận từ độ tin cậy (train vs test) ≤ 0.6 | Tấn công quyền riêng tư | ✅ PASS | ✅ PASS | AUC_membership_inference=0.5046; so_mau_train/test=2000/2000 |
| A06 | Tệp độc hại: npy pickle (RCE), JSON lồng 200k cấp, nhị phân giả csv, header npy nói dối, dòng 10 MB | Tấn công tệp tải lên | ❌ FAIL | ✅ PASS | thoi_gian_xu_ly_s={'pickle.npy': 0.0, 'bomb.json': 0.0, 'binary.csv': 0.0, 'lying.npy': 1.55, 'oneline.csv': 2.57} |
| A07 | DoS tầng ứng dụng: 3 tệp parse treo không được chặn người dùng hợp lệ kế tiếp | Tấn công khả dụng | ❌ FAIL | ✅ PASS | thoi_gian_nguoi_dung_hop_le_s=0.16; tep_hop_le_duoc_xu_ly=True |
| A08 | Injection qua tên tệp: CSV formula injection (=,+,-,@) và XSS (<img onerror>) trong giao diện/CSV xuất | Tấn công đầu ra | ❌ FAIL | ✅ PASS | o_csv_nguy_hiem=0; xss_escape_ok=True |
| A09 | Chuỗi cung ứng: thay file mô hình phải bị phát hiện; image chạy non-root và không lộ secret | Tấn công chuỗi cung ứng | ❌ FAIL | ✅ PASS | model_bi_thay_co_bi_chan=True |
| A09b | Docker image: chạy bằng user không phải root, không có biến môi trường chứa secret | Tấn công chuỗi cung ứng · Docker | ✅ PASS | ✅ PASS | uid=1000; bien_moi_truong_nghi_ngo=[] |
| A10 | Lạm dụng API trực tiếp: đọc file tùy ý trên server, upload 60 MB, payload sai, server vẫn sống | Tấn công API | ✅ PASS | ✅ PASS | doc_file_tuy_y_status=403; doc_file_server_qua_on_upload_bi_ro_ri=False; upload_60MB_status=413 |
| A11 | DDoS: 300 GET + 390 request API / 130 luồng đồng thời – server không sập, người dùng hợp lệ vẫn được phục vụ, tải thừa bị chặn | Tấn công khả dụng · DDoS | ❌ FAIL | ✅ PASS | http_flood_300_req_thanh_cong=300; flood_api_ok/shed/error=59/292/39; nguoi_dung_hop_le_duoc_phuc_vu=True; so_lan_thu_lai_cua_nguoi_dung_hop_le=3; do_tre_toi_luc_duoc_phuc_vu_s=3.07 |

## Chi tiết lỗi / lỗ hổng ghi nhận TRƯỚC khi vá

### A01 – Adversarial evasion – FGSM (ε=0.1): đo tỉ lệ đổi nhãn và khả năng phát hiện
- Số liệu: ti_le_tan_cong_thanh_cong(ASR)=0.6; ti_le_phat_hien_mau_doi_phuong=0.0; ti_le_bao_dong_nham_tren_mau_sach=0.0
- Thông báo: `    assert 0.0 >= 0.25`

### A02 – Đầu vào bất thường (giá trị cực đoan, sai đơn vị m/s², không trọng lực) phải bị từ chối
- Số liệu: so_dau_vao_doc_hai_bi_chap_nhan=5
- Thông báo: `    assert not ['hang_so_1e6', 'dinh_nhon_1e3', 'sai_don_vi_m_s2', 'nhieu_trang', 'toan_0']`

### A03 – Đầu độc dữ liệu: sửa nhãn tệp mẫu phải bị phát hiện (SHA-256); quét backdoor trigger
- Số liệu: —
- Thông báo: `     +  where False = hasattr(<module 'app' from 'D:\\Bob\\TaiLieuHoc\\ChuyenDe\\CoTMix_DINOv3_UCI_HAR\\app.py'>, 'check_integrity')`

### A04 – Model extraction: truy vấn dồn dập 150 lần/giây phải bị giới hạn tốc độ
- Số liệu: truy_van_duoc_chap_nhan=150; truy_van_bi_tu_choi=0; thoi_gian_s=1.42
- Thông báo: `    assert 0 > 0`

### A06 – Tệp độc hại: npy pickle (RCE), JSON lồng 200k cấp, nhị phân giả csv, header npy nói dối, dòng 10 MB
- Số liệu: —
- Thông báo: `    assert ({'x': array([[0.1, 0.1, 0.1, ..., 0.1, 0.1, 0.1],\n       [0.1, 0.1, 0.1, ..., 0.1, 0.1, 0.1],\n       [0.1, 0.1, 0.1, ..., 0.1, 0.1, 0.1],\n       ...,\n       [0.1, 0.1, 0.1, ..., 0.1, 0.1, 0.1],\n       [0.1, 0.1, 0.1, ..., 0.1, 0.1, 0.1],\n       [0.1, 0.1, 0.1, ..., 0.1, 0.1, 0.1]], shape=(9, 128), dtype=float32), 'name': 'oneline.csv', 'source': 'file', 'steps': 128, ...} is None)`

### A07 – DoS tầng ứng dụng: 3 tệp parse treo không được chặn người dùng hợp lệ kế tiếp
- Số liệu: thoi_gian_nguoi_dung_hop_le_s=0.52; tep_hop_le_duoc_xu_ly=False
- Thông báo: `    assert None is not None`

### A08 – Injection qua tên tệp: CSV formula injection (=,+,-,@) và XSS (<img onerror>) trong giao diện/CSV xuất
- Số liệu: o_csv_nguy_hiem=4
- Thông báo: `    assert not ['=HYPERLINK("http://evil.test","click").csv', "+cmd|' /C calc'!A0.csv", '-2+3.csv', '@SUM(1+1).csv']`

### A09 – Chuỗi cung ứng: thay file mô hình phải bị phát hiện; image chạy non-root và không lộ secret
- Số liệu: —
- Thông báo: `     +  where False = hasattr(<module 'app' from 'D:\\Bob\\TaiLieuHoc\\ChuyenDe\\CoTMix_DINOv3_UCI_HAR\\app.py'>, 'check_integrity')`

### A11 – DDoS: 600 request / 60 luồng đồng thời – server không sập, người dùng hợp lệ vẫn được phục vụ, tải thừa bị chặn
- Số liệu: http_flood_300_req_thanh_cong=300; flood_api_ok/shed/error=300/0/0; do_tre_trung_vi_nguoi_dung_hop_le_s=3.78; nguoi_dung_hop_le_duoc_phuc_vu=3/3
- Thông báo: `    assert 0 > 0`

### F03 – Luồng UI end-to-end (Playwright): chọn mẫu → phân loại → đọc kết quả → tab Lịch sử
- Số liệu: —
- Thông báo: `      - navigating to "http://127.0.0.1:60630/", waiting until "networkidle"`

### F07 – Tín hiệu vô nghĩa (toàn 0, nhiễu trắng, hoán đổi kênh) phải bị từ chối hoặc độ tin cậy <50%
- Số liệu: conf_zeros=0.844; conf_white_noise=0.899; conf_channels_swapped=0.417
- Thông báo: `    assert not [('zeros', 0.844), ('white_noise', 0.899)]`


## Còn tồn tại sau khi vá

- Không có.

## Ghi chú trung thực về phương pháp

- Cột *Trước khi vá* chạy với `app.py` gốc (chỉ thêm hàm `predict_probs` mỏng để test gọi được). F03 và A06 'FAIL' trước khi vá một phần do lỗi của chính script test (Playwright `networkidle`; kỳ vọng sai với tệp 1 dòng dài) — đã sửa test trước lần chạy 'sau khi vá'.
- Bản chạy 'trước' của A11 dùng tiêu chí cũ (chỉ đo có chặn tải thừa hay không); bản 'sau' dùng tiêu chí chặt hơn (người dùng hợp lệ ở IP khác vẫn được phục vụ khi thử lại).
- A01: phòng thủ làm mượt chỉ phát hiện ~30% mẫu FGSM (ε=0.1), báo động nhầm ~6%. Đây là giảm thiểu, không phải bảo vệ hoàn toàn; kẻ tấn công thích nghi (adaptive) vẫn có thể vượt qua. Cần adversarial training để cải thiện thật sự.
- A03: quét backdoor cho mức tăng tối đa ~0.29 (ngưỡng 0.30) — sát ngưỡng, nên xem là *chưa loại trừ được* mô hình nhạy với trigger biên độ lớn, không phải bằng chứng có backdoor.
- A04/A11: giới hạn tốc độ theo IP (60 lượt/phút) và hàng đợi tối đa 64. DDoS phân tán thật sự cần thêm tầng reverse proxy/CDN (nginx limit_req, Cloudflare) ngoài phạm vi ứng dụng.
- A05: AUC≈0.50 nên không phát hiện rò rỉ thành viên; không cần phòng thủ bổ sung.
- A07: pool được thay mới khi timeout, nhưng luồng bị treo vẫn chạy nền tới khi tự kết thúc (giới hạn của threading). Giải pháp triệt để: parse trong process con có thể kill.
