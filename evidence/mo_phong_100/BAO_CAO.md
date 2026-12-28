# Chạy mô hình trên 100 mẫu mô phỏng từ UCI-HAR

## Đọc trước

- Đây là dữ liệu MÔ PHỎNG, biến đổi từ các cửa sổ của UCI-HAR. Đây không phải bản ghi từ điện thoại thật.
- Kết quả không phải bằng chứng mới, độc lập về độ chính xác trên điện thoại thật.
- Trọng số giữ nguyên. Không huấn luyện, không chỉnh tham số.
- Mỗi cửa sổ đi qua `app.predict_probs`, gồm cả kiểm tra an toàn. Cửa sổ bị từ chối được tính là sai.

## Dữ liệu và mô hình

- Tệp mẫu: `uci_har_simulated_100.npz`, SHA-256 `c38e765048a99ca67e25d10da3d4910f7701c587b3517b3e3b1501de543d1fec`
- 100 mẫu, 20 người, lấy từ 100 cửa sổ gốc khác nhau. Seed: 2026.
- Người đã loại khi tạo mẫu: 2, 6, 7, 9, 11, 12, 13, 16, 18, 23.
- Mô hình: `cotmix_uci_har.pt`, SHA-256 `981e0c19520e26ff15679dd04cecad36c64ecd87a972b7ccdce3dc1d1c40739c`, khớp `integrity.json`.

## Kết quả chung

| Chỉ số | Mô phỏng | Cửa sổ gốc |
| --- | --- | --- |
| Đúng / tổng | 88/100 | 87/100 |
| Accuracy | 88.0% | 87.0% |
| Khoảng Wilson 95% | 80.2% đến 93.0% | 79.0% đến 92.2% |
| Macro-F1 | 0.8780 | 0.8675 |
| Bị kiểm tra an toàn từ chối | 0 | 0 |
| Bị gắn cờ đáng ngờ | 2 | 3 |
| Trong đó dự đoán sai | 0 | 0 |

Khoảng Wilson coi các mẫu là độc lập. Nhiều mẫu ở đây đến từ cùng một người nên sai số thật có thể lớn hơn.

So với cửa sổ gốc, dự đoán thay đổi ở 5/100 mẫu: 2 đúng thành sai, 3 sai thành đúng, 0 sai sang kiểu sai khác.
Mẫu mô phỏng được tạo từ chính cửa sổ gốc nên hai cột không độc lập với nhau.

## Từng lớp

| Lớp | Mô phỏng: đúng / tổng | Mô phỏng: recall | Mô phỏng: F1 | Cửa sổ gốc: đúng / tổng | Cửa sổ gốc: recall | Cửa sổ gốc: F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Đi bộ | 14/17 | 82.4% | 0.9032 | 15/17 | 88.2% | 0.9091 |
| Đi lên cầu thang | 17/17 | 100.0% | 0.9189 | 17/17 | 100.0% | 0.9444 |
| Đi xuống cầu thang | 17/17 | 100.0% | 1.0000 | 16/17 | 94.1% | 0.9697 |
| Ngồi | 13/17 | 76.5% | 0.7429 | 13/17 | 76.5% | 0.7222 |
| Đứng | 11/16 | 68.8% | 0.7333 | 10/16 | 62.5% | 0.6897 |
| Nằm | 16/16 | 100.0% | 0.9697 | 16/16 | 100.0% | 0.9697 |

## Lớp yếu

Các lớp có recall thấp hơn accuracy chung (88.0%) trên mẫu mô phỏng, yếu nhất trước:

- **Đứng**: recall 68.8% (11/16). Sai: 5 thành Ngồi.
- **Ngồi**: recall 76.5% (13/17). Sai: 3 thành Đứng, 1 thành Nằm.
- **Đi bộ**: recall 82.4% (14/17). Sai: 3 thành Đi lên cầu thang.

## Ma trận nhầm lẫn

Hàng là nhãn thật, cột là dự đoán.

### Mô phỏng

| Nhãn thật | Đi bộ | Đi lên cầu thang | Đi xuống cầu thang | Ngồi | Đứng | Nằm | Bị từ chối |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Đi bộ | 14 | 3 | 0 | 0 | 0 | 0 | 0 |
| Đi lên cầu thang | 0 | 17 | 0 | 0 | 0 | 0 | 0 |
| Đi xuống cầu thang | 0 | 0 | 17 | 0 | 0 | 0 | 0 |
| Ngồi | 0 | 0 | 0 | 13 | 3 | 1 | 0 |
| Đứng | 0 | 0 | 0 | 5 | 11 | 0 | 0 |
| Nằm | 0 | 0 | 0 | 0 | 0 | 16 | 0 |

### Cửa sổ gốc

| Nhãn thật | Đi bộ | Đi lên cầu thang | Đi xuống cầu thang | Ngồi | Đứng | Nằm | Bị từ chối |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Đi bộ | 15 | 2 | 0 | 0 | 0 | 0 | 0 |
| Đi lên cầu thang | 0 | 17 | 0 | 0 | 0 | 0 | 0 |
| Đi xuống cầu thang | 1 | 0 | 16 | 0 | 0 | 0 | 0 |
| Ngồi | 0 | 0 | 0 | 13 | 3 | 1 | 0 |
| Đứng | 0 | 0 | 0 | 6 | 10 | 0 | 0 |
| Nằm | 0 | 0 | 0 | 0 | 0 | 16 | 0 |

## Theo người

Mỗi người có ít mẫu nên con số từng người dao động mạnh.

| Người | Mô phỏng: đúng / tổng | Mô phỏng: accuracy | Cửa sổ gốc: đúng / tổng | Cửa sổ gốc: accuracy |
| --- | --- | --- | --- | --- |
| 1 | 5/5 | 100.0% | 5/5 | 100.0% |
| 3 | 5/5 | 100.0% | 5/5 | 100.0% |
| 4 | 5/5 | 100.0% | 4/5 | 80.0% |
| 5 | 5/5 | 100.0% | 5/5 | 100.0% |
| 8 | 4/5 | 80.0% | 4/5 | 80.0% |
| 10 | 3/5 | 60.0% | 2/5 | 40.0% |
| 14 | 3/5 | 60.0% | 3/5 | 60.0% |
| 15 | 5/5 | 100.0% | 5/5 | 100.0% |
| 17 | 5/5 | 100.0% | 5/5 | 100.0% |
| 19 | 4/5 | 80.0% | 4/5 | 80.0% |
| 20 | 4/5 | 80.0% | 5/5 | 100.0% |
| 21 | 4/5 | 80.0% | 4/5 | 80.0% |
| 22 | 5/5 | 100.0% | 5/5 | 100.0% |
| 24 | 5/5 | 100.0% | 4/5 | 80.0% |
| 25 | 5/5 | 100.0% | 5/5 | 100.0% |
| 26 | 4/5 | 80.0% | 5/5 | 100.0% |
| 27 | 5/5 | 100.0% | 5/5 | 100.0% |
| 28 | 4/5 | 80.0% | 4/5 | 80.0% |
| 29 | 4/5 | 80.0% | 4/5 | 80.0% |
| 30 | 4/5 | 80.0% | 4/5 | 80.0% |

Kết quả từng mẫu nằm trong `du_doan.csv`. Chạy lại: `python tools/danh_gia_mo_phong.py`.
