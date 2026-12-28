"""Ghi tín hiệu cảm biến bằng điện thoại cho PhonePose.

dsp.py     xử lý tín hiệu giống UCI-HAR (hàm thuần, có unit test)
store.py   lưu bản ghi (chỉ thêm, không ghi đè) và tính accuracy, macro-F1, ma trận nhầm lẫn
server.py  trang /phone, API và lớp mật khẩu
tunnel.py  đường hầm HTTPS (cloudflared hoặc Gradio share) và mã QR
"""
