FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Cài thư viện vào hệ thống, không dùng --user: khi chạy trên Vercel
# Python không thấy ~/.local (ModuleNotFoundError: gradio). Ứng dụng vẫn chạy bằng user thường (USER ở dưới).
# PyTorch CPU cài trước (layer nặng nhất, cache lại nếu không thay đổi)
RUN pip install torch --extra-index-url https://download.pytorch.org/whl/cpu

# Chỉ cài thư viện cần cho app.py (không kéo transformers/wandb/sklearn của phần huấn luyện)
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

USER user
ENV HOME=/home/user

# Chỉ copy những gì app.py dùng: mã nguồn, mô hình TorchScript và dữ liệu mẫu
COPY --chown=user app.py cotmix_uci_har.pt integrity.json ./
COPY --chown=user phone/ ./phone/
COPY --chown=user web/phone.html web/phone_summary.html ./web/
COPY --chown=user CoTMix/samples/ ./samples/

EXPOSE 7860
ENV GRADIO_SERVER_NAME="0.0.0.0" \
    PORT=7860 \
    REQUIRE_INTEGRITY=1

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 7860)}/phone/login', timeout=4)"

CMD ["python", "app.py"]
