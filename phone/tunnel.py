"""Kết nối HTTPS cho điện thoại (đường hầm hoặc cùng Wi-Fi) và mã QR. Không tự tải phần mềm: chỉ dùng cloudflared nếu máy đã cài."""
import atexit
import datetime
import glob
import io
import ipaddress
import os
import queue
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import qrcode
import qrcode.image.svg

URL_RE = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # bỏ i, l, o, 0, 1 cho dễ gõ


def new_password(n=10):
    return "".join(secrets.choice(ALPHABET) for _ in range(n))


def find_cloudflared():
    found = shutil.which("cloudflared")
    if found:
        return found
    for pattern in (r"%ProgramFiles(x86)%\cloudflared\cloudflared.exe", r"%ProgramFiles%\cloudflared\cloudflared.exe",
                    r"%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe",
                    r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Cloudflare.cloudflared*\cloudflared*.exe"):
        hits = glob.glob(os.path.expandvars(pattern))
        if hits:
            return hits[0]
    return None


def start_cloudflared(exe, port, timeout=40):
    """Mở quick tunnel, trả URL công khai. Tiến trình con tự tắt khi chương trình thoát."""
    proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    atexit.register(proc.terminate)
    lines, tail = queue.Queue(), []

    def pump():  # đọc hết stderr để cloudflared không bị nghẽn ống
        for line in proc.stderr:
            lines.put(line)
        lines.put(None)
    threading.Thread(target=pump, daemon=True).start()

    end = time.time() + timeout
    while time.time() < end:
        try:
            line = lines.get(timeout=1)
        except queue.Empty:
            continue
        if line is None:
            break
        tail.append(line.strip())
        m = URL_RE.search(line)
        if m:
            return m.group(0)
    proc.terminate()
    raise RuntimeError("cloudflared không mở được đường hầm:\n" + "\n".join(tail[-5:]))


def lan_ip():
    """IP riêng của máy trong mạng nội bộ. Đặt PHONEPOSE_LAN_IP nếu máy có nhiều card mạng và chọn sai."""
    if os.environ.get("PHONEPOSE_LAN_IP"):
        return os.environ["PHONEPOSE_LAN_IP"]
    for probe in ("192.168.255.254", "10.255.255.254", "172.31.255.254", "8.8.8.8"):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:  # UDP connect chỉ tra bảng định tuyến, không gửi gói
            try:
                s.connect((probe, 9))
                ip = s.getsockname()[0]
            except OSError:
                continue
        if ipaddress.ip_address(ip).is_private and not ip.startswith("127."):
            return ip
    raise RuntimeError("Không tìm thấy địa chỉ mạng nội bộ. Kiểm tra Wi-Fi.")


def self_signed_cert(ip, folder=None):
    """Chứng chỉ tự ký cho HTTPS trong mạng nội bộ, dùng lại tới khi hết hạn. Trả (cert, key, dấu vân tay SHA-256)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    folder = Path(folder or Path(tempfile.gettempdir()) / "phonepose_tls")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    cert_path, key_path = folder / f"{ip}.crt", folder / f"{ip}.key"
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes()) if cert_path.exists() and key_path.exists() else None
    if cert is None or cert.not_valid_after_utc < now + datetime.timedelta(days=1):
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "PhonePose LAN")])
        names = [x509.IPAddress(ipaddress.ip_address(ip)), x509.IPAddress(ipaddress.ip_address("127.0.0.1")), x509.DNSName("localhost")]
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(hours=1))
                .not_valid_after(now + datetime.timedelta(days=30))
                .add_extension(x509.SubjectAlternativeName(names), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(key, hashes.SHA256()))
        with open(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path), cert.fingerprint(hashes.SHA256()).hex(":").upper()


def reachable(base, cafile=None, timeout=30):
    """Mở thật trang đăng nhập qua địa chỉ sẽ đưa cho điện thoại. Đường hầm có thể báo mở rồi chết ngay."""
    ctx = ssl.create_default_context(cafile=cafile)
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/phone/login", timeout=8, context=ctx) as r:
                if r.status == 200 and "PhonePose" in r.read().decode("utf-8", "replace"):
                    return True
        except OSError:
            pass
        time.sleep(1.5)
    return False


def qr_ascii(url):
    q = qrcode.QRCode(border=2)
    q.add_data(url)
    buf = io.StringIO()
    q.print_ascii(out=buf, invert=True)
    return buf.getvalue()


def qr_svg(url):
    if not url:
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" role="img" aria-label="Chưa mở đường hầm">'
                '<rect x="1" y="1" width="238" height="238" rx="14" fill="#F6F9FE" stroke="#C9D7EC" stroke-width="2" stroke-dasharray="7 6"/>'
                '<g font-family="Be Vietnam Pro,Segoe UI,sans-serif" font-size="15" text-anchor="middle" fill="#4A5F7E">'
                '<text x="120" y="115">Chưa mở kết nối</text><text x="120" y="138">cho điện thoại</text></g></svg>')
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathFillImage, border=3)
    return img.to_string(encoding="unicode")
