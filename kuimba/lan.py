"""Helpers for letting phones on the same Wi-Fi join as microphones.

Browsers only give a page microphone access in a secure context, so phones
connect over HTTPS using a self-signed certificate made here (each phone shows
a one-time warning). The laptop itself uses plain http://localhost, which
browsers already treat as secure.
"""

import ipaddress
import secrets
import shutil
import socket
import ssl
import subprocess

from . import config

CERT_DIR = config.LIBRARY_DIR / "certs"


def lan_ip():
    """The address other devices on the network reach this machine at."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(ip):
    """Return (cert, key) paths for a self-signed cert valid for ip, making one if needed."""
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert, key, made_for = CERT_DIR / "cert.pem", CERT_DIR / "key.pem", CERT_DIR / "ip.txt"
    if cert.exists() and key.exists() and made_for.exists() and made_for.read_text().strip() == ip:
        return cert, key
    if not shutil.which("openssl"):
        raise RuntimeError("openssl is needed to create the HTTPS certificate for phones")
    ipaddress.ip_address(ip)  # validate before it goes into the openssl command
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
         "-keyout", str(key), "-out", str(cert), "-subj", "/CN=Karaoke Kuimba",
         "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost"],
        check=True, capture_output=True)
    key.chmod(0o600)
    made_for.write_text(ip)
    return cert, key


def ssl_context(ip):
    cert, key = ensure_cert(ip)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


def new_join_key():
    return secrets.token_urlsafe(9)


def qr_svg(text):
    import qrcode
    import qrcode.image.svg

    img = qrcode.make(text, image_factory=qrcode.image.svg.SvgPathFillImage, box_size=10, border=2)
    return img.to_string(encoding="unicode")
