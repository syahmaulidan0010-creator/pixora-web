"""Website Pixora + Pixora AI Assistant. Jalankan: python app.py"""
import json, os, shutil, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import mesin

FOLDER = Path(__file__).parent
BERKAS = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
          "/latar-ai.js": ("latar-ai.js", "text/javascript"),
          "/alat-ai.js": ("alat-ai.js", "text/javascript")}
MODEL = {"/model/" + n: FOLDER / "model" / n for n in ("isnet-u8.onnx", "upscale-x4.onnx",
         "whisper-encoder.onnx", "whisper-decoder.onnx", "whisper-tokens.txt")}
ADMIN = "Kamu bisa tanya admin lewat Instagram @slan_pixora atau WhatsApp 085182135965."

MAKS_PESAN = 500        # karakter pesan pengunjung
MAKS_RIWAYAT = 5        # pesan sebelumnya; ditambah pesan baru = 6
MAKS_BALASAN = 2000     # karakter balasan asisten di riwayat
MAKS_BADAN = 40_000     # byte per permintaan
PER_MENIT = 30
# Di balik proxy hosting, IP asli ada di header. Render mengisi variabel RENDER sendiri.
PERCAYA_PROXY = bool(os.getenv("RENDER") or os.getenv("TRUST_PROXY"))

def satukan_model():
    """Model besar disimpan dalam beberapa bagian; satukan sekali saat server dinyalakan."""
    utuh = FOLDER / "model" / "isnet-u8.onnx"
    bagian = sorted(utuh.parent.glob("isnet-u8.onnx.bagian-*"))
    if bagian and not utuh.exists():
        sementara = utuh.with_suffix(".tmp")
        sementara.write_bytes(b"".join(b.read_bytes() for b in bagian))
        sementara.replace(utuh)

def balas(percakapan):
    return {"jawaban": mesin.jawab(percakapan)[:MAKS_BALASAN], "sumber": "mesin"}

def susun(data):
    """Validasi isi permintaan. Mengembalikan percakapan atau melempar ValueError."""
    if not isinstance(data, dict) or not isinstance(data.get("pesan"), str):
        raise ValueError("Pesan tidak valid.")
    pesan = data["pesan"].strip()
    if not pesan:
        raise ValueError("Pesannya masih kosong.")
    if len(pesan) > MAKS_PESAN:
        raise ValueError(f"Pesan terlalu panjang, maksimal {MAKS_PESAN} karakter.")
    lama = data.get("riwayat", [])
    if not isinstance(lama, list) or len(lama) > MAKS_RIWAYAT:
        raise ValueError("Riwayat tidak valid.")
    hasil = []
    for p in lama:
        if not isinstance(p, dict) or p.get("peran") not in ("user", "asisten") or not isinstance(p.get("teks"), str):
            raise ValueError("Riwayat tidak valid.")
        teks = p["teks"].strip()
        if not teks or len(teks) > (MAKS_PESAN if p["peran"] == "user" else MAKS_BALASAN):
            raise ValueError("Riwayat tidak valid.")
        if hasil or p["peran"] == "user":   # percakapan harus diawali pengguna
            hasil.append({"peran": p["peran"], "teks": teks})
    return hasil + [{"peran": "user", "teks": pesan}]

kunci_data = threading.Lock()
riwayat_ip = {}

def terlalu_cepat(ip):
    with kunci_data:
        kini = time.time()
        if len(riwayat_ip) > 5000:
            for lama in [k for k, v in riwayat_ip.items() if kini - v[-1] > 60]:
                del riwayat_ip[lama]
        waktu = [t for t in riwayat_ip.get(ip, []) if kini - t < 60]
        lewat = len(waktu) >= PER_MENIT
        if not lewat:
            waktu.append(kini)
        riwayat_ip[ip] = waktu
        return lewat

class Server(BaseHTTPRequestHandler):
    timeout = 30

    def kirim(self, kode, isi, jenis="application/json"):
        badan = isi if isinstance(isi, bytes) else json.dumps(isi).encode()
        self.send_response(kode)
        self.send_header("Content-Type", jenis + "; charset=utf-8")
        self.send_header("Content-Length", str(len(badan)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(badan)

    def ip_pengunjung(self):
        if PERCAYA_PROXY:
            # CF-Connecting-IP diisi Cloudflare (di depan Render) sehingga tidak bisa dipalsukan.
            ip = self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For", "").split(",")[0]
            if ip.strip():
                return ip.strip()[:64]
        return self.client_address[0]

    def kirim_model(self, berkas, isi=True):
        if not berkas.exists():
            return self.kirim(404, {"error": "model belum ada"})
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(berkas.stat().st_size))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        if isi:
            with berkas.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)

    def do_HEAD(self):
        berkas = MODEL.get(self.path.split("?")[0])
        if berkas:
            return self.kirim_model(berkas, isi=False)
        self.send_response(404)
        self.end_headers()

    def do_GET(self):
        jalur = self.path.split("?")[0]
        if jalur in MODEL:
            return self.kirim_model(MODEL[jalur])
        berkas = BERKAS.get(jalur)
        if berkas:
            return self.kirim(200, (FOLDER / berkas[0]).read_bytes(), berkas[1])
        self.kirim(404, {"error": "tidak ada"})

    def do_POST(self):
        if self.path != "/api/chat":
            return self.kirim(404, {"error": "tidak ada"})
        if terlalu_cepat(self.ip_pengunjung()):
            return self.kirim(429, {"error": "Terlalu cepat. Tunggu sekitar satu menit, ya."})
        try:
            panjang = int(self.headers.get("Content-Length", 0))
            if not 0 < panjang <= MAKS_BADAN:
                return self.kirim(413 if panjang > MAKS_BADAN else 400, {"error": "Ukuran pesan tidak valid."})
            try:
                data = json.loads(self.rfile.read(panjang))
            except (ValueError, RecursionError):
                raise ValueError("Pesan tidak valid.")
            percakapan = susun(data)
        except ValueError as e:
            return self.kirim(400, {"error": str(e)})
        try:
            self.kirim(200, balas(percakapan))
        except Exception as e:
            print(f"Galat: {type(e).__name__}: {e}")
            self.kirim(500, {"error": "Maaf, server sedang bermasalah. " + ADMIN})

if __name__ == "__main__":
    satukan_model()
    port = int(os.getenv("PORT", "8000"))
    print(f"Buka http://localhost:{port}")
    ThreadingHTTPServer(("0.0.0.0", port), Server).serve_forever()
