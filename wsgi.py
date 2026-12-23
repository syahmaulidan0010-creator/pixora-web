"""Pintu masuk untuk hosting WSGI (PythonAnywhere). Aturannya sama dengan app.py."""
import json
from wsgiref.util import FileWrapper
import app

app.satukan_model()
STATUS = {200: "200 OK", 400: "400 Bad Request", 404: "404 Not Found", 413: "413 Payload Too Large",
          429: "429 Too Many Requests", 500: "500 Internal Server Error"}

def application(environ, mulai):
    jalur, cara = environ.get("PATH_INFO", "/") or "/", environ["REQUEST_METHOD"]

    def kirim(kode, isi, jenis="application/json", panjang=None):
        if isinstance(isi, dict):
            isi = json.dumps(isi).encode()
        if isinstance(isi, bytes):
            panjang, isi = len(isi), [isi]
        mulai(STATUS[kode], [("Content-Type", jenis + "; charset=utf-8"), ("Content-Length", str(panjang)),
                             ("X-Content-Type-Options", "nosniff")])
        return [] if cara == "HEAD" else isi

    if cara in ("GET", "HEAD"):
        model = app.MODEL.get(jalur)
        if model and model.exists():
            isi = [] if cara == "HEAD" else FileWrapper(model.open("rb"))
            return kirim(200, isi, "application/octet-stream", model.stat().st_size)
        berkas = app.BERKAS.get(jalur)
        if berkas:
            return kirim(200, (app.FOLDER / berkas[0]).read_bytes(), berkas[1])
    if cara != "POST" or jalur != "/api/chat":
        return kirim(404, {"error": "tidak ada"})

    ip = environ.get("HTTP_X_REAL_IP") or environ.get("REMOTE_ADDR", "?")
    if app.terlalu_cepat(ip[:64]):
        return kirim(429, {"error": "Terlalu cepat. Tunggu sekitar satu menit, ya."})
    try:
        panjang = int(environ.get("CONTENT_LENGTH") or 0)
        if not 0 < panjang <= app.MAKS_BADAN:
            return kirim(413 if panjang > app.MAKS_BADAN else 400, {"error": "Ukuran pesan tidak valid."})
        try:
            data = json.loads(environ["wsgi.input"].read(panjang))
        except (ValueError, RecursionError):
            raise ValueError("Pesan tidak valid.")
        percakapan = app.susun(data)
    except ValueError as e:
        return kirim(400, {"error": str(e)})
    try:
        return kirim(200, app.balas(percakapan))
    except Exception as e:
        print(f"Galat: {type(e).__name__}: {e}")
        return kirim(500, {"error": "Maaf, server sedang bermasalah. " + app.ADMIN})
