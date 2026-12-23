"""Unduh model Teks otomatis (Whisper) dari GitHub. Pakai: python ambil_model.py [tiny|base]"""
import hashlib, sys, tarfile, tempfile, urllib.request
from pathlib import Path

SHA = {"tiny": "c46116994e539aa165266d96b325252728429c12535eb9d8b6a2b10f129e66b1",   # unduhan 116 MB, model 103 MB
       "base": "911b2083efd7c0dca2ac3b358b75222660dc09fb716d64fbfc417ba6c99ff3de"}   # unduhan 208 MB, model 160 MB, lebih akurat
ukuran = sys.argv[1] if len(sys.argv) > 1 else "tiny"
if ukuran not in SHA:
    sys.exit("Pilih: tiny atau base")
url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-{ukuran}.tar.bz2"
tujuan = Path(__file__).with_name("model")
tujuan.mkdir(exist_ok=True)
print("Mengunduh", url)
with tempfile.TemporaryDirectory() as tmp:
    arsip = Path(tmp) / "w.tar.bz2"
    urllib.request.urlretrieve(url, arsip)
    if hashlib.sha256(arsip.read_bytes()).hexdigest() != SHA[ukuran]:
        sys.exit("Berkas tidak cocok dengan sidik yang diharapkan; dibatalkan.")
    with tarfile.open(arsip) as tar:
        for nama, hasil in (("encoder.int8.onnx", "whisper-encoder.onnx"), ("decoder.int8.onnx", "whisper-decoder.onnx"), ("tokens.txt", "whisper-tokens.txt")):
            isi = tar.extractfile(f"sherpa-onnx-whisper-{ukuran}/{ukuran}-{nama}")
            (tujuan / hasil).write_bytes(isi.read())
print("Selesai. Model", ukuran, "tersimpan di", tujuan)
