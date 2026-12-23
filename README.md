# Website Pixora

Jalankan: `python app.py` lalu buka http://localhost:8000 (Python 3.8+, tanpa pustaka tambahan).

## Pixora AI Assistant (mesin sendiri, tanpa API key)
`mesin.py` menjawab dari `pengetahuan.md`: koreksi salah ketik, singkatan, imbuhan, peringkat BM25,
pertanyaan lanjutan, dua pertanyaan sekaligus, dan bahasa Inggris. Ini pencocokan pengetahuan, bukan model bahasa:
ia tidak mengarang, tetapi hanya bisa menjawab topik yang tertulis.

## Hapus Latar
`latar-ai.js` berjalan di browser pengunjung; foto tidak diunggah.

- AI: `model/isnet-u8.onnx` (46 MB, ISNet/DIS, Apache-2.0) disajikan server ini, dijalankan onnxruntime-web 1.30.0 dari cdn.jsdelivr.net,
  lalu tepinya dirapikan (guided filter dan pembersihan warna).
- AI detail (eksperimen, belum diuji): BiRefNet-lite (MIT) dari huggingface.co, butuh WebGPU.
- Latar polos: berbasis warna.

Perhatikan kuota bandwidth hosting: tiap pengunjung baru yang memakai AI mengunduh sekitar 46 MB.

## AI Upscaler, Teks otomatis, Smart Cut
- Upscaler: `model/upscale-x4.onnx` (4,9 MB, Real-ESRGAN, BSD-3).
- Teks otomatis: Whisper (MIT). Jalankan sekali `python ambil_model.py` (tiny, 103 MB) atau `python ambil_model.py base` (160 MB, lebih akurat).
- Smart Cut: analisis suara, gerak, dan ketajaman di browser; tanpa model.

`model/isnet-u8.onnx.bagian-*` disatukan otomatis oleh app.py (juga agar tiap berkas di bawah batas unggah GitHub lewat browser).

## Online
Unggah seluruh folder (termasuk `model/`) ke hosting Python (Render, Railway, VPS). Build command: `python ambil_model.py`. Start command: `python app.py`.
