// Hapus latar di perangkat pengunjung (Web Worker). Foto tidak diunggah.
// Mode "ai": model ISNet (DIS, Apache-2.0) dari server ini + penghalus tepi buatan sendiri.
// Mode "detail" (eksperimen): BiRefNet-lite (MIT) lewat Transformers.js, butuh WebGPU.
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
const UKURAN = 1024, muat = {};

async function unduh(url, id) {
  let simpanan = null;
  try { simpanan = await caches.open('pixora-model-v1'); const ada = await simpanan.match(url); if (ada) return new Uint8Array(await ada.arrayBuffer()); } catch {}
  const r = await fetch(url);
  if (!r.ok) throw new Error('Model tidak bisa diunduh: ' + r.status);
  const total = +r.headers.get('Content-Length') || 0, baca = r.body.getReader(), potong = [];
  let n = 0;
  for (;;) {
    const { done, value } = await baca.read();
    if (done) break;
    potong.push(value); n += value.length;
    if (total) self.postMessage({ id, persen: Math.round(n / total * 100) });
  }
  const isi = new Uint8Array(await new Blob(potong).arrayBuffer());
  try { await simpanan?.put(url, new Response(isi)); } catch {}
  return isi;
}

async function siapkanAI(id) {
  const ort = await import(ORT + 'ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = ORT;
  const sesi = await ort.InferenceSession.create(await unduh('/model/isnet-u8.onnx', id), { executionProviders: ['wasm'] });
  return async (piksel, w, h) => {
    const asal = new OffscreenCanvas(w, h), kecil = new OffscreenCanvas(UKURAN, UKURAN);
    asal.getContext('2d').putImageData(new ImageData(piksel, w, h), 0, 0);
    const k = kecil.getContext('2d', { willReadFrequently: true });
    k.fillStyle = '#fff'; k.fillRect(0, 0, UKURAN, UKURAN);
    k.drawImage(asal, 0, 0, UKURAN, UKURAN);
    const d = k.getImageData(0, 0, UKURAN, UKURAN).data, n = UKURAN * UKURAN, x = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = d[i * 4 + c] / 255 - .5;
    const keluar = await sesi.run({ [sesi.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, UKURAN, UKURAN]) });
    const y = keluar[sesi.outputNames[0]].data;
    let min = Infinity, maks = -Infinity;
    for (let i = 0; i < n; i++) { if (y[i] < min) min = y[i]; if (y[i] > maks) maks = y[i]; }
    const g = k.createImageData(UKURAN, UKURAN);
    for (let i = 0; i < n; i++) { g.data[i * 4] = g.data[i * 4 + 1] = g.data[i * 4 + 2] = 255 * (y[i] - min) / (maks - min || 1); g.data[i * 4 + 3] = 255; }
    k.putImageData(g, 0, 0);
    const besar = asal.getContext('2d', { willReadFrequently: true });
    besar.clearRect(0, 0, w, h); besar.drawImage(kecil, 0, 0, w, h);
    const m = besar.getImageData(0, 0, w, h).data, alfa = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) alfa[i] = m[i * 4];
    return alfa;
  };
}

async function siapkanDetail(id) {
  const gpu = await navigator.gpu?.requestAdapter();
  if (!gpu?.features.has('shader-f16')) throw new Error('TANPA_WEBGPU');
  const { AutoModel, AutoProcessor, RawImage, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
  env.allowLocalModels = false;
  const nama = 'studioludens/birefnet-lite-512';
  const [model, olah] = await Promise.all([
    AutoModel.from_pretrained(nama, { device: 'webgpu', dtype: 'fp16',
      progress_callback: p => p.status === 'progress' && p.file?.endsWith('.onnx') && self.postMessage({ id, persen: Math.round(p.progress) }) }),
    AutoProcessor.from_pretrained(nama),
  ]);
  return async (piksel, w, h) => {
    const gambar = new RawImage(piksel, w, h, 4).rgb();
    const { pixel_values } = await olah(gambar);
    const keluar = Object.values(await model({ input_image: pixel_values }))[0];
    const topeng = await RawImage.fromTensor(keluar[0].sigmoid().mul(255).to('uint8')).resize(w, h);
    return new Uint8Array(topeng.data);
  };
}

// Rata-rata kotak (2r+1) dengan jumlah berjalan; cepat untuk radius berapa pun.
function rata(a, w, h, r) {
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    let s = 0, n = 0;
    for (let x = 0; x < w + r; x++) {
      if (x < w) { s += a[y * w + x]; n++; }
      if (x > 2 * r) { s -= a[y * w + x - 2 * r - 1]; n--; }
      if (x >= r) t[y * w + x - r] = s / n;
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0, n = 0;
    for (let y = 0; y < h + r; y++) {
      if (y < h) { s += t[y * w + x]; n++; }
      if (y > 2 * r) { s -= t[(y - 2 * r - 1) * w + x]; n--; }
      if (y >= r) o[(y - r) * w + x] = s / n;
    }
  }
  return o;
}

// Guided filter (He dkk.): tepi topeng mengikuti tepi foto, hanya di daerah peralihan.
function halusTepi(p, piksel, w, h) {
  const n = w * h, r = Math.max(2, Math.round(Math.max(w, h) / 250)), I = new Float32Array(n), P = new Float32Array(n), II = new Float32Array(n), IP = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    I[i] = (piksel[i * 4] * .299 + piksel[i * 4 + 1] * .587 + piksel[i * 4 + 2] * .114) / 255;
    P[i] = p[i] / 255; II[i] = I[i] * I[i]; IP[i] = I[i] * P[i];
  }
  const mI = rata(I, w, h, r), mP = rata(P, w, h, r), mII = rata(II, w, h, r), mIP = rata(IP, w, h, r), A = new Float32Array(n), B = new Float32Array(n);
  for (let i = 0; i < n; i++) { A[i] = (mIP[i] - mI[i] * mP[i]) / (mII[i] - mI[i] * mI[i] + 1e-3); B[i] = mP[i] - A[i] * mI[i]; }
  const mA = rata(A, w, h, r), mB = rata(B, w, h, r), hasil = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let q = P[i];
    if (mP[i] > .02 && mP[i] < .98) q = mA[i] * I[i] + mB[i];
    const t = Math.min(1, Math.max(0, (q - .06) / .86));
    hasil[i] = 255 * t * t * (3 - 2 * t);
  }
  return hasil;
}

// Kurangi pantulan warna latar lama di piksel tepi yang setengah tembus.
function bersihkanWarna(piksel, alfa, w, h) {
  const n = w * h, r = Math.max(4, Math.round(Math.max(w, h) / 120)), bobot = new Float32Array(n);
  for (let i = 0; i < n; i++) bobot[i] = alfa[i] > 242 ? 1 : 0;
  const mB = rata(bobot, w, h, r), warna = new Uint8ClampedArray(piksel);
  for (let c = 0; c < 3; c++) {
    const v = new Float32Array(n);
    for (let i = 0; i < n; i++) v[i] = piksel[i * 4 + c] * bobot[i];
    const mV = rata(v, w, h, r);
    for (let i = 0; i < n; i++)
      if (alfa[i] > 0 && alfa[i] <= 242 && mB[i] > 1e-4) warna[i * 4 + c] = piksel[i * 4 + c] + (mV[i] / mB[i] - piksel[i * 4 + c]) * (1 - alfa[i] / 255);
  }
  return warna;
}

self.onmessage = async ({ data: { id, mode, piksel, lebar: w, tinggi: h } }) => {
  try {
    muat[mode] ??= (mode === 'detail' ? siapkanDetail : siapkanAI)(id).catch(e => { delete muat[mode]; throw e; });
    const jalan = await muat[mode];
    self.postMessage({ id, proses: true });
    const salin = new Uint8ClampedArray(piksel);
    const alfa = halusTepi(await jalan(salin, w, h), piksel, w, h);
    const warna = bersihkanWarna(piksel, alfa, w, h);
    self.postMessage({ id, alfa, warna }, [alfa.buffer, warna.buffer]);
  } catch (e) {
    console.error(e);
    self.postMessage({ id, galat: e.message || String(e) });
  }
};
