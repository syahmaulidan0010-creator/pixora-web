// AI Upscaler (Real-ESRGAN) dan Teks otomatis (Whisper), berjalan di perangkat pengunjung (Web Worker).
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
let ort, idKini;
const sesi = {};
const kabar = m => self.postMessage({ id: idKini, ...m });

async function unduh(nama) {
  const url = '/model/' + nama;
  let simpanan = null, ada = null;
  const cek = await fetch(url, { method: 'HEAD' });
  if (!cek.ok) throw new Error('MODEL_BELUM_ADA');
  const total = +cek.headers.get('Content-Length') || 0, kunci = url + '?v=' + total;
  try { simpanan = await caches.open('pixora-model-v1'); ada = await simpanan.match(kunci); } catch {}
  if (ada) return new Uint8Array(await ada.arrayBuffer());
  const r = await fetch(url);
  if (!r.ok) throw new Error('Model tidak bisa diunduh: ' + r.status);
  const baca = r.body.getReader(), potong = [];
  let n = 0;
  for (;;) {
    const { done, value } = await baca.read();
    if (done) break;
    potong.push(value); n += value.length;
    if (total) kabar({ tahap: `Mengunduh model… ${Math.round(n / total * 100)}%`, maju: n / total });
  }
  const isi = new Uint8Array(await new Blob(potong).arrayBuffer());
  try { await simpanan?.put(kunci, new Response(isi)); } catch {}
  return isi;
}

async function buka(nama) {
  if (!ort) { ort = await import(ORT + 'ort.wasm.min.mjs'); ort.env.wasm.wasmPaths = ORT; }
  return sesi[nama] ??= await ort.InferenceSession.create(await unduh(nama), { executionProviders: ['wasm'] });
}

// ---------- AI Upscaler: diproses per petak agar hemat memori ----------
async function perbesar({ piksel, lebar: w, tinggi: h }) {
  const s = await buka('upscale-x4.onnx'), PETAK = 128, TEPI = 10, ISI = PETAK - 2 * TEPI;
  const hasil = new Uint8ClampedArray(w * h * 64), kolom = Math.ceil(w / ISI), baris = Math.ceil(h / ISI);
  for (let j = 0; j < baris; j++) for (let i = 0; i < kolom; i++) {
    const x0 = i * ISI, y0 = j * ISI, bw = Math.min(ISI, w - x0), bh = Math.min(ISI, h - y0);
    const x = new Float32Array(3 * PETAK * PETAK);
    for (let y = 0; y < PETAK; y++) for (let k = 0; k < PETAK; k++) {
      const p = (Math.min(h - 1, Math.max(0, y0 - TEPI + y)) * w + Math.min(w - 1, Math.max(0, x0 - TEPI + k))) * 4;
      for (let c = 0; c < 3; c++) x[c * PETAK * PETAK + y * PETAK + k] = piksel[p + c] / 255;
    }
    const o = (await s.run({ x: new ort.Tensor('float32', x, [1, 3, PETAK, PETAK]) })).y.data, L = PETAK * 4;
    for (let y = 0; y < bh * 4; y++) for (let k = 0; k < bw * 4; k++) {
      const q = (y + TEPI * 4) * L + k + TEPI * 4, p = ((y0 * 4 + y) * w * 4 + x0 * 4 + k) * 4;
      for (let c = 0; c < 3; c++) hasil[p + c] = o[c * L * L + q] * 255;
      hasil[p + 3] = piksel[((y0 + (y >> 2)) * w + x0 + (k >> 2)) * 4 + 3];
    }
    const n = j * kolom + i + 1;
    kabar({ tahap: `Memperbesar petak ${n} dari ${kolom * baris}…`, maju: n / (kolom * baris) });
  }
  self.postMessage({ id: idKini, gambar: hasil, lebar: w * 4, tinggi: h * 4 }, [hasil.buffer]);
}

// ---------- Teks otomatis ----------
const HOP = 160, NFFT = 400, BINGKAI = 3000;
let filterMel, kos, sin, jendela, kamus;

function siapkanMel() {
  if (filterMel) return;
  const keMel = f => f < 1000 ? f * 3 / 200 : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27);
  const keHz = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp((m - 15) * Math.log(6.4) / 27);
  const titik = Array.from({ length: 82 }, (_, i) => keHz(keMel(8000) * i / 81));
  filterMel = Array.from({ length: 80 }, (_, m) => {
    const [a, b, c] = [titik[m], titik[m + 1], titik[m + 2]], f = [];
    for (let k = 0; k <= 200; k++) { const hz = k * 40, v = Math.max(0, Math.min((hz - a) / (b - a), (c - hz) / (c - b))); if (v) f.push([k, v * 2 / (c - a)]); }
    return f;
  });
  jendela = Float32Array.from({ length: NFFT }, (_, n) => .5 - .5 * Math.cos(2 * Math.PI * n / NFFT));
  kos = Float32Array.from({ length: NFFT }, (_, n) => Math.cos(2 * Math.PI * n / NFFT));
  sin = Float32Array.from({ length: NFFT }, (_, n) => Math.sin(2 * Math.PI * n / NFFT));
}

function mel(audio) {
  const isi = new Float32Array(BINGKAI * HOP); isi.set(audio.subarray(0, isi.length));
  const x = i => isi[i < 0 ? -i : i >= isi.length ? 2 * isi.length - 2 - i : i];
  const hasil = new Float32Array(80 * BINGKAI), daya = new Float64Array(201), w = new Float32Array(NFFT);
  const batas = Math.min(BINGKAI, Math.ceil((audio.length + NFFT) / HOP));
  hasil.fill(-10);
  for (let t = 0; t < batas; t++) {
    for (let n = 0; n < NFFT; n++) w[n] = x(t * HOP - NFFT / 2 + n) * jendela[n];
    for (let k = 0; k <= 200; k++) {
      let re = 0, im = 0;
      for (let n = 0, f = 0; n < NFFT; n++) { re += w[n] * kos[f]; im -= w[n] * sin[f]; f += k; if (f >= NFFT) f -= NFFT; }
      daya[k] = re * re + im * im;
    }
    for (let m = 0; m < 80; m++) { let v = 0; for (const [k, b] of filterMel[m]) v += daya[k] * b; hasil[m * BINGKAI + t] = Math.log10(Math.max(v, 1e-10)); }
  }
  let maks = -Infinity;
  for (const v of hasil) if (v > maks) maks = v;
  for (let i = 0; i < hasil.length; i++) hasil[i] = (Math.max(hasil[i], maks - 8) + 4) / 4;
  return hasil;
}

// Potong di bagian paling hening, tiap potongan 2 sampai 8 detik; bagian yang sunyi dilewati.
function potong(a) {
  const L = 800, energi = [];
  for (let i = 0; i < a.length; i += L) { let s = 0, n = Math.min(L, a.length - i); for (let j = 0; j < n; j++) s += a[i + j] ** 2; energi.push(Math.sqrt(s / n)); }
  const urut = [...energi].sort((x, y) => x - y), ambang = Math.max(.004, urut[Math.floor(urut.length * .9)] * .08), bagian = [];
  let i = 0;
  while (i < energi.length) {
    if (energi[i] < ambang) { i++; continue; }
    const awal = Math.max(0, i - 2);
    let akhir = Math.min(energi.length, awal + 160), diam = 0;
    for (let j = awal + 1; j < akhir; j++) { diam = energi[j] < ambang ? diam + 1 : 0; if (diam >= 7 && j - awal > 40) { akhir = j - 3; break; } }
    if (akhir === awal + 160 && akhir < energi.length) { let t = akhir - 1; for (let j = awal + 80; j < akhir; j++) if (energi[j] < energi[t]) t = j; akhir = t + 1; }
    bagian.push([awal * L, Math.min(a.length, akhir * L)]);
    i = Math.max(akhir, i + 1);
  }
  return bagian;
}

async function teks({ audio, bahasa }) {
  const enc = await buka('whisper-encoder.onnx'), dec = await buka('whisper-decoder.onnx');
  kamus ??= new TextDecoder().decode(await unduh('whisper-tokens.txt')).trim().split('\n').map(b => { try { return Uint8Array.from(atob(b.split(' ')[0]), c => c.charCodeAt(0)); } catch { return new Uint8Array(0); } });
  siapkanMel();
  const bagian = potong(audio), baris = [], nol = () => new ort.Tensor('float32', new Float32Array(4 * 448 * dec_dim), [4, 1, 448, dec_dim]);
  let dec_dim = 0;
  for (let n = 0; n < bagian.length; n++) {
    kabar({ tahap: `Mendengarkan bagian ${n + 1} dari ${bagian.length}…`, maju: n / bagian.length });
    const [a, b] = bagian[n];
    const e = await enc.run({ mel: new ort.Tensor('float32', mel(audio.subarray(a, b)), [1, 80, BINGKAI]) });
    dec_dim = e.n_layer_cross_k.dims[3];
    let k = nol(), v = nol(), masuk = [50258, bahasa === 'en' ? 50259 : 50275, 50359, 50363], posisi = 0;
    const keluar = [];
    while (keluar.length < 120) {
      const o = await dec.run({ tokens: new ort.Tensor('int64', BigInt64Array.from(masuk, BigInt), [1, masuk.length]), in_n_layer_self_k_cache: k, in_n_layer_self_v_cache: v,
        n_layer_cross_k: e.n_layer_cross_k, n_layer_cross_v: e.n_layer_cross_v, offset: new ort.Tensor('int64', BigInt64Array.of(BigInt(posisi)), [1]) });
      k = o.out_n_layer_self_k_cache; v = o.out_n_layer_self_v_cache; posisi += masuk.length;
      const [, T, V] = o.logits.dims, l = o.logits.data.subarray((T - 1) * V, T * V);
      let pilih = 50257;
      for (let i = 0; i < 50257; i++) if (l[i] > l[pilih] && !(keluar.length === 0 && i === 220)) pilih = i;
      if (pilih === 50257) break;
      keluar.push(pilih); masuk = [pilih];
      const m = keluar.length;   // hentikan bila model mengulang-ulang
      if (m >= 12 && [1, 2, 3, 4].some(p => keluar.slice(-p * 3).every((t, i, s) => t === s[i % p]))) break;
    }
    const byte = keluar.flatMap(t => [...kamus[t]]), hasil = new TextDecoder().decode(Uint8Array.from(byte)).trim();
    if (hasil) baris.push({ mulai: a / 16000, selesai: b / 16000, teks: hasil });
  }
  kabar({ baris });
}

self.onmessage = async ({ data }) => {
  idKini = data.id;
  try { await (data.tugas === 'teks' ? teks(data) : perbesar(data)); }
  catch (e) { console.error(e); kabar({ galat: e.message || String(e) }); }
};
