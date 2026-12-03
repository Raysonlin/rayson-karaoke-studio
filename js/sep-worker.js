// Vocal separation worker (onnxruntime-web). Input: stereo 44.1 kHz Float32Arrays.
// Output: instrumental stereo. Three model families:
//   mdx      UVR MDX-Net (TFC-TDF). Outputs either the instrumental or the vocals.
//   spleeter Deezer Spleeter 2-stems (U-Net on magnitudes, ratio mask). Very fast.
//   quick    centre-channel extraction in the STFT domain (no AI).
import * as ort from '../vendor/ort.webgpu.min.mjs';
import { makeFFT, makeFFT2 } from './fft.js';

const MODEL_CACHE = 'rayson-model-v1';
let session = null;
let backend = '';
let spec = null; // model spec from the page

// ---------------- MDX-Net ----------------
const N_FFT = 6144, HOP = 1024;
const TRIM = N_FFT / 2;
const fft = makeFFT(N_FFT);
const WIN = new Float64Array(N_FFT);
for (let i = 0; i < N_FFT; i++) WIN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT);

// Segment length (frames per model run). The models accept any length; phones use
// shorter segments so each run needs far less memory. Same quality (tested).
let DIM_F = 3072, DIM_T, CHUNK, GEN, OLA_LEN, WSUM;
let comp = 1;
function setSegment(t) {
  DIM_T = t;
  CHUNK = HOP * (DIM_T - 1);
  GEN = CHUNK - 2 * TRIM;
  OLA_LEN = N_FFT + HOP * (DIM_T - 1);
  WSUM = new Float64Array(OLA_LEN);
  for (let k = 0; k < DIM_T; k++) for (let i = 0; i < N_FFT; i++) WSUM[k * HOP + i] += WIN[i] * WIN[i];
}

const bufR = new Float64Array(N_FFT), bufI = new Float64Array(N_FFT);
const outR = new Float64Array(N_FFT), outI = new Float64Array(N_FFT);

function reflectIndex(i, n) {
  if (i < 0) return -i;
  if (i >= n) return 2 * (n - 1) - i;
  return i;
}

// Stereo STFT of a CHUNK-long window -> model input [1,4,DIM_F,DIM_T]
function stftStereo(L, R, n, off, input) {
  const plane = DIM_F * DIM_T;
  for (let t = 0; t < DIM_T; t++) {
    const s0 = t * HOP - N_FFT / 2;
    for (let i = 0; i < N_FFT; i++) {
      const k = off + reflectIndex(s0 + i, CHUNK) - TRIM; // virtual zero padding
      const inside = k >= 0 && k < n;
      bufR[i] = inside ? L[k] * WIN[i] : 0;
      bufI[i] = inside ? R[k] * WIN[i] : 0;
    }
    fft(bufR, bufI, outR, outI);
    for (let k = 0; k < DIM_F; k++) {
      const nk = (N_FFT - k) % N_FFT;
      const zr = outR[k], zi = outI[k], cr = outR[nk], ci = -outI[nk];
      // L = (Z + conj(Z[-k]))/2 ; R = (Z - conj(Z[-k]))/(2i)
      const idx = k * DIM_T + t;
      input[idx] = (zr + cr) / 2;
      input[plane + idx] = (zi + ci) / 2;
      input[2 * plane + idx] = (zi - ci) / 2;
      input[3 * plane + idx] = -(zr - cr) / 2;
    }
  }
}

// Inverse STFT of model output -> stereo, writes GEN samples into dst at dstOff
function istftStereo(out, dstL, dstR, dstOff, count) {
  const plane = DIM_F * DIM_T;
  const olaL = new Float64Array(OLA_LEN), olaR = new Float64Array(OLA_LEN);
  for (let t = 0; t < DIM_T; t++) {
    bufR.fill(0); bufI.fill(0);
    for (let k = 0; k < DIM_F; k++) {
      const idx = k * DIM_T + t;
      const ar = out[idx], ai = out[plane + idx];
      const br = out[2 * plane + idx], bi = out[3 * plane + idx];
      // Z = A + iB, with Hermitian extension for negative frequencies
      bufR[k] = ar - bi; bufI[k] = ai + br;
      if (k > 0) {
        const nk = N_FFT - k;
        bufR[nk] = ar + bi; bufI[nk] = -ai + br;
      }
    }
    // inverse via conj trick: ifft(x) = conj(fft(conj(x)))/N
    for (let i = 0; i < N_FFT; i++) bufI[i] = -bufI[i];
    fft(bufR, bufI, outR, outI);
    const base = t * HOP;
    for (let i = 0; i < N_FFT; i++) {
      olaL[base + i] += (outR[i] / N_FFT) * WIN[i];
      olaR[base + i] += (-outI[i] / N_FFT) * WIN[i];
    }
  }
  const p = N_FFT / 2;
  for (let n = 0; n < count && dstOff + n < dstL.length; n++) {
    const j = p + TRIM + n;
    const w = Math.max(WSUM[j], 1e-8);
    dstL[dstOff + n] = (olaL[j] / w) * comp;
    dstR[dstOff + n] = (olaR[j] / w) * comp;
  }
}

// Quick mode: classic centre-channel extraction in the STFT domain (no AI).
function quickSeparate(inp, out) {
  const plane = DIM_F * DIM_T;
  const binHz = 44100 / N_FFT;
  out.set(inp);
  for (let k = 0; k < DIM_F; k++) {
    const hz = k * binHz;
    if (hz < 120 || hz > 9000) continue;
    const edge = Math.min(1, (hz - 120) / 80, (9000 - hz) / 1500);
    for (let t = 0; t < DIM_T; t++) {
      const i = k * DIM_T + t;
      const lr = inp[i], li = inp[plane + i], rr = inp[2 * plane + i], ri = inp[3 * plane + i];
      const dr = lr - rr, di = li - ri, sr = lr + rr, si = li + ri;
      const side = Math.sqrt(dr * dr + di * di), mid = Math.sqrt(sr * sr + si * si) + 1e-9;
      let m = 1 - side / mid; if (m < 0) m = 0;
      m = m * m * edge;
      const cr = 0.5 * sr * m, ci = 0.5 * si * m;
      out[i] = lr - cr; out[plane + i] = li - ci; out[2 * plane + i] = rr - cr; out[3 * plane + i] = ri - ci;
    }
  }
}

async function separateMDX(L, R, onProgress) {
  const n = L.length;
  const pad = GEN - (n % GEN);
  const instL = new Float32Array(n), instR = new Float32Array(n);
  const input = new Float32Array(4 * DIM_F * DIM_T);
  const quickOut = backend === 'quick' ? new Float32Array(input.length) : null;
  const chunks = (n + pad) / GEN;
  for (let c = 0; c < chunks; c++) {
    const off = c * GEN;
    stftStereo(L, R, n, off, input);
    if (backend === 'quick') {
      quickSeparate(input, quickOut);
      istftStereo(quickOut, instL, instR, off, GEN);
    } else {
      const res = await session.run({ input: new ort.Tensor('float32', input, [1, 4, DIM_F, DIM_T]) });
      istftStereo(res.output.data, instL, instR, off, GEN);
      if (res.output.dispose) res.output.dispose();
    }
    onProgress((c + 1) / chunks);
  }
  if (spec.out === 'voc' && backend !== 'quick') { // model gave vocals: instrumental = mix - vocals
    for (let i = 0; i < n; i++) { instL[i] = L[i] - instL[i]; instR[i] = R[i] - instR[i]; }
  }
  return [instL, instR];
}

// ---------------- Spleeter ----------------
const SN = 4096, SH = 1024, SF = 1024, SBLK = 512;
let sfft = null, SWIN = null;

async function separateSpleeter(L, R, onProgress) {
  if (!sfft) {
    sfft = makeFFT2(SN);
    SWIN = new Float64Array(SN);
    for (let i = 0; i < SN; i++) SWIN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SN);
  }
  const n = L.length;
  const T = 1 + Math.floor(n / SH);
  const blocks = Math.ceil(T / SBLK);
  const instL = new Float32Array(n), instR = new Float32Array(n);
  const H = SN / 2 + 1;
  // full complex spectra of one block: [frame][bin] for L and R
  const sLr = new Float32Array(SBLK * H), sLi = new Float32Array(SBLK * H);
  const sRr = new Float32Array(SBLK * H), sRi = new Float32Array(SBLK * H);
  const x = new Float32Array(2 * SBLK * SF);
  const re = new Float64Array(SN), im = new Float64Array(SN), oR = new Float64Array(SN), oI = new Float64Array(SN);
  const refl = (i) => { if (i < 0) i = -i; if (i >= n) i = 2 * (n - 1) - i; return i >= 0 && i < n ? i : -1; };
  for (let b = 0; b < blocks; b++) {
    const t0 = b * SBLK, nt = Math.min(SBLK, T - t0);
    x.fill(0);
    for (let f = 0; f < nt; f++) {
      const s0 = (t0 + f) * SH - SN / 2;
      for (let i = 0; i < SN; i++) {
        const k = refl(s0 + i);
        re[i] = k < 0 ? 0 : L[k] * SWIN[i];
        im[i] = k < 0 ? 0 : R[k] * SWIN[i];
      }
      sfft(re, im, oR, oI);
      const base = f * H;
      for (let k = 0; k < H; k++) {
        const nk = (SN - k) % SN;
        const zr = oR[k], zi = oI[k], cr = oR[nk], ci = -oI[nk];
        const lr = (zr + cr) / 2, li = (zi + ci) / 2, rr = (zi - ci) / 2, ri = -(zr - cr) / 2;
        sLr[base + k] = lr; sLi[base + k] = li; sRr[base + k] = rr; sRi[base + k] = ri;
        if (k < SF) {
          x[f * SF + k] = Math.sqrt(lr * lr + li * li);
          x[SBLK * SF + f * SF + k] = Math.sqrt(rr * rr + ri * ri);
        }
      }
    }
    const res = await session.run({ x: new ort.Tensor('float32', x, [2, 1, SBLK, SF]) });
    const v = res.v_y.data, a = res.a_y.data;
    for (let f = 0; f < nt; f++) {
      const base = f * H;
      for (let k = 0; k < H; k++) {
        let mL = 1, mR = 1; // instrumental mask = 1 - vocal mask (vocal mask is 0 above 11 kHz)
        if (k < SF) {
          const iL = f * SF + k, iR = SBLK * SF + iL;
          const vl = v[iL] * v[iL], al = a[iL] * a[iL], vr = v[iR] * v[iR], ar = a[iR] * a[iR];
          mL = 1 - (vl + 5e-11) / (vl + al + 1e-10);
          mR = 1 - (vr + 5e-11) / (vr + ar + 1e-10);
        }
        const lr = sLr[base + k] * mL, li = sLi[base + k] * mL, rr = sRr[base + k] * mR, ri = sRi[base + k] * mR;
        // Z = A + iB (A = left, B = right), Hermitian extension
        re[k] = lr - ri; im[k] = li + rr;
        if (k > 0 && k < SN / 2) { re[SN - k] = lr + ri; im[SN - k] = -li + rr; }
      }
      for (let i = 0; i < SN; i++) im[i] = -im[i];
      sfft(re, im, oR, oI);
      const s0 = (t0 + f) * SH - SN / 2;
      const i0 = Math.max(0, -s0), i1 = Math.min(SN, n - s0);
      for (let i = i0; i < i1; i++) {
        instL[s0 + i] += (oR[i] / SN) * SWIN[i];
        instR[s0 + i] += (-oI[i] / SN) * SWIN[i];
      }
    }
    if (res.v_y.dispose) { res.v_y.dispose(); res.a_y.dispose(); }
    onProgress((b + 1) / blocks);
  }
  // window-square normalisation: 1.5 inside, computed exactly near the ends
  const w2 = (j) => (j >= 0 && j < SN ? SWIN[j] * SWIN[j] : 0);
  const norm = (s) => {
    let w = 0;
    const tA = Math.max(0, Math.ceil((s - SN / 2 + 1) / SH)), tB = Math.min(T - 1, Math.floor((s + SN / 2) / SH));
    for (let t = tA; t <= tB; t++) w += w2(s - t * SH + SN / 2);
    return Math.max(w, 1e-8);
  };
  for (let s = 0; s < n; s++) {
    const w = s < SN || s >= n - SN ? norm(s) : 1.5;
    instL[s] /= w; instR[s] /= w;
  }
  return [instL, instR];
}

// ---------------- model loading ----------------
async function fetchModel(url, label) {
  let cache = null;
  try { cache = await caches.open(MODEL_CACHE); } catch (e) { /* no Cache API */ }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`模型下載失敗（${res.status}）`);
  const total = +res.headers.get('content-length') || 0;
  let out = new Uint8Array(total || 40e6);
  const reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) { const nb = new Uint8Array((got + value.length) * 1.5); nb.set(out.subarray(0, got)); out = nb; }
    out.set(value, got); got += value.length;
    if (total) self.postMessage({ type: 'download', p: Math.min(0.99, got / total), label, mb: spec.mb || Math.round(total / 1e6) });
  }
  const model = got === out.length ? out : out.slice(0, got);
  if (cache) { try { await cache.put(url, new Response(model)); } catch (e) { /* quota */ } }
  return model;
}

async function tryCreate(ep, url) {
  let model = await fetchModel(url, ep);
  self.postMessage({ type: 'stage', stage: 'session', backend: ep });
  const s = await ort.InferenceSession.create(model, {
    executionProviders: [ep],
    graphOptimizationLevel: 'all',
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  model = null;
  return s;
}

// backendPref: 'auto' (GPU then CPU) | 'gpu' | 'cpu' | 'quick'
async function init({ wasmPaths, model, backendPref, threads, segment, keep }) {
  spec = model;
  DIM_F = spec.dimF || 3072;
  setSegment(segment || 256);
  try { // drop models no longer used by the app
    const c = await caches.open(MODEL_CACHE);
    for (const r of await c.keys()) if (!keep.includes(r.url)) await c.delete(r);
  } catch (e) { /* ignore */ }
  if (backendPref === 'quick') { backend = 'quick'; comp = 1; DIM_F = 3072; spec = { kind: 'mdx', out: 'inst' }; return 'quick'; }
  comp = spec.comp || 1;
  if (wasmPaths) ort.env.wasm.wasmPaths = wasmPaths;
  ort.env.wasm.numThreads = threads || 1;
  const plan = []; // [executionProvider, modelUrl, f16]
  if (backendPref === 'auto' || backendPref === 'gpu') {
    let ad = null;
    try { ad = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) : null; } catch (e) { /* none */ }
    if (ad) {
      // without shader-f16 the half-precision model would silently run on the CPU
      const f16 = ad.features.has('shader-f16') && !!spec.gpu;
      plan.push(['webgpu', f16 ? spec.gpu : spec.cpu, f16]);
    } else {
      const why = navigator.gpu ? '這個瀏覽器找不到可用的 GPU' : '這個瀏覽器不支援 WebGPU';
      self.postMessage({ type: 'note', text: why });
      if (backendPref === 'gpu') throw new Error(why);
    }
  }
  if (backendPref !== 'gpu') plan.push(['wasm', spec.cpu, false]);
  let lastErr;
  for (const [ep, url, f16] of plan) {
    try {
      self.postMessage({ type: 'stage', stage: 'try', backend: ep });
      session = await tryCreate(ep, url);
      self.postMessage({ type: 'info', f16 });
      backend = ep;
      if (ep === 'webgpu' && spec.kind === 'mdx') { // warm-up + sanity check (some mobile GPUs produce NaNs)
        const probe = new Float32Array(4 * DIM_F * DIM_T);
        for (let i = 0; i < probe.length; i++) probe[i] = Math.sin(i * 0.37) * 0.1;
        const r = await session.run({ input: new ort.Tensor('float32', probe, [1, 4, DIM_F, DIM_T]) });
        const d = r.output.data;
        for (let i = 0; i < d.length; i += 997) if (!Number.isFinite(d[i])) throw new Error('GPU 計算結果異常');
      }
      return ep;
    } catch (e) {
      lastErr = e;
      if (session && session.release) { try { await session.release(); } catch (x) { /* ignore */ } }
      session = null;
      self.postMessage({ type: 'note', text: `${ep === 'webgpu' ? 'GPU' : 'CPU'} 啟動失敗：${(e && e.message) || e}`.slice(0, 160) });
    }
  }
  throw lastErr;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.cmd === 'init') {
      const ep = await init(msg);
      self.postMessage({ type: 'ready', backend: ep });
    } else if (msg.cmd === 'run') {
      const t0 = performance.now();
      const prog = (p) => self.postMessage({ type: 'progress', p, secs: (performance.now() - t0) / 1000 });
      const [iL, iR] = spec.kind === 'spleeter' && backend !== 'quick'
        ? await separateSpleeter(msg.L, msg.R, prog)
        : await separateMDX(msg.L, msg.R, prog);
      self.postMessage({ type: 'done', L: iL, R: iR }, [iL.buffer, iR.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: 'error', message: String((e && e.message) || e) });
  }
};
