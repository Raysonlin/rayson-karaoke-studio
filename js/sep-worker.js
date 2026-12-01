// Vocal separation worker: MDX-Net (UVR Inst HQ 3) via onnxruntime-web.
// Input: stereo 44.1 kHz Float32Arrays. Output: instrumental stereo.
import * as ort from '../vendor/ort.webgpu.min.mjs';
import { makeFFT } from './fft.js';

const N_FFT = 6144, HOP = 1024, DIM_F = 3072;
const COMP = 1.022;
const TRIM = N_FFT / 2;

const fft = makeFFT(N_FFT);
const WIN = new Float64Array(N_FFT);
for (let i = 0; i < N_FFT; i++) WIN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT);

// Segment length (frames per model run). The model accepts any length; phones use
// shorter segments so each run needs far less memory. Same quality (tested).
let DIM_T, CHUNK, GEN, OLA_LEN, WSUM;
function setSegment(t) {
  DIM_T = t;
  CHUNK = HOP * (DIM_T - 1);
  GEN = CHUNK - 2 * TRIM;
  OLA_LEN = N_FFT + HOP * (DIM_T - 1);
  WSUM = new Float64Array(OLA_LEN);
  for (let k = 0; k < DIM_T; k++) for (let i = 0; i < N_FFT; i++) WSUM[k * HOP + i] += WIN[i] * WIN[i];
}
setSegment(256);

let session = null;
let backend = '';
let gpuF16 = false;
let comp = 1.022;
const MODEL_CACHE = 'rayson-model-v1';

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
        // conj(A) + i conj(B)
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
  const buf = new Uint8Array(total || 70e6);
  const reader = res.body.getReader();
  let got = 0, out = buf;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) { const nb = new Uint8Array((got + value.length) * 1.5); nb.set(out.subarray(0, got)); out = nb; }
    out.set(value, got); got += value.length;
    if (total) self.postMessage({ type: 'download', p: got / total, label });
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

async function init({ wasmPaths, mode, threads, models, segment }) {
  setSegment(segment || 256);
  try { // drop models from older app versions
    const c = await caches.open(MODEL_CACHE);
    for (const r of await c.keys()) if (!Object.values(models).includes(r.url)) await c.delete(r);
  } catch (e) { /* ignore */ }
  if (mode === 'quick') { backend = 'quick'; comp = 1; return 'quick'; }
  comp = COMP;
  if (wasmPaths) ort.env.wasm.wasmPaths = wasmPaths;
  ort.env.wasm.numThreads = threads || 1;
  // plan: list of [executionProvider, modelUrl]
  const plan = [];
  const wantGPU = mode === 'auto' || mode === 'gpu16' || mode === 'gpu32';
  if (wantGPU) {
    let ad = null;
    try { ad = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) : null; } catch (e) { /* none */ }
    if (ad) {
      gpuF16 = ad.features.has('shader-f16');
      // without shader-f16 the half-precision model would silently run on the CPU
      if (mode === 'gpu16') plan.push(['webgpu', models.gpu, true]);
      else if (mode === 'gpu32') plan.push(['webgpu', models.cpu, false]);
      else plan.push(['webgpu', gpuF16 ? models.gpu : models.cpu, gpuF16]);
    } else {
      self.postMessage({ type: 'note', text: navigator.gpu ? '這個瀏覽器找不到可用的 GPU' : '這個瀏覽器不支援 WebGPU' });
      if (mode !== 'auto') throw new Error(navigator.gpu ? '這個瀏覽器找不到可用的 GPU' : '這個瀏覽器不支援 WebGPU（GPU 加速）');
    }
  }
  if (mode === 'auto' || mode === 'cpu' || mode === 'cpu1') plan.push(['wasm', models.cpu, false]);
  let lastErr;
  for (const [ep, url, f16] of plan) {
    try {
      self.postMessage({ type: 'stage', stage: 'try', backend: ep });
      session = await tryCreate(ep, url);
      self.postMessage({ type: 'info', f16 });
      backend = ep;
      if (ep === 'webgpu') { // warm-up + sanity check (some mobile GPUs produce NaNs)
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

// Quick mode: classic centre-channel extraction in the STFT domain (no AI).
// Removes what sits in the middle of the stereo image in the vocal range.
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
      // subtract the centred component (half of the sum) from each channel
      const cr = 0.5 * sr * m, ci = 0.5 * si * m;
      out[i] = lr - cr; out[plane + i] = li - ci; out[2 * plane + i] = rr - cr; out[3 * plane + i] = ri - ci;
    }
  }
}

async function separate(L, R, onProgress) {
  const n = L.length;
  const pad = GEN - (n % GEN);
  const instL = new Float32Array(n), instR = new Float32Array(n);
  const input = new Float32Array(4 * DIM_F * DIM_T);
  const quickOut = backend === 'quick' ? new Float32Array(input.length) : null;
  const chunks = (n + pad) / GEN;
  const t0 = performance.now();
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
    onProgress((c + 1) / chunks, (performance.now() - t0) / 1000);
  }
  return [instL, instR];
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.cmd === 'init') {
      const ep = await init(msg);
      self.postMessage({ type: 'ready', backend: ep });
    } else if (msg.cmd === 'run') {
      const [iL, iR] = await separate(msg.L, msg.R, (p, secs) =>
        self.postMessage({ type: 'progress', p, secs }));
      self.postMessage({ type: 'done', L: iL, R: iR }, [iL.buffer, iR.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: 'error', message: String((e && e.message) || e) });
  }
};
