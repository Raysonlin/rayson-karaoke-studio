// Vocal separation worker: MDX-Net (UVR Inst HQ 3) via onnxruntime-web.
// Input: stereo 44.1 kHz Float32Arrays. Output: instrumental stereo.
import * as ort from '../vendor/ort.webgpu.min.mjs';
import { makeFFT } from './fft.js';

const N_FFT = 6144, HOP = 1024, DIM_F = 3072, DIM_T = 256;
const COMP = 1.022;
const CHUNK = HOP * (DIM_T - 1);
const TRIM = N_FFT / 2;
const GEN = CHUNK - 2 * TRIM;
const NB = N_FFT / 2 + 1;

const fft = makeFFT(N_FFT);
const WIN = new Float64Array(N_FFT);
for (let i = 0; i < N_FFT; i++) WIN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT);

// window-square overlap sum for the iSTFT (identical for every chunk)
const OLA_LEN = N_FFT + HOP * (DIM_T - 1);
const WSUM = new Float64Array(OLA_LEN);
for (let t = 0; t < DIM_T; t++) for (let i = 0; i < N_FFT; i++) WSUM[t * HOP + i] += WIN[i] * WIN[i];

let session = null;
let backend = '';
let timing = null;

const bufR = new Float64Array(N_FFT), bufI = new Float64Array(N_FFT);
const outR = new Float64Array(N_FFT), outI = new Float64Array(N_FFT);

function reflectIndex(i, n) {
  if (i < 0) return -i;
  if (i >= n) return 2 * (n - 1) - i;
  return i;
}

// Stereo STFT of a CHUNK-long window -> model input [1,4,DIM_F,DIM_T]
function stftStereo(L, R, off, input) {
  const plane = DIM_F * DIM_T;
  for (let t = 0; t < DIM_T; t++) {
    const s0 = t * HOP - N_FFT / 2;
    for (let i = 0; i < N_FFT; i++) {
      const j = off + reflectIndex(s0 + i, CHUNK);
      bufR[i] = L[j] * WIN[i];
      bufI[i] = R[j] * WIN[i];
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
  for (let n = 0; n < count; n++) {
    const j = p + TRIM + n;
    const w = Math.max(WSUM[j], 1e-8);
    dstL[dstOff + n] = (olaL[j] / w) * COMP;
    dstR[dstOff + n] = (olaR[j] / w) * COMP;
  }
}

async function init({ model, wasmBinary, wasmPaths, preferGPU, threads }) {
  if (wasmBinary) ort.env.wasm.wasmBinary = wasmBinary;
  if (wasmPaths) ort.env.wasm.wasmPaths = wasmPaths;
  ort.env.wasm.numThreads = threads || 1;
  const tries = [];
  if (preferGPU && typeof navigator !== 'undefined' && navigator.gpu) {
    try { if (await navigator.gpu.requestAdapter()) tries.push('webgpu'); } catch (e) { /* no adapter */ }
  }
  tries.push('wasm');
  let lastErr;
  console.log('tries', tries.join(','), 'threads', ort.env.wasm.numThreads);
  for (const ep of tries) {
    try {
      session = await ort.InferenceSession.create(new Uint8Array(model), {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
      });
      backend = ep;
      // warm-up + sanity check on webgpu (some mobile GPUs produce NaNs)
      if (ep === 'webgpu') {
        const probe = new Float32Array(4 * DIM_F * DIM_T);
        for (let i = 0; i < probe.length; i++) probe[i] = Math.sin(i * 0.37) * 0.1;
        const r = await session.run({ input: new ort.Tensor('float32', probe, [1, 4, DIM_F, DIM_T]) });
        const d = r.output.data;
        for (let i = 0; i < d.length; i += 997) if (!Number.isFinite(d[i])) throw new Error('webgpu NaN');
      }
      return ep;
    } catch (e) {
      lastErr = e;
      session = null;
      console.log('backend failed', ep, e && e.message);
    }
  }
  throw lastErr;
}

async function separate(L, R, onProgress) {
  const n = L.length;
  const pad = GEN - (n % GEN);
  const total = TRIM + n + pad + TRIM;
  const mL = new Float32Array(total), mR = new Float32Array(total);
  mL.set(L, TRIM); mR.set(R, TRIM);
  const instL = new Float32Array(n + pad), instR = new Float32Array(n + pad);
  const input = new Float32Array(4 * DIM_F * DIM_T);
  const chunks = (n + pad) / GEN;
  const t0 = performance.now();
  for (let c = 0; c < chunks; c++) {
    const off = c * GEN;
    const ta = performance.now();
    stftStereo(mL, mR, off, input);
    const tb = performance.now();
    const res = await session.run({ input: new ort.Tensor('float32', input, [1, 4, DIM_F, DIM_T]) });
    const tc = performance.now();
    istftStereo(res.output.data, instL, instR, off, GEN);
    timing = [tb - ta, tc - tb, performance.now() - tc];
    if (res.output.dispose) res.output.dispose();
    onProgress((c + 1) / chunks, (performance.now() - t0) / 1000, timing);
  }
  return [instL.subarray(0, n).slice(), instR.subarray(0, n).slice()];
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.cmd === 'init') {
      const ep = await init(msg);
      self.postMessage({ type: 'ready', backend: ep });
    } else if (msg.cmd === 'run') {
      const [iL, iR] = await separate(msg.L, msg.R, (p, secs, timing) =>
        self.postMessage({ type: 'progress', p, secs, timing }));
      self.postMessage({ type: 'done', L: iL, R: iR }, [iL.buffer, iR.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: 'error', message: String((e && e.message) || e) });
  }
};
