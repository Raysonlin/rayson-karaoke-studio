// Musical key detection: chromagram (pitch-class energy) + key-profile correlation.
// Runs on the main thread in well under a second for a full song.
import { makeFFT2 } from './fft.js';

const N = 8192, HOP = 4096, DEC = 4; // analysis at 44100 / 4 = 11025 Hz
const SR = 44100 / DEC;
const FMIN = 60, FMAX = 2000;

// Krumhansl-Kessler key profiles (C major / C minor)
const MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

const NAMES_MAJ = ['C', 'D♭', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B'];
const NAMES_MIN = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'B♭', 'B'];

export function keyName(tonic, minor) {
  const t = ((tonic % 12) + 12) % 12;
  return minor ? `${NAMES_MIN[t]} 小調` : `${NAMES_MAJ[t]} 大調`;
}
export function keyShort(tonic, minor) {
  const t = ((tonic % 12) + 12) % 12;
  return minor ? `${NAMES_MIN[t]}m` : NAMES_MAJ[t];
}

function corr(a, b) {
  let ma = 0, mb = 0;
  for (let i = 0; i < 12; i++) { ma += a[i]; mb += b[i]; }
  ma /= 12; mb /= 12;
  let n = 0, da = 0, db = 0;
  for (let i = 0; i < 12; i++) { const x = a[i] - ma, y = b[i] - mb; n += x * y; da += x * x; db += y * y; }
  return n / Math.sqrt(da * db || 1);
}

export function chroma(L, R) {
  const fft = makeFFT2(N);
  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);
  // mono + decimate (8-sample average as a simple low-pass)
  const m = Math.floor((L.length - 8) / DEC);
  const x = new Float32Array(Math.max(0, m));
  for (let j = 0; j < m; j++) {
    let s = 0;
    const o = j * DEC;
    for (let k = 0; k < 8; k++) s += L[o + k] + R[o + k];
    x[j] = s / 16;
  }
  // bin -> pitch class
  const k0 = Math.ceil((FMIN * N) / SR), k1 = Math.floor((FMAX * N) / SR);
  const pc = new Int8Array(k1 + 1);
  for (let k = k0; k <= k1; k++) {
    const midi = 69 + 12 * Math.log2(((k * SR) / N) / 440);
    pc[k] = ((Math.round(midi) % 12) + 12) % 12;
  }
  const re = new Float64Array(N), im = new Float64Array(N), oR = new Float64Array(N), oI = new Float64Array(N);
  const mag = new Float64Array(k1 + 2);
  const total = new Float64Array(12);
  const frame = new Float64Array(12);
  for (let s = 0; s + N <= x.length; s += HOP) {
    let e = 0;
    for (let i = 0; i < N; i++) { const v = x[s + i]; re[i] = v * win[i]; im[i] = 0; e += v * v; }
    if (e / N < 1e-7) continue; // silence
    fft(re, im, oR, oI);
    for (let k = k0 - 1; k <= k1 + 1; k++) mag[k] = Math.hypot(oR[k], oI[k]);
    frame.fill(0);
    let peak = 0;
    for (let k = k0; k <= k1; k++) if (mag[k] > peak) peak = mag[k];
    if (peak <= 0) continue;
    // spectral peaks only, log-compressed
    for (let k = k0; k <= k1; k++) {
      const v = mag[k];
      if (v > mag[k - 1] && v >= mag[k + 1] && v > peak * 0.01) frame[pc[k]] += Math.log1p((100 * v) / peak);
    }
    let fs = 0;
    for (let i = 0; i < 12; i++) fs += frame[i];
    if (fs > 0) for (let i = 0; i < 12; i++) total[i] += frame[i] / fs;
  }
  return total;
}

// returns { tonic: 0..11 (0 = C), minor: bool, confidence: 0..1 } or null
export function detectKey(L, R) {
  const c = chroma(L, R);
  if (c.every((v) => v === 0)) return null;
  const scores = [];
  for (let t = 0; t < 12; t++) {
    const rot = new Array(12);
    for (let i = 0; i < 12; i++) rot[i] = c[(i + t) % 12];
    scores.push({ tonic: t, minor: false, r: corr(rot, MAJOR) });
    scores.push({ tonic: t, minor: true, r: corr(rot, MINOR) });
  }
  scores.sort((a, b) => b.r - a.r);
  const best = scores[0];
  return { tonic: best.tonic, minor: best.minor, confidence: Math.max(0, best.r), margin: best.r - scores[1].r,
    alt: { tonic: scores[1].tonic, minor: scores[1].minor } };
}
