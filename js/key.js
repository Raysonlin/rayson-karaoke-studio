// Musical key detection: chromagram (pitch-class energy) + key-profile correlation.
// Runs on the main thread in well under a second for a full song.
import { makeFFT2 } from './fft.js';

const N = 8192, HOP = 4096, DEC = 4; // analysis at 44100 / 4 = 11025 Hz
const SR = 44100 / DEC;

// Key profiles (C major / C minor). Default: Albrecht & Shanahan; tuned on 291 real pop/rock/country songs (GTZAN key annotations).
const PROFILES = {
  kk: [[6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]],
  bgate: [[16.80, 0.86, 12.95, 1.41, 13.49, 11.93, 1.25, 20.28, 1.80, 8.04, 0.62, 10.57], [18.16, 0.69, 12.99, 13.34, 1.07, 11.15, 1.38, 21.07, 7.49, 1.53, 0.92, 10.21]],
  temp: [[5, 2, 3.5, 2, 4.5, 4, 2, 4.5, 2, 3.5, 1.5, 4], [5, 2, 3.5, 4.5, 2, 4, 2, 4.5, 3.5, 2, 1.5, 4]],
  as: [[0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081], [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052]],
};
export const OPT = { profile: 'as', pow: 1, harm: 4, hdecay: 0.6, fmin: 60, fmax: 2000, thr: 0.01, interp: true, tune: true, fnorm: 'max', pcpThr: 0, maxPeaks: 0 };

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
  const k0 = Math.ceil((OPT.fmin * N) / SR), k1 = Math.floor((OPT.fmax * N) / SR);
  const re = new Float64Array(N), im = new Float64Array(N), oR = new Float64Array(N), oI = new Float64Array(N);
  const mag = new Float64Array(k1 + 2);
  const frames = []; // per frame: list of [freqHz, weight]
  let tc = 0, ts = 0; // tuning: circular mean of deviation from equal temperament
  for (let s = 0; s + N <= x.length; s += HOP) {
    let e = 0;
    for (let i = 0; i < N; i++) { const v = x[s + i]; re[i] = v * win[i]; im[i] = 0; e += v * v; }
    if (e / N < 1e-7) continue; // silence
    fft(re, im, oR, oI);
    for (let k = k0 - 1; k <= k1 + 1; k++) mag[k] = Math.hypot(oR[k], oI[k]);
    let peak = 0;
    for (let k = k0; k <= k1; k++) if (mag[k] > peak) peak = mag[k];
    if (peak <= 0) continue;
    let pk = [];
    for (let k = k0; k <= k1; k++) {
      const v = mag[k];
      if (v > mag[k - 1] && v >= mag[k + 1] && v > peak * OPT.thr) {
        let f = (k * SR) / N, a = v;
        if (OPT.interp) { // parabolic interpolation on dB magnitude
          const l = 20 * Math.log10(mag[k - 1] + 1e-12), c = 20 * Math.log10(v + 1e-12), r = 20 * Math.log10(mag[k + 1] + 1e-12);
          const d = (0.5 * (l - r)) / (l - 2 * c + r || 1e-12);
          f = ((k + d) * SR) / N; a = 10 ** ((c - 0.25 * (l - r) * d) / 20);
        }
        pk.push([f, a]);
      }
    }
    if (OPT.maxPeaks && pk.length > OPT.maxPeaks) pk = pk.sort((p, q) => q[1] - p[1]).slice(0, OPT.maxPeaks);
    for (const q of pk) {
      const w = OPT.pow === 'log' ? Math.log1p((100 * q[1]) / peak) : (q[1] / peak) ** OPT.pow;
      q[1] = w;
      const ph = 2 * Math.PI * (12 * Math.log2(q[0] / 440));
      tc += w * Math.cos(ph); ts += w * Math.sin(ph);
    }
    frames.push(pk);
  }
  const dev = OPT.tune ? Math.atan2(ts, tc) / (2 * Math.PI) : 0; // in semitones, -0.5..0.5
  const total = new Float64Array(12), frame = new Float64Array(12);
  const H = OPT.harm + 1;
  for (const pk of frames) {
    frame.fill(0);
    for (const [f, w] of pk) for (let h = 0; h < H; h++) {
      const st = 69 + 12 * Math.log2(f / (h + 1) / 440) - dev;
      const r = Math.round(st), d = st - r;
      const ww = OPT.interp ? Math.cos(Math.PI * d) ** 2 : 1;
      frame[((r % 12) + 12) % 12] += w * ww * OPT.hdecay ** h;
    }
    let fs = 0;
    for (let i = 0; i < 12; i++) fs = OPT.fnorm === 'max' ? Math.max(fs, frame[i]) : fs + frame[i];
    if (fs > 0) for (let i = 0; i < 12; i++) total[i] += frame[i] / fs;
  }
  if (OPT.pcpThr) { const m = Math.max(...total); for (let i = 0; i < 12; i++) if (total[i] < OPT.pcpThr * m) total[i] = 0; }
  return total;
}

// returns { tonic: 0..11 (0 = C), minor: bool, confidence: 0..1 } or null
export function detectKey(L, R) {
  const c = chroma(L, R);
  if (c.every((v) => v === 0)) return null;
  const [MAJOR, MINOR] = PROFILES[OPT.profile];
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
