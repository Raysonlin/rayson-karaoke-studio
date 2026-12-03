// Complex FFT for N = 3 * 2^k (used with N = 6144), plus helpers for a
// stereo real STFT packed into a single complex transform.

function makeRadix2(n) {
  const bits = Math.log2(n);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((-2 * Math.PI * i) / n);
    sin[i] = Math.sin((-2 * Math.PI * i) / n);
  }
  // in-place forward FFT on (re, im)
  return function fft(re, im) {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let start = 0; start < n; start += size) {
        for (let k = 0, tw = 0; k < half; k++, tw += step) {
          const a = start + k, b = a + half;
          const wr = cos[tw], wi = sin[tw];
          const xr = re[b] * wr - im[b] * wi;
          const xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
    }
  };
}

export function makeFFT(N) {
  const M = N / 3;
  if (!Number.isInteger(M) || (M & (M - 1)) !== 0) throw new Error('N must be 3*2^k');
  const fftM = makeRadix2(M);
  const sr = [0, 1, 2].map(() => new Float64Array(M));
  const si = [0, 1, 2].map(() => new Float64Array(M));
  const wc = new Float64Array(N), ws = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    wc[i] = Math.cos((-2 * Math.PI * i) / N);
    ws[i] = Math.sin((-2 * Math.PI * i) / N);
  }
  // forward complex FFT: (re, im) -> (outRe, outIm)
  return function fft(re, im, outRe, outIm) {
    for (let k = 0; k < 3; k++) {
      const r = sr[k], s = si[k];
      for (let n = 0; n < M; n++) { r[n] = re[3 * n + k]; s[n] = im[3 * n + k]; }
      fftM(r, s);
    }
    for (let m = 0; m < N; m++) {
      const mm = m % M;
      let accR = sr[0][mm], accI = si[0][mm];
      let t = m % N;
      accR += sr[1][mm] * wc[t] - si[1][mm] * ws[t];
      accI += sr[1][mm] * ws[t] + si[1][mm] * wc[t];
      t = (2 * m) % N;
      accR += sr[2][mm] * wc[t] - si[2][mm] * ws[t];
      accI += sr[2][mm] * ws[t] + si[2][mm] * wc[t];
      outRe[m] = accR; outIm[m] = accI;
    }
  };
}

// forward complex FFT for N = 2^k, same interface as makeFFT
export function makeFFT2(N) {
  const f = makeRadix2(N);
  return function fft(re, im, outRe, outIm) {
    outRe.set(re); outIm.set(im);
    f(outRe, outIm);
  };
}
