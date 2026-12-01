// Encodes the rendered mix off the main thread.
import { encodeWAV, encodeFLAC } from './encoders.js';
import { Mp3Encoder } from '../vendor/lamejs.mjs';

function encodeMP3(chans, sampleRate, kbps, onProgress) {
  const enc = new Mp3Encoder(2, sampleRate, kbps);
  const n = chans[0].length, block = 1152 * 8;
  const l16 = new Int16Array(block), r16 = new Int16Array(block);
  const parts = [];
  const conv = (src, dst, s, len) => {
    for (let i = 0; i < len; i++) {
      let x = src[s + i] * 32768 + (Math.random() - Math.random());
      dst[i] = x > 32767 ? 32767 : x < -32768 ? -32768 : Math.round(x);
    }
  };
  for (let s = 0; s < n; s += block) {
    const len = Math.min(block, n - s);
    conv(chans[0], l16, s, len); conv(chans[1] || chans[0], r16, s, len);
    const out = enc.encodeBuffer(l16.subarray(0, len), r16.subarray(0, len));
    if (out.length) parts.push(new Uint8Array(out));
    if ((s / block) % 50 === 0) onProgress(s / n);
  }
  const end = enc.flush();
  if (end.length) parts.push(new Uint8Array(end));
  return new Blob(parts, { type: 'audio/mpeg' });
}

self.onmessage = async (ev) => {
  const { format, chans, sampleRate } = ev.data;
  const onProgress = (p) => self.postMessage({ type: 'progress', p });
  try {
    let blob;
    if (format === 'wav24') blob = encodeWAV(chans, sampleRate, 24);
    else if (format === 'wav16') blob = encodeWAV(chans, sampleRate, 16);
    else if (format === 'flac') blob = await encodeFLAC(chans, sampleRate, 24, onProgress);
    else if (format === 'mp3') blob = encodeMP3(chans, sampleRate, 320, onProgress);
    else throw new Error('unknown format ' + format);
    self.postMessage({ type: 'done', blob });
  } catch (e) {
    self.postMessage({ type: 'error', message: String((e && e.message) || e) });
  }
};
