// Audio encoders: WAV (16/24-bit PCM) and FLAC (fixed-predictor, Rice coded).

function toInt(chans, bits) {
  const max = bits === 24 ? 8388607 : 32767;
  const min = -max - 1;
  return chans.map((ch) => {
    const out = new Int32Array(ch.length);
    for (let i = 0; i < ch.length; i++) {
      let x = ch[i] * (max + 1);
      if (bits === 16) x += (Math.random() - Math.random()); // TPDF dither (1 LSB)
      x = Math.round(x);
      out[i] = x > max ? max : x < min ? min : x;
    }
    return out;
  });
}

export function encodeWAV(chans, sampleRate, bits = 24) {
  const ints = toInt(chans, bits);
  const nch = chans.length, n = chans[0].length, bps = bits / 8;
  const dataLen = n * nch * bps;
  const buf = new ArrayBuffer(44 + dataLen);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + dataLen, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, nch, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * nch * bps, true);
  v.setUint16(32, nch * bps, true); v.setUint16(34, bits, true);
  str(36, 'data'); v.setUint32(40, dataLen, true);
  const u8 = new Uint8Array(buf);
  let o = 44;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < nch; c++) {
      const s = ints[c][i];
      u8[o++] = s & 255; u8[o++] = (s >> 8) & 255;
      if (bits === 24) u8[o++] = (s >> 16) & 255;
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

// ---------------- FLAC ----------------
class BitWriter {
  constructor(size = 1 << 20) { this.buf = new Uint8Array(size); this.pos = 0; this.acc = 0; this.nacc = 0; }
  ensure(n) {
    if (this.pos + n < this.buf.length) return;
    const nb = new Uint8Array(Math.max(this.buf.length * 2, this.pos + n + 1024));
    nb.set(this.buf.subarray(0, this.pos)); this.buf = nb;
  }
  write(val, bits) { // val is an unsigned integer < 2^bits (bits <= 36)
    while (bits > 0) {
      const take = bits >= 8 ? 8 : bits;
      bits -= take;
      const chunk = Math.floor(val / 2 ** bits) % (1 << take);
      this.acc = (this.acc << take) | chunk; this.nacc += take;
      if (this.nacc >= 8) {
        this.ensure(1);
        this.nacc -= 8; this.buf[this.pos++] = (this.acc >>> this.nacc) & 255;
        this.acc &= (1 << this.nacc) - 1;
      }
    }
  }
  writeSigned(val, bits) { this.write(val < 0 ? val + 2 ** bits : val, bits); }
  unary(q) { // q zeros then a one
    while (q >= 8) { this.write(0, 8); q -= 8; }
    this.write(1, q + 1);
  }
  align() { if (this.nacc > 0) this.write(0, 8 - this.nacc); }
}

const CRC8 = new Uint8Array(256), CRC16 = new Uint16Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let j = 0; j < 8; j++) c = c & 0x80 ? ((c << 1) ^ 0x07) & 255 : (c << 1) & 255;
  CRC8[i] = c;
  let d = i << 8;
  for (let j = 0; j < 8; j++) d = d & 0x8000 ? ((d << 1) ^ 0x8005) & 0xffff : (d << 1) & 0xffff;
  CRC16[i] = d;
}
const crc8 = (b, s, e) => { let c = 0; for (let i = s; i < e; i++) c = CRC8[c ^ b[i]]; return c; };
const crc16 = (b, s, e) => { let c = 0; for (let i = s; i < e; i++) c = ((c << 8) ^ CRC16[(c >> 8) ^ b[i]]) & 0xffff; return c; };

function fixedResidual(x, order, out) {
  const n = x.length;
  for (let i = order; i < n; i++) {
    let r;
    switch (order) {
      case 0: r = x[i]; break;
      case 1: r = x[i] - x[i - 1]; break;
      case 2: r = x[i] - 2 * x[i - 1] + x[i - 2]; break;
      case 3: r = x[i] - 3 * x[i - 1] + 3 * x[i - 2] - x[i - 3]; break;
      default: r = x[i] - 4 * x[i - 1] + 6 * x[i - 2] - 4 * x[i - 3] + x[i - 4];
    }
    out[i - order] = r >= 0 ? 2 * r : -2 * r - 1; // zigzag (as float-safe ints)
  }
  return n - order;
}

function bestRice(u, s, e) {
  let sum = 0;
  for (let i = s; i < e; i++) sum += u[i];
  const n = e - s;
  if (n === 0) return [0, 0];
  let k0 = Math.max(0, Math.min(14, Math.floor(Math.log2(Math.max(1, sum / n)))));
  let best = Infinity, bk = 0;
  for (let k = Math.max(0, k0 - 1); k <= Math.min(14, k0 + 1); k++) {
    let bits = n * (k + 1);
    const d = 2 ** k;
    for (let i = s; i < e; i++) bits += Math.floor(u[i] / d);
    if (bits < best) { best = bits; bk = k; }
  }
  return [bk, best];
}

function planResidual(u, count, blockSize, order) {
  let best = null;
  for (let p = 0; p <= 6; p++) {
    const parts = 1 << p;
    if (blockSize % parts) break;
    const psize = blockSize >> p;
    if (psize <= order) break;
    let total = 0; const ks = [];
    let start = 0;
    for (let q = 0; q < parts; q++) {
      const len = q === 0 ? psize - order : psize;
      const [k, bits] = bestRice(u, start, start + len);
      ks.push(k); total += bits + 4; start += len;
    }
    if (!best || total < best.total) best = { p, ks, total };
  }
  return best;
}

function encodeSubframe(w, x, bits, scratch) {
  // constant check
  let constant = true;
  for (let i = 1; i < x.length; i++) if (x[i] !== x[0]) { constant = false; break; }
  if (constant) { w.write(0, 8); w.writeSigned(x[0], bits); return; }
  const n = x.length;
  let best = null;
  for (let order = 0; order <= Math.min(4, n - 1); order++) {
    const u = scratch[order];
    const cnt = fixedResidual(x, order, u);
    const plan = planResidual(u, cnt, n, order);
    if (!plan) continue;
    const total = plan.total + order * bits;
    if (!best || total < best.total) best = { order, plan, total };
  }
  if (!best || best.total >= n * bits) { // verbatim
    w.write(0b00000010, 8);
    for (let i = 0; i < n; i++) w.writeSigned(x[i], bits);
    return;
  }
  const { order, plan } = best;
  w.write(0, 1); w.write(0b001000 | order, 6); w.write(0, 1);
  for (let i = 0; i < order; i++) w.writeSigned(x[i], bits);
  w.write(0, 2); w.write(plan.p, 4);
  const u = scratch[order];
  const parts = 1 << plan.p, psize = n >> plan.p;
  let idx = 0;
  for (let q = 0; q < parts; q++) {
    const k = plan.ks[q];
    w.write(k, 4);
    const len = q === 0 ? psize - order : psize;
    const d = 2 ** k;
    for (let i = 0; i < len; i++, idx++) {
      const val = u[idx];
      const qq = Math.floor(val / d);
      w.unary(qq);
      if (k) w.write(val - qq * d, k);
    }
  }
}

function utf8Num(w, v) {
  if (v < 0x80) { w.write(v, 8); return; }
  const bytes = [];
  let n = v, lead;
  if (v < 0x800) lead = 2; else if (v < 0x10000) lead = 3; else if (v < 0x200000) lead = 4; else lead = 5;
  for (let i = 0; i < lead - 1; i++) { bytes.unshift(0x80 | (n & 0x3f)); n = Math.floor(n / 64); }
  const prefix = (0xff00 >> lead) & 0xff;
  w.write(prefix | n, 8);
  for (const b of bytes) w.write(b, 8);
}

export async function encodeFLAC(chans, sampleRate, bits = 24, onProgress) {
  const ints = toInt(chans, bits);
  const nch = chans.length, total = chans[0].length;
  const BS = 4096;
  const w = new BitWriter(Math.max(1 << 20, total * nch * 2));
  // header + STREAMINFO
  for (const ch of 'fLaC') w.write(ch.charCodeAt(0), 8);
  w.write(1, 1); w.write(0, 7); w.write(34, 24);
  w.write(BS, 16); w.write(BS, 16); w.write(0, 24); w.write(0, 24);
  w.write(sampleRate, 20); w.write(nch - 1, 3); w.write(bits - 1, 5);
  w.write(Math.floor(total / 2 ** 32), 4); w.write(total >>> 0, 32);
  for (let i = 0; i < 16; i++) w.write(0, 8);
  const scratch = [0, 1, 2, 3, 4].map(() => new Float64Array(BS));
  const ssCode = bits === 24 ? 0b110 : 0b100;
  let frame = 0;
  for (let start = 0; start < total; start += BS, frame++) {
    const n = Math.min(BS, total - start);
    const fs = w.pos;
    w.write(0xfff8, 16);
    w.write(0b0111, 4); w.write(0, 4);
    w.write(nch - 1, 4); w.write(ssCode, 3); w.write(0, 1);
    utf8Num(w, frame);
    w.write(n - 1, 16);
    w.write(crc8(w.buf, fs, w.pos), 8);
    for (let c = 0; c < nch; c++) encodeSubframe(w, ints[c].subarray(start, start + n), bits, scratch);
    w.align();
    w.write(crc16(w.buf, fs, w.pos), 16);
    if (onProgress && frame % 64 === 0) { onProgress(start / total); await new Promise((r) => setTimeout(r, 0)); }
  }
  return new Blob([w.buf.subarray(0, w.pos)], { type: 'audio/flac' });
}
