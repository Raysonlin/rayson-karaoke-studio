import SignalsmithStretch from '../vendor/SignalsmithStretch.mjs';
import { keyName } from './key.js';

const SR = 44100;
const mu = (f) => new URL(`../models/${f}`, import.meta.url).href;
// fast = Spleeter 2-stems (about 13x faster than hq), bal = UVR MDX-Net 9482 (about 3x faster), hq = UVR MDX-Net Inst HQ 3
const MODELS = {
  fast: { kind: 'spleeter', cpu: mu('spleeter2_h.onnx'), mb: 39, name: '極速 AI' },
  bal: { kind: 'mdx', dimF: 2048, comp: 1.035, out: 'voc', cpu: mu('voc9482_dyn_h.onnx'), gpu: mu('voc9482_dyn_fp16.onnx'), mb: 15, name: '平衡' },
  hq: { kind: 'mdx', dimF: 3072, comp: 1.022, out: 'inst', cpu: mu('inst_hq3_dyn.onnx'), gpu: mu('inst_hq3_dyn_fp16.onnx'), mb: 64, mbGpu: 33, name: '最高音質' },
};
const ALL_MODEL_URLS = Object.values(MODELS).flatMap((m) => [m.cpu, m.gpu].filter(Boolean));
const IS_MOBILE = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
const VENDOR_URL = new URL('../vendor/', import.meta.url).href;

const $ = (id) => document.getElementById(id);
const fmtTime = (s) => {
  s = Math.max(0, s || 0);
  const m = Math.floor(s / 60), r = Math.floor(s % 60);
  return `${m}:${String(r).padStart(2, '0')}`;
};

const state = {
  name: '',
  mix: null,          // [L, R] Float32Array
  inst: null,         // [L, R] instrumental (after separation)
  duration: 0,
  separated: false,
  semitones: 0,
  voc: 0,             // 0..1
  instVol: 1,         // 0..1
  playing: false,
  pos: 0,
  format: 'wav24',
  jobId: 0,
};

// ---------------- audio engine ----------------
let ctx = null, stretch = null, splitter, gV, gI, merger, master;
let readyPromise = null;

async function ensureEngine() {
  if (readyPromise) return readyPromise;
  readyPromise = (async () => {
    // iPhone: play through the silent switch like a music app
    try { if (navigator.audioSession) navigator.audioSession.type = 'playback'; } catch (e) { /* ignore */ }
    ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SR, latencyHint: 'playback' });
    stretch = await SignalsmithStretch(ctx, { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [4] });
    splitter = ctx.createChannelSplitter(4);
    merger = ctx.createChannelMerger(2);
    gV = ctx.createGain(); gI = ctx.createGain();
    master = ctx.createGain();
    stretch.connect(splitter);
    // channels 0,1 = original mix ; 2,3 = instrumental
    // out = voc * mix + (inst - voc) * instrumental
    const gVL = ctx.createGain(), gVR = ctx.createGain(), gIL = ctx.createGain(), gIR = ctx.createGain();
    splitter.connect(gVL, 0); splitter.connect(gVR, 1); splitter.connect(gIL, 2); splitter.connect(gIR, 3);
    gV.gain.value = 0; gI.gain.value = 0;
    // drive the four gains from two control gains via AudioParam connections
    const one = ctx.createConstantSource(); one.start();
    for (const g of [gVL, gVR, gIL, gIR]) g.gain.value = 0;
    one.connect(gV); one.connect(gI);
    gV.connect(gVL.gain); gV.connect(gVR.gain); gI.connect(gIL.gain); gI.connect(gIR.gain);
    gVL.connect(merger, 0, 0); gIL.connect(merger, 0, 0);
    gVR.connect(merger, 0, 1); gIR.connect(merger, 0, 1);
    merger.connect(master); master.connect(ctx.destination);
    applyGains(true);
  })();
  return readyPromise;
}

function mixGains() {
  if (!state.separated) return { a: 1, b: 0 };
  return { a: state.voc, b: state.instVol - state.voc };
}

function applyGains(instant) {
  if (!ctx) return;
  const { a, b } = mixGains();
  const t = ctx.currentTime;
  for (const [g, v] of [[gV, a], [gI, b]]) {
    g.gain.cancelScheduledValues(t);
    if (instant) g.gain.setValueAtTime(v, t); else g.gain.setTargetAtTime(v, t, 0.03);
  }
}

async function loadIntoEngine(keepPos) {
  await ensureEngine();
  const [mL, mR] = state.mix;
  const [iL, iR] = state.inst || state.mix;
  await stretch.dropBuffers();
  await stretch.addBuffers([mL, mR, iL, iR]);
  if (state.playing) {
    state.pos = keepPos;
    stretch.schedule({ active: true, input: keepPos, rate: 1, semitones: state.semitones });
    setAnchor();
  }
}

let anchorCtx = 0, anchorPos = 0, raf = 0;
function curPos() {
  return state.playing && ctx ? anchorPos + (ctx.currentTime - anchorCtx) : state.pos;
}
function setAnchor() { anchorPos = state.pos; anchorCtx = ctx ? ctx.currentTime : 0; }
function tick() {
  if (!state.playing) return;
  state.pos = curPos();
  if (state.pos >= state.duration - 0.02) { pause(); state.pos = 0; }
  drawPlayhead();
  raf = requestAnimationFrame(tick);
}

async function play() {
  await ensureEngine();
  if (ctx.state !== 'running') await ctx.resume();
  if (state.pos >= state.duration - 0.05) state.pos = 0;
  stretch.schedule({ active: true, input: state.pos, rate: 1, semitones: state.semitones });
  setAnchor();
  state.playing = true;
  updatePlayIcon();
  cancelAnimationFrame(raf); raf = requestAnimationFrame(tick);
}
function pause() {
  if (state.playing) state.pos = Math.min(curPos(), state.duration);
  if (stretch) stretch.schedule({ active: false });
  state.playing = false;
  cancelAnimationFrame(raf);
  updatePlayIcon();
}
function seek(t) {
  state.pos = Math.max(0, Math.min(state.duration, t));
  if (state.playing && stretch) { stretch.schedule({ active: true, input: state.pos, rate: 1, semitones: state.semitones }); setAnchor(); }
  drawPlayhead();
}

// ---------------- UI wiring ----------------
function updatePlayIcon() {
  $('icPlay').classList.toggle('hidden', state.playing);
  $('icPause').classList.toggle('hidden', !state.playing);
  $('playBtn').setAttribute('aria-label', state.playing ? '暫停' : '播放');
}

function setStatus(text, pct, note, kind) {
  $('statusText').textContent = text;
  $('statusPct').textContent = pct == null ? '' : `${Math.round(pct * 100)}%`;
  $('statusBar').style.width = `${Math.round((pct || 0) * 100)}%`;
  if (note !== undefined) $('statusNote').textContent = note;
  $('statusBox').classList.toggle('done', kind === 'done');
  $('statusBox').classList.toggle('error', kind === 'error');
}

function setRangeFill(el) { el.style.setProperty('--p', `${el.value}%`); }

function setMixControlsEnabled(on) {
  for (const id of ['vocVol', 'instVol']) $(id).disabled = !on;
  for (const b of document.querySelectorAll('#presets .chip')) b.disabled = !on;
  $('mixNote').textContent = on
    ? '拖動滑桿即時試聽，匯出時會照目前的比例混音。'
    : '人聲分離完成後就能調整，分離期間先播放原曲。';
  markPreset();
}

function markPreset() {
  const v = Math.round(state.voc * 100), i = Math.round(state.instVol * 100);
  for (const b of document.querySelectorAll('#presets .chip')) {
    b.classList.toggle('on', state.separated && +b.dataset.v === v && +b.dataset.i === i);
  }
}

function updateKeyUI() {
  const s = state.semitones;
  $('keyNum').textContent = s > 0 ? `+${s}` : `${s}`;
  const shift = s === 0 ? '原調' : s > 0 ? `升 ${s} 個半音` : `降 ${-s} 個半音`;
  const k = state.key;
  $('keyLabel').textContent = k && s !== 0 ? `${shift} · ${keyName(k.tonic + s, k.minor)}` : shift;
}

// detect the song's original key in a worker (pitch-class profile + key-profile matching)
let keyWorker = null;
const keyFixKey = () => `rk-key:${state.fileId}`;
function showKey(k, alt) {
  $('keyOrigVal').innerHTML = `${keyName(k.tonic, k.minor)}${alt || ''}`;
  $('keyFix').value = `${k.tonic},${k.minor ? 1 : 0}`;
  updateKeyUI();
}
function fillKeyFix() {
  const sel = $('keyFix');
  if (sel.options.length) return;
  sel.add(new Option('選擇正確的原調', '', true, false)); sel.options[0].disabled = true;
  for (const minor of [false, true]) for (let t = 0; t < 12; t++) sel.add(new Option(keyName(t, minor), `${t},${minor ? 1 : 0}`));
}
function detectSongKey(job) {
  state.key = null;
  fillKeyFix();
  $('keyFix').value = '';
  $('keyOrigVal').textContent = '偵測中…';
  updateKeyUI();
  // the person corrected this song's key before
  const saved = store.get(keyFixKey());
  if (saved) {
    const [t, m] = saved.split(',').map(Number);
    state.key = { tonic: t, minor: !!m, manual: true };
    showKey(state.key, '<span class="key-orig-alt">（你設定的）</span>');
    return;
  }
  try {
    if (!keyWorker) keyWorker = new Worker(new URL('./key-worker.js', import.meta.url), { type: 'module' });
    keyWorker.onmessage = (e) => {
      if (e.data.id !== job || job !== state.jobId) return;
      const k = e.data.key;
      if (!k) { $('keyOrigVal').textContent = '無法判斷'; return; }
      state.key = k;
      // close call between two keys (usually relative major / minor): show both
      const alt = k.margin < 0.05 ? `<span class="key-orig-alt">（也可能是 ${keyName(k.alt.tonic, k.alt.minor)}）</span>` : '';
      showKey(k, alt);
    };
    const L = state.mix[0].slice(), R = state.mix[1].slice();
    keyWorker.postMessage({ id: job, L, R }, [L.buffer, R.buffer]);
  } catch (e) { $('keyOrigVal').textContent = '無法判斷'; }
}

function setKey(s) {
  state.semitones = Math.max(-12, Math.min(12, s));
  updateKeyUI();
  if (stretch && state.playing) stretch.schedule({ semitones: state.semitones });
  else if (stretch) stretch.schedule({ active: false, semitones: state.semitones });
  resetExport();
}

// waveform
let peaks = null;
function computePeaks() {
  const w = 600, [L, R] = state.mix, n = L.length, step = Math.max(1, Math.floor(n / w));
  peaks = new Float32Array(w);
  for (let x = 0; x < w; x++) {
    let m = 0;
    const s = x * step, e = Math.min(n, s + step);
    for (let i = s; i < e; i += 4) { const v = Math.abs(L[i]) + Math.abs(R[i]); if (v > m) m = v; }
    peaks[x] = m / 2;
  }
}
let sepProgress = 0;
function drawWave() {
  const c = $('wave'), dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  if (!W) return;
  c.width = W * dpr; c.height = H * dpr;
  const g = c.getContext('2d'); g.scale(dpr, dpr);
  g.clearRect(0, 0, W, H);
  if (!peaks) return;
  const bw = 2, gap = 1, bars = Math.floor(W / (bw + gap));
  let max = 0; for (const p of peaks) max = Math.max(max, p);
  for (let b = 0; b < bars; b++) {
    const p = peaks[Math.floor((b / bars) * peaks.length)] / (max || 1);
    const h = Math.max(2, p * (H - 10));
    const x = b * (bw + gap);
    g.fillStyle = (b / bars) <= sepProgress ? '#c7a56b' : '#5a5850';
    g.fillRect(x, (H - h) / 2, bw, h);
  }
}
function drawPlayhead() {
  const W = $('waveWrap').clientWidth;
  $('playhead').style.transform = `translateX(${(state.pos / (state.duration || 1)) * W}px)`;
  $('tCur').textContent = fmtTime(state.pos);
}

// ---------------- model + separation ----------------
let worker = null, workerReady = null, gpuPrecision = '', activeMode = 'auto', singleThread = false;
let sepNotes = [];
const MODE_KEY = 'rk-mode';
const MODE_ALIAS = { gpu16: 'hq', gpu32: 'hq', cpu: 'hqcpu', cpu1: 'hqcpu' }; // values from v1.4
const MODE_VALUES = ['auto', 'fast', 'bal', 'hq', 'hqcpu', 'quick'];
const userMode = () => { const m = store.get(MODE_KEY) || 'auto'; const v = MODE_ALIAS[m] || m; return MODE_VALUES.includes(v) ? v : 'auto'; };
// what a mode actually runs: model key + backend preference
function resolveMode(mode, level) {
  if (mode === 'auto') mode = IS_MOBILE ? 'fast' : 'hq';
  if (mode === 'quick') return { model: 'hq', pref: 'quick' };
  if (mode === 'fast') return { model: 'fast', pref: 'cpu' };
  if (mode === 'hqcpu') return { model: 'hq', pref: 'cpu' };
  return { model: mode, pref: level >= 1 ? 'cpu' : 'auto' };
}
let activeModel = 'hq';

// Crash guard: if the page died while loading/running a backend last time
// (e.g. a phone ran out of memory), don't try that backend again.
const GUARD_KEY = 'rk-busy', LEVEL_KEY = 'rk-level3';
// 0 = GPU, 1 = CPU multi-thread, 2 = CPU single thread (lowest memory)
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* ignore */ } },
  del(k) { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
};
const STAGE_KEY = 'rk-stage';
let crashedBefore = false, crashStage = '';
(() => {
  const busy = store.get(GUARD_KEY);
  if (busy) {
    crashedBefore = true;
    crashStage = store.get(STAGE_KEY) || busy;
    store.set(LEVEL_KEY, String(Math.min(2, (+store.get(LEVEL_KEY) || 0) + 1)));
    store.del(GUARD_KEY);
  }
})();
const setStage = (t) => store.set(STAGE_KEY, t);

function startWorker() {
  if (workerReady) return workerReady;
  workerReady = (async () => {
    const dlLabel = '下載人聲分離模型（只有第一次需要）';
    setStatus('準備人聲分離…', null, '');
    worker = new Worker(new URL('./sep-worker.js', import.meta.url), { type: 'module' });
    const level = +store.get(LEVEL_KEY) || 0;
    const { model, pref } = resolveMode(userMode(), level);
    activeMode = pref; activeModel = model;
    singleThread = !self.crossOriginIsolated || level >= 2;
    const threads = singleThread ? 1 : Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 1));
    return await new Promise((resolve, reject) => {
      worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'download') setStatus(dlLabel, m.p, `約 ${m.mb} MB，下載後會存在裝置上，下次不用再下載`);
        else if (m.type === 'stage' && m.stage === 'try') { store.set(GUARD_KEY, m.backend); setStage(`${m.backend} 下載模型`); }
        else if (m.type === 'stage' && m.stage === 'session') { setStage(`${m.backend} 建立模型`); setStatus('載入模型…', null, ''); }
        else if (m.type === 'note') sepNotes.push(m.text);
        else if (m.type === 'info') gpuPrecision = m.f16 ? '' : '（相容模式）';
        else if (m.type === 'ready') resolve(m.backend);
        else if (m.type === 'error') { store.del(GUARD_KEY); reject(new Error(m.message)); }
      };
      worker.onerror = (e) => { store.del(GUARD_KEY); reject(new Error(e.message || '背景工作啟動失敗')); };
      worker.postMessage({
        cmd: 'init', wasmPaths: VENDOR_URL, backendPref: pref, threads,
        model: MODELS[model], keep: ALL_MODEL_URLS,
        segment: IS_MOBILE ? 64 : 256,
      });
    });
  })();
  workerReady.catch(() => { workerReady = null; });
  return workerReady;
}

// ---------------- result cache (same song + same model is never processed twice) ----------------
const resultCache = (() => {
  const MAX = 3;
  let dbp = null;
  const db = () => dbp || (dbp = new Promise((res, rej) => {
    const r = indexedDB.open('rayson-results', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('r');
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  }));
  const tx = async (mode, fn) => {
    const d = await db();
    return new Promise((res, rej) => {
      const t = d.transaction('r', mode); const st = t.objectStore('r');
      let out; Promise.resolve(fn(st)).then((v) => { out = v; });
      t.oncomplete = () => res(out); t.onerror = () => rej(t.error); t.onabort = () => rej(t.error);
    });
  };
  const req = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
  return {
    async get(key) {
      try { const v = await tx('readonly', (st) => req(st.get(key))); return v && v.L ? [v.L, v.R] : null; } catch (e) { return null; }
    },
    async put(key, L, R) {
      try {
        await tx('readwrite', async (st) => {
          const keys = await req(st.getAllKeys());
          const metas = [];
          for (const k of keys) if (k !== key) metas.push(k);
          // keys carry their timestamp first: drop the oldest beyond MAX - 1
          metas.sort();
          for (const k of metas.slice(0, Math.max(0, metas.length - (MAX - 1)))) st.delete(k);
          st.put({ L, R }, key);
        });
      } catch (e) { /* storage full or unavailable */ }
    },
    async find(suffix) {
      try {
        const keys = await tx('readonly', (st) => req(st.getAllKeys()));
        return keys.find((k) => k.endsWith(suffix)) || null;
      } catch (e) { return null; }
    },
  };
})();
const resultSuffix = (model, pref) => `|${state.fileId}|${pref === 'quick' ? 'quick' : model}`;

let wakeLock = null;
async function holdWake(on) {
  try {
    if (on && 'wakeLock' in navigator && !wakeLock) wakeLock = await navigator.wakeLock.request('screen');
    if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch (e) { /* ignore */ }
}

async function separate(job) {
  // already separated this song with this model before?
  const want = resolveMode(userMode(), +store.get(LEVEL_KEY) || 0);
  const suffix = resultSuffix(want.model, want.pref);
  const hitKey = state.fileId ? await resultCache.find(suffix) : null;
  if (hitKey) {
    const hit = await resultCache.get(hitKey);
    if (hit && hit[0].length === state.mix[0].length && job === state.jobId) {
      await finishSeparation(hit, '這首歌之前處理過，直接使用上次的結果');
      return;
    }
  }
  if (job !== state.jobId) return;
  let backend;
  try {
    backend = await startWorker();
  } catch (e) {
    setStatus('無法使用這個處理方式', 0, String(e.message || e) + '，請在「處理方式」換一個試試', 'error');
    return;
  }
  store.del(GUARD_KEY);
  if (job !== state.jobId) return;
  const engineName = backend === 'quick' ? '快速模式（非 AI）' : `${MODELS[activeModel].name}・` + (backend === 'webgpu' ? `GPU 加速${gpuPrecision}` : (singleThread ? 'CPU 單執行緒' : 'CPU 多執行緒'));
  const IS_IOS = /iPhone|iPad|iPod/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const IOS_OTHER_BROWSER = IS_IOS && /CriOS|FxiOS|EdgiOS|OPiOS|Line\/|FBAN|Instagram/i.test(navigator.userAgent);
  const why = sepNotes.length ? `（${sepNotes[sepNotes.length - 1]}）` : '';
  const tip = backend !== 'wasm' || activeModel === 'fast' ? '' : IOS_OTHER_BROWSER
    ? `${why}。iPhone 上的 Chrome 不能用 GPU，覺得太慢可以在下方「處理方式」改選「極速 AI」`
    : `${why}。覺得太慢，可以在下方「處理方式」改選「極速 AI」`;
  setStatus('人聲分離中', 0, `使用 ${engineName}，處理期間請保持畫面開啟${tip}`);
  holdWake(true);
  store.set(GUARD_KEY, backend);
  const [L, R] = state.mix;
  const t0 = performance.now();
  let first = null, segs = 0;
  const result = await new Promise((resolve) => {
    worker.onmessage = (e) => {
      const m = e.data;
      if (job !== state.jobId) return;
      if (m.type === 'progress') {
        setStage(`${backend} 分離 ${Math.round(m.p * 100)}%`);
        // memory problems show up in the first segments; after that a closed page
        // is just the person leaving, so stop treating it as a crash
        if (++segs === 3) store.del(GUARD_KEY);
        sepProgress = m.p; drawWave();
        // estimate from the steady rate after the first segment (the first one includes warm-up)
        const now = performance.now();
        if (!first) first = { t: now, p: m.p };
        const rate = m.p > first.p ? (m.p - first.p) / ((now - first.t) / 1000) : 0;
        const left = rate > 0 ? (1 - m.p) / rate : null;
        setStatus('人聲分離中', m.p, `使用 ${engineName}` + (left != null ? `，大約還要 ${fmtTime(left)}` : '，正在估算時間…') + '，請保持畫面開啟' + tip);
      } else if (m.type === 'done') resolve([m.L, m.R]);
      else if (m.type === 'error') { setStatus('分離失敗', 0, m.message, 'error'); resolve(null); }
    };
    const cL = L.slice(), cR = R.slice();
    worker.postMessage({ cmd: 'run', L: cL, R: cR }, [cL.buffer, cR.buffer]);
  });
  store.del(GUARD_KEY);
  holdWake(false);
  if (!result || job !== state.jobId) return;
  const secs = (performance.now() - t0) / 1000;
  if (state.fileId) resultCache.put(`${Date.now()}${suffix}`, result[0], result[1]);
  await finishSeparation(result, `花了 ${fmtTime(secs)}，現在可以調整人聲與伴奏比例`);
}

async function finishSeparation(result, note) {
  state.inst = result;
  state.separated = true;
  sepProgress = 1; drawWave();
  setStatus('人聲分離完成', 1, note, 'done');
  const pos = curPos();
  await loadIntoEngine(pos);
  applyGains(false);
  setMixControlsEnabled(true);
  resetExport();
}

// ---------------- import ----------------
async function decodeFile(file) {
  const ab = await file.arrayBuffer();
  const off = new OfflineAudioContext(2, 1, SR);
  const buf = await new Promise((res, rej) => {
    const p = off.decodeAudioData(ab, res, rej);
    if (p && p.then) p.then(res, rej);
  });
  const L = buf.getChannelData(0).slice();
  const R = buf.numberOfChannels > 1 ? buf.getChannelData(1).slice() : L.slice();
  return [L, R];
}

async function importFile(file) {
  if (!file) return;
  pause();
  state.jobId++;
  const job = state.jobId;
  if (worker && !state.separated && workerReady) {
    // a separation may be running for the previous song: restart the worker
    worker.terminate(); worker = null; workerReady = null;
  }
  state.name = file.name.replace(/\.[^.]+$/, '');
  state.fileId = `${file.name}|${file.size}|${file.lastModified || 0}`.replace(/\|/g, '/');
  state.inst = null; state.separated = false; state.pos = 0; sepProgress = 0; state.key = null;
  state.voc = 0; state.instVol = 1;
  $('vocVol').value = 0; $('instVol').value = 100; $('vocOut').value = '0%'; $('instOut').value = '100%';
  setRangeFill($('vocVol')); setRangeFill($('instVol'));
  $('songName').textContent = file.name;
  for (const id of ['songCard', 'keyCard', 'mixCard', 'exportCard']) $(id).classList.remove('hidden');
  $('importCard').classList.add('hidden');
  setMixControlsEnabled(false);
  resetExport();
  setStatus('讀取檔案中…', null, crashedBefore ? `上次在「${crashStage}」時被瀏覽器關掉，這次改用較省記憶體的方式。也可以先關掉其他分頁再試。` : '');
  try {
    state.mix = await decodeFile(file);
  } catch (e) {
    setStatus('無法讀取這個檔案', 0, '請換成 MP3、M4A、WAV 或 FLAC 格式再試一次', 'error');
    return;
  }
  if (job !== state.jobId) return;
  state.duration = state.mix[0].length / SR;
  $('tDur').textContent = fmtTime(state.duration);
  computePeaks(); drawWave(); drawPlayhead();
  detectSongKey(job);
  await loadIntoEngine(0);
  separate(job);
}

// ---------------- export ----------------
let exportBlob = null, exportName = '';
function resetExport() {
  exportBlob = null;
  $('exportDone').classList.add('hidden');
  $('exportStatus').classList.add('hidden');
  $('exportBtn').disabled = false;
}

async function renderMix(onProgress) {
  const [mL, mR] = state.mix;
  const [iL, iR] = state.inst || state.mix;
  const { a, b } = mixGains();
  const n = mL.length;
  if (state.semitones === 0) {
    const L = new Float32Array(n), R = new Float32Array(n);
    for (let i = 0; i < n; i++) { L[i] = a * mL[i] + b * iL[i]; R[i] = a * mR[i] + b * iR[i]; }
    onProgress(1);
    return [L, R];
  }
  // pitch shift offline with the same engine used for preview
  const tail = Math.round(SR * 1.0);
  const off = new OfflineAudioContext(4, n + tail, SR);
  const node = await SignalsmithStretch(off, { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [4] });
  await node.addBuffers([mL, mR, iL, iR]);
  // the node compensates its own latency when started at output time 0 (measured: < 2 ms offset)
  node.schedule({ output: 0, active: true, input: 0, rate: 1, semitones: state.semitones });
  node.connect(off.destination);
  const tick = setInterval(() => onProgress(Math.min(0.99, (off.currentTime || 0) / ((n + tail) / SR))), 200);
  const out = await off.startRendering();
  clearInterval(tick);
  onProgress(1);
  const ch = [0, 1, 2, 3].map((c) => out.getChannelData(c));
  const L = new Float32Array(n), R = new Float32Array(n);
  for (let i = 0; i < n; i++) { L[i] = a * ch[0][i] + b * ch[2][i]; R[i] = a * ch[1][i] + b * ch[3][i]; }
  return [L, R];
}

function encode(format, chans, onProgress) {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL('./encode-worker.js', import.meta.url), { type: 'module' });
    w.onmessage = (e) => {
      if (e.data.type === 'progress') onProgress(e.data.p);
      else if (e.data.type === 'done') { w.terminate(); resolve(e.data.blob); }
      else { w.terminate(); reject(new Error(e.data.message)); }
    };
    w.onerror = (e) => { w.terminate(); reject(new Error(e.message || 'encode failed')); };
    w.postMessage({ format, chans, sampleRate: SR }, chans.map((c) => c.buffer));
  });
}

function exportLabel() {
  const parts = [];
  if (state.separated) {
    const v = Math.round(state.voc * 100), i = Math.round(state.instVol * 100);
    if (v === 0 && i > 0) parts.push('伴奏');
    else if (i === 0) parts.push('人聲');
    else if (v !== i) parts.push(`人聲${v}`);
  }
  if (state.semitones) parts.push(state.semitones > 0 ? `+${state.semitones}` : `${state.semitones}`);
  return parts.length ? ` (${parts.join(' ')})` : '';
}

async function doExport() {
  $('exportBtn').disabled = true;
  $('exportDone').classList.add('hidden');
  $('exportStatus').classList.remove('hidden');
  const set = (t, p) => { $('exportText').textContent = t; $('exportPct').textContent = `${Math.round(p * 100)}%`; $('exportBar').style.width = `${p * 100}%`; };
  try {
    set(state.semitones ? '轉調運算中' : '混音中', 0);
    let [L, R] = await renderMix((p) => set(state.semitones ? '轉調運算中' : '混音中', p * 0.6));
    let peak = 0;
    for (let i = 0; i < L.length; i++) { const v = Math.max(Math.abs(L[i]), Math.abs(R[i])); if (v > peak) peak = v; }
    if (peak > 0.999) { const k = 0.98 / peak; for (let i = 0; i < L.length; i++) { L[i] *= k; R[i] *= k; } }
    set('編碼中', 0.6);
    const ext = { wav24: 'wav', flac: 'flac', mp3: 'mp3' }[state.format];
    exportBlob = await encode(state.format, [L, R], (p) => set('編碼中', 0.6 + p * 0.4));
    exportName = `${state.name}${exportLabel()}.${ext}`;
    set(`完成：${(exportBlob.size / 1048576).toFixed(1)} MB`, 1);
    const a = $('dlLink');
    if (a.href) URL.revokeObjectURL(a.href);
    a.href = URL.createObjectURL(exportBlob);
    a.download = exportName;
    a.textContent = `下載「${exportName}」`;
    $('shareBtn').classList.toggle('hidden', !(navigator.canShare && navigator.canShare({ files: [new File([exportBlob], exportName, { type: exportBlob.type })] })));
    $('exportDone').classList.remove('hidden');
  } catch (e) {
    set(`匯出失敗：${e.message || e}`, 0);
  }
  $('exportBtn').disabled = false;
}

function restartSeparation() {
  if (worker) { worker.terminate(); worker = null; }
  workerReady = null; sepNotes = []; gpuPrecision = '';
  store.del(GUARD_KEY);
  if (!state.mix) return;
  const pos = curPos();
  state.jobId++;
  state.inst = null; state.separated = false; sepProgress = 0;
  drawWave();
  setMixControlsEnabled(false);
  resetExport();
  applyGains(false);
  loadIntoEngine(pos);
  separate(state.jobId);
}

// ---------------- events ----------------
function bind() {
  $('fileInput').addEventListener('change', (e) => { importFile(e.target.files[0]); e.target.value = ''; });
  const drop = $('drop');
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); importFile(e.dataTransfer.files[0]); });
  $('changeBtn').addEventListener('click', () => $('fileInput').click());

  $('playBtn').addEventListener('click', () => {
    // resume inside the click itself: browsers only allow audio to start from a user gesture
    if (ctx && ctx.state !== 'running') ctx.resume();
    return state.playing ? pause() : play();
  });
  $('backBtn').addEventListener('click', () => seek(curPos() - 10));
  $('fwdBtn').addEventListener('click', () => seek(curPos() + 10));
  const ww = $('waveWrap');
  const seekFromEvent = (e) => { const r = ww.getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * state.duration); };
  let dragging = false;
  ww.addEventListener('pointerdown', (e) => { dragging = true; ww.setPointerCapture(e.pointerId); seekFromEvent(e); });
  ww.addEventListener('pointermove', (e) => { if (dragging) seekFromEvent(e); });
  ww.addEventListener('pointerup', () => { dragging = false; });

  $('keyUp').addEventListener('click', () => setKey(state.semitones + 1));
  $('keyDown').addEventListener('click', () => setKey(state.semitones - 1));
  $('keyReset').addEventListener('click', () => setKey(0));
  $('keyFix').addEventListener('change', (e) => {
    if (!e.target.value) return;
    const [t, m] = e.target.value.split(',').map(Number);
    state.key = { tonic: t, minor: !!m, manual: true };
    if (state.fileId) store.set(keyFixKey(), e.target.value);
    showKey(state.key, '<span class="key-orig-alt">（你設定的）</span>');
  });

  const onVol = () => {
    state.voc = $('vocVol').value / 100; state.instVol = $('instVol').value / 100;
    $('vocOut').value = `${$('vocVol').value}%`; $('instOut').value = `${$('instVol').value}%`;
    setRangeFill($('vocVol')); setRangeFill($('instVol'));
    applyGains(false); markPreset(); resetExport();
  };
  $('vocVol').addEventListener('input', onVol);
  $('instVol').addEventListener('input', onVol);
  for (const b of document.querySelectorAll('#presets .chip')) {
    b.addEventListener('click', () => { $('vocVol').value = b.dataset.v; $('instVol').value = b.dataset.i; onVol(); });
  }
  for (const b of document.querySelectorAll('#fmtSeg button')) {
    b.addEventListener('click', () => {
      state.format = b.dataset.f;
      for (const o of document.querySelectorAll('#fmtSeg button')) { o.classList.toggle('on', o === b); o.setAttribute('aria-checked', o === b); }
      resetExport();
    });
  }
  $('exportBtn').addEventListener('click', doExport);
  const modeSel = $('modeSel');
  modeSel.value = userMode();
  modeSel.addEventListener('change', () => {
    store.set(MODE_KEY, modeSel.value);
    store.set(LEVEL_KEY, '0');
    restartSeparation();
  });
  $('shareBtn').addEventListener('click', async () => {
    try { await navigator.share({ files: [new File([exportBlob], exportName, { type: exportBlob.type })], title: exportName }); } catch (e) { /* cancelled */ }
  });
  window.addEventListener('resize', () => { drawWave(); drawPlayhead(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && wakeLock === null && sepProgress > 0 && sepProgress < 1) holdWake(true); });
  setRangeFill($('vocVol')); setRangeFill($('instVol'));
  updateKeyUI();
}

bind();

const APP_VERSION = '1.6.1';
document.getElementById('appVersion').textContent = `v${APP_VERSION}`;
// If an older cached copy of the app is running, clear the caches and reload once.
(async () => {
  if (location.protocol !== 'https:') return;
  try {
    const r = await fetch('version.json', { cache: 'no-store' });
    const { v } = await r.json();
    if (v !== APP_VERSION && !sessionStorage.getItem('rk-upd-' + v)) {
      sessionStorage.setItem('rk-upd-' + v, '1');
      for (const k of await caches.keys()) if (k.startsWith('rayson-studio-')) await caches.delete(k);
      for (const reg of await navigator.serviceWorker.getRegistrations()) await reg.update();
      location.reload();
    }
  } catch (e) { /* offline */ }
})();

if ('serviceWorker' in navigator && location.protocol === 'https:') {
  navigator.serviceWorker.register('sw.js').then((reg) => {
    // first visit: reload once so the page is cross-origin isolated (faster processing)
    if (!self.crossOriginIsolated && !sessionStorage.getItem('coi-reloaded')) {
      const go = () => { sessionStorage.setItem('coi-reloaded', '1'); location.reload(); };
      if (navigator.serviceWorker.controller) go();
      else navigator.serviceWorker.addEventListener('controllerchange', go, { once: true });
    }
  }).catch(() => {});
}

// test hooks
window.__app = { get master() { return master; }, get stretch() { return stretch; }, get splitter() { return splitter; }, get gV() { return gV; }, get ctx() { return ctx; }, state, importFile, play, pause, setKey, doExport, get exportBlob() { return exportBlob; } };
