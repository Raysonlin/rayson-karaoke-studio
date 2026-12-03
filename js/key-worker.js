import { detectKey } from './key.js';
self.onmessage = (e) => {
  try { self.postMessage({ id: e.data.id, key: detectKey(e.data.L, e.data.R) }); }
  catch (err) { self.postMessage({ id: e.data.id, key: null }); }
};
