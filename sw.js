// Offline fallback cache + cross-origin isolation headers (enables multi-threaded processing).
const CACHE = 'rayson-studio-v6';
const SHELL = [
  './', 'index.html', 'css/style.css', 'js/app.js', 'js/fft.js', 'js/key.js', 'js/key-worker.js', 'js/sep-worker.js', 'js/encoders.js', 'js/encode-worker.js',
  'vendor/SignalsmithStretch.mjs', 'vendor/lamejs.mjs', 'vendor/ort.webgpu.min.mjs',
  'vendor/ort-wasm-simd-threaded.asyncify.mjs', 'vendor/ort-wasm-simd-threaded.asyncify.wasm',
  'manifest.webmanifest', 'version.json', 'icon.svg', 'icon-192.png', 'icon-512.png',
];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE)
    .then((c) => c.addAll(SHELL.map((u) => new Request(u, { cache: 'reload' }))))
    .catch(() => {})
    .then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k.startsWith('rayson-studio-') && k !== CACHE) await caches.delete(k);
    await self.clients.claim();
  })());
});
function isolate(res) {
  if (!res || res.status === 0 || res.type === 'opaque') return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  if (url.pathname.endsWith('.onnx')) return; // the model is cached by the app itself
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    // network first so updates always arrive; the cache is only the offline fallback
    try {
      const res = await fetch(e.request, { cache: 'no-cache' });
      if (res.ok) cache.put(e.request, res.clone());
      return isolate(res);
    } catch (err) {
      const hit = await cache.match(e.request, { ignoreSearch: true });
      if (hit) return isolate(hit);
      throw err;
    }
  })());
});
