// Offline cache + cross-origin isolation headers (enables multi-threaded processing).
const CACHE = 'rayson-studio-v2';
const SHELL = [
  './', 'index.html', 'css/style.css', 'js/app.js', 'js/fft.js', 'js/sep-worker.js', 'js/encoders.js', 'js/encode-worker.js',
  'vendor/SignalsmithStretch.mjs', 'vendor/lamejs.mjs', 'vendor/ort.webgpu.min.mjs',
  'vendor/ort-wasm-simd-threaded.asyncify.mjs', 'vendor/ort-wasm-simd-threaded.asyncify.wasm',
  'manifest.webmanifest', 'icon.svg', 'icon-192.png', 'icon-512.png',
];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL.map((u) => new Request(u, { cache: 'reload' })))).then(() => self.skipWaiting()));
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
  if (url.pathname.endsWith('.onnx')) return; // model is cached by the app itself
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(e.request, { ignoreSearch: true });
    // network first for the page itself so updates show up, cache first for the rest
    if (e.request.mode === 'navigate' || !hit) {
      try {
        const res = await fetch(e.request);
        if (res.ok) cache.put(e.request, res.clone());
        return isolate(res);
      } catch (err) {
        if (hit) return isolate(hit);
        throw err;
      }
    }
    return isolate(hit);
  })());
});
