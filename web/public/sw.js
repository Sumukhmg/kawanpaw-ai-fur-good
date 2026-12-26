const CACHE_SHELL = 'kawanpaw-shell-v1';
const CACHE_MODELS = 'kawanpaw-models-v1';

const SHELL_URLS = [
  './',
  './index.html',
  './manifest.json',
  './icon.svg',
  './models/carerunway_model.json',
  './models/fairmatch_model.json',
  './models/trustshield_model.json',
  './models/shelter_catalog.json',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_SHELL).then((cache) => cache.addAll(SHELL_URLS).catch(() => {}))
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((k) => k !== CACHE_SHELL && k !== CACHE_MODELS)
          .map((k) => caches.delete(k))
      )
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  const isHeavyAsset =
    url.pathname.includes('/models/') ||
    url.pathname.includes('/ort/') ||
    url.pathname.includes('/pets/') ||
    url.pathname.endsWith('.onnx') ||
    url.pathname.endsWith('.wasm');

  if (isHeavyAsset) {
    event.respondWith(
      caches.open(CACHE_MODELS).then(async (cache) => {
        const hit = await cache.match(req);
        if (hit) return hit;
        const net = await fetch(req);
        if (net.ok) cache.put(req, net.clone()).catch(() => {});
        return net;
      })
    );
    return;
  }

  // Stale-while-revalidate for app shell
  event.respondWith(
    caches.open(CACHE_SHELL).then(async (cache) => {
      const hit = await cache.match(req);
      const netPromise = fetch(req)
        .then((res) => {
          if (res.ok) cache.put(req, res.clone()).catch(() => {});
          return res;
        })
        .catch(() => hit);
      return hit || netPromise;
    })
  );
});
