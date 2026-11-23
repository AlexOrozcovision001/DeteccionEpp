const CACHE_NAME = 'epp-guard-selector-shell-v20.5';
const APP_SHELL = [
  './',
  './index.html',
  './css/styles.css?v=20.2',
  './js/app.js?v=20.5',
  './js/image-bank.js?v=20.2',
  './manifest.webmanifest',
  './js/selector-engine.js?v=20.5',
  './js/detection-core.js?v=20.4',
  './models/selector_epp/metadata.json'
];

self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => cache.addAll(APP_SHELL))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(
        keys.filter(key => (key.startsWith('epp-guard-selector-shell-') || key.startsWith('epp-guard-shell-')) && key !== CACHE_NAME).map(key => caches.delete(key))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);

  // Los modelos y el runtime se obtienen de red para evitar duplicar cientos
  // de MB en la caché administrada por el service worker.
  if (url.pathname.endsWith('.onnx') || url.hostname.includes('jsdelivr.net') || url.pathname.includes('/vendor/ort/')) return;

  // Al abrir la aplicación, priorizar la versión publicada. La copia local
  // queda disponible si no hay conexión, sin borrar la configuración.
  if (event.request.mode === 'navigate') {
    event.respondWith((async () => {
      try {
        const response = await fetch(event.request, { cache: 'no-cache' });
        if (response.ok) {
          const cache = await caches.open(CACHE_NAME);
          await cache.put(event.request, response.clone());
        }
        return response;
      } catch (error) {
        const cached = await caches.match(event.request);
        if (cached) return cached;
        throw error;
      }
    })());
    return;
  }

  event.respondWith(
    caches.match(event.request).then(cached => cached || fetch(event.request))
  );
});


