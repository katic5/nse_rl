// Minimal Cache-First Service Worker for immutable static assets ONLY.
// Strictly caches content-hashed Vite /assets/* bundles and /logos/*.webp icons.
// NEVER intercepts index.html, /api/*, static-data/*, or logos/manifest.json.
const CACHE_NAME = 'nifty-assets-v1';
const MAX_CACHE_ENTRIES = 650;

self.addEventListener('install', (event) => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith('nifty-assets-') && key !== CACHE_NAME)
            .map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

function isImmutableAssetRequest(request) {
  if (request.method !== 'GET') return false;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return false;

  const scopePath = new URL(self.registration.scope).pathname;
  if (!url.pathname.startsWith(scopePath)) return false;

  const relPath = url.pathname.slice(scopePath.length);
  if (relPath.startsWith('assets/')) return true;
  if (relPath.startsWith('logos/') && relPath.endsWith('.webp')) return true;
  return false;
}

async function trimCacheIfNeeded(cache) {
  try {
    const keys = await cache.keys();
    if (keys.length <= MAX_CACHE_ENTRIES) return;
    const excess = keys.length - MAX_CACHE_ENTRIES;
    await Promise.all(keys.slice(0, excess).map((key) => cache.delete(key)));
  } catch {
    // non-fatal background cleanup
  }
}

self.addEventListener('fetch', (event) => {
  if (!isImmutableAssetRequest(event.request)) {
    return;
  }

  event.respondWith(
    caches.open(CACHE_NAME).then(async (cache) => {
      const cached = await cache.match(event.request);
      if (cached) {
        return cached;
      }

      const response = await fetch(event.request);
      if (response.ok && response.type === 'basic') {
        const clone = response.clone();
        event.waitUntil(cache.put(event.request, clone).then(() => trimCacheIfNeeded(cache)));
      }
      return response;
    }),
  );
});
