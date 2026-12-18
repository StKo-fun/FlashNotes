/**
 * FlashNotes Studio Service Worker
 * Precaches the entire client-side app shell (UI, vector editor, WASM-free scanner worker,
 * PDF exporter, and icons) so the app boots and works completely offline on iPadOS/iOS/Desktop.
 */

const CACHE_NAME = "flashnotes-shell-v1";

const PRECACHE_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./manifest.webmanifest",
  "./js/app.js",
  "./js/config.js",
  "./js/drive_store.js",
  "./js/editor.js",
  "./js/pdf_export.js",
  "./js/scanner_client.js",
  "./js/scanner_worker.js",
  "./js/svg_io.js",
  "./icons/icon.svg",
  "./icons/icon-180.png",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-maskable-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE_ASSETS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  // Bypass cross-origin requests (Google Drive API, Google OAuth, Google Fonts)
  if (url.origin !== self.location.origin) return;

  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response && response.ok) {
            const copy = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put("./index.html", copy));
          }
          return response;
        })
        .catch(async () => {
          const cache = await caches.open(CACHE_NAME);
          return (
            (await cache.match("./index.html", { ignoreSearch: true })) ||
            (await cache.match("./", { ignoreSearch: true })) ||
            Response.error()
          );
        })
    );
    return;
  }

  // Network-first with instant cache fallback so online deploys update promptly
  // while offline launches stay 100% reliable.
  event.respondWith(
    fetch(request)
      .then((response) => {
        if (response && response.ok && response.type === "basic") {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
        }
        return response;
      })
      .catch(async () => {
        const cache = await caches.open(CACHE_NAME);
        return (await cache.match(request, { ignoreSearch: true })) || Response.error();
      })
  );
});
