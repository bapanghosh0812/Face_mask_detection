// MaskGuard service worker
// 1. Caches the app, models and WebAssembly runtime so the app works offline.
// 2. Adds cross-origin isolation headers on static hosts (GitHub Pages, Netlify...)
//    so multi-threaded WebAssembly can be used.
const CACHE = "maskguard-v2";
const HEAVY = /\/(models|ort)\//;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) =>
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  ),
);

function isolate(res) {
  if (!res || res.status === 0 || res.type === "opaque") return res;
  const h = new Headers(res.headers);
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  h.set("Cross-Origin-Embedder-Policy", "credentialless");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.includes("/api/")) return;
  if (HEAVY.test(url.pathname) || url.pathname.includes("/assets/")) {
    // cache-first: versioned or large files
    e.respondWith(
      caches.open(CACHE).then(async (c) => {
        const hit = await c.match(e.request);
        if (hit) return isolate(hit);
        const res = await fetch(e.request);
        if (res.ok) c.put(e.request, res.clone());
        return isolate(res);
      }),
    );
  } else {
    // network-first: pages and small files, fall back to cache when offline
    e.respondWith(
      fetch(e.request)
        .then((res) => {
          if (res.ok) caches.open(CACHE).then((c) => c.put(e.request, res.clone()));
          return isolate(res);
        })
        .catch(() => caches.match(e.request).then((r) => isolate(r) || caches.match("./index.html").then(isolate))),
    );
  }
});
