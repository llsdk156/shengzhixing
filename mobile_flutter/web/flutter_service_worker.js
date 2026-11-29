// 自毁式清理脚本：自动清空历史 Flutter Service Worker 残余缓存并强制刷新到最新 main.dart.js！
self.addEventListener('install', function () {
  self.skipWaiting();
});

self.addEventListener('activate', function (event) {
  event.waitUntil(
    caches.keys()
      .then(function (keys) {
        return Promise.all(keys.map(function (k) { return caches.delete(k); }));
      })
      .then(function () {
        return self.registration.unregister();
      })
      .then(function () {
        return self.clients.matchAll({ type: 'window' });
      })
      .then(function (clients) {
        clients.forEach(function (c) {
          try { c.navigate(c.url); } catch (_) {}
        });
      })
  );
});
