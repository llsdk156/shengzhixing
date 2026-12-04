/**
 * 声之形 · 全局持久化单例子引擎宿主 (`hand_engine_host.js`)
 * 1. window.__szxHandEngine:
 *    - 常驻顶层页面内存：在沟通/学习/教学/对战标签切换或 iframe 卸载重挂载时永不销毁 HandLandmarker，再次开启 <50ms 秒进！
 *    - IndexedDB 持久化二进制缓存 (szx-mediapipe-idb-v3)：完整缓存 hand_landmarker.task (7.5MB) + vision_wasm_internal.wasm (9MB)
 *      + vision_wasm_internal.js，自签名 HTTPS / 夸克浏览器重启后零流量 0.3s 本地直载！
 *    - 智能并发极速竞速：局域网/本地优先同源毫秒加载；公网 1Mbps 环境并发竞速高可用 CORS 加速源（彻底移除失效/无 CORS 源），
 *      绝不串行傻等超时！
 *    - 全局单调递增时间戳管线：跨 iframe 共享单实例 detectForVideo 绝不报 timestamp mismatch。
 * 2. window.__szxClipCache:
 *    - 为 AI 主播微片段提供 IndexedDB 持久化 Blob 缓存（上限 220 条），常用词二次零网络瞬间起手！
 */
(function () {
  'use strict';

  const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile|Quark|MiuiBrowser/i.test(navigator.userAgent || '');
  const IS_LOCAL = /^(localhost|127\.0\.0\.1|0\.0\.0\.0|192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(
    window.location.hostname || ''
  );

  // ======================== 轻量 IndexedDB 二进制缓存 ========================
  function openBinaryDB(dbName, storeName) {
    return new Promise((resolve) => {
      if (!('indexedDB' in window)) return resolve(null);
      try {
        const req = indexedDB.open(dbName, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(storeName)) {
            db.createObjectStore(storeName);
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
      } catch (_) {
        resolve(null);
      }
    });
  }

  async function idbGet(dbPromise, storeName, key) {
    const db = await dbPromise;
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(storeName, 'readonly');
        const req = tx.objectStore(storeName).get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => resolve(null);
      } catch (_) {
        resolve(null);
      }
    });
  }

  async function idbPut(dbPromise, storeName, key, val) {
    const db = await dbPromise;
    if (!db) return false;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(storeName, 'readwrite');
        tx.objectStore(storeName).put(val, key);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
      } catch (_) {
        resolve(false);
      }
    });
  }

  // ======================== 1. 数字人微片段持久化缓存 ========================
  const clipDbPromise = openBinaryDB('szx-clip-cache-v2', 'clips');
  const clipRamUrls = new Map();
  const clipPending = new Map();

  async function trimClipIdbIfNeeded() {
    const db = await clipDbPromise;
    if (!db) return;
    try {
      const tx = db.transaction('clips', 'readwrite');
      const store = tx.objectStore('clips');
      const keysReq = store.getAllKeys();
      keysReq.onsuccess = () => {
        const keys = keysReq.result || [];
        if (keys.length > 220) {
          for (let i = 0; i < keys.length - 180; i++) {
            store.delete(keys[i]);
          }
        }
      };
    } catch (_) {}
  }

  async function fetchClipBlobUrl(url) {
    if (!url) return null;
    if (clipRamUrls.has(url)) return clipRamUrls.get(url);
    if (clipPending.has(url)) return clipPending.get(url);

    const task = (async () => {
      try {
        // 1) 优先从 IndexedDB 秒读（跨刷新 0ms 网络延迟）
        const cachedBlob = await idbGet(clipDbPromise, 'clips', url);
        if (cachedBlob && cachedBlob.size > 1500) {
          const objUrl = URL.createObjectURL(cachedBlob);
          clipRamUrls.set(url, objUrl);
          return objUrl;
        }
      } catch (_) {}

      try {
        const resp = await fetch(url, { cache: 'force-cache' });
        if (!resp.ok) return null;
        const blob = await resp.blob();
        if (!blob || blob.size < 1500) return null;
        const objUrl = URL.createObjectURL(blob);
        if (clipRamUrls.size >= 200) {
          const firstKey = clipRamUrls.keys().next().value;
          const oldUrl = clipRamUrls.get(firstKey);
          clipRamUrls.delete(firstKey);
          try { if (oldUrl) URL.revokeObjectURL(oldUrl); } catch (_) {}
        }
        clipRamUrls.set(url, objUrl);
        // 异步落盘 IndexedDB，不阻塞播放
        idbPut(clipDbPromise, 'clips', url, blob).then(() => {
          if (Math.random() < 0.08) trimClipIdbIfNeeded();
        });
        return objUrl;
      } catch (_) {
        return null;
      } finally {
        clipPending.delete(url);
      }
    })();

    clipPending.set(url, task);
    return task;
  }

  window.__szxClipCache = {
    getSync(url) {
      return clipRamUrls.get(url) || null;
    },
    fetchBlobUrl: fetchClipBlobUrl,
  };

  // ======================== 2. 单例持久化手势识别引擎 ========================
  const modelDbPromise = openBinaryDB('szx-mediapipe-idb-v3', 'assets');
  const CACHE_KEY_MODEL = 'hand_landmarker_v1.task';

  const _curHref = window.location.href;
  const baseOrigin = _curHref.includes('/mediapipe/')
    ? new URL('./', _curHref).href
    : new URL('./mediapipe/', _curHref).href;

  // 检测浏览器是否支持 WebAssembly SIMD（与 MediaPipe 官方探针完全一致）
  let _simdPromise = null;
  function supportsWasmSimd() {
    if (!_simdPromise) {
      const probe = new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
      ]);
      _simdPromise = WebAssembly.instantiate(probe).then(() => true).catch(() => false);
    }
    return _simdPromise;
  }

  // 智能镜像表：绝不保留无 CORS 的 npmmirror 与超时失效的 hk.gh-proxy / ghfast！
  const MODEL_MIRRORS = IS_LOCAL
    ? [
        { url: baseOrigin + 'models/hand_landmarker.task', delayMs: 0 },
        { url: 'https://gh-proxy.org/https://github.com/llsdk156/shengzhixing/releases/download/v1.0.5/hand_landmarker.task', delayMs: 1800 },
      ]
    : [
        { url: 'https://gh-proxy.org/https://github.com/llsdk156/shengzhixing/releases/download/v1.0.5/hand_landmarker.task', delayMs: 0 },
        { url: 'https://gh-proxy.com/https://github.com/llsdk156/shengzhixing/releases/download/v1.0.5/hand_landmarker.task', delayMs: 350 },
        { url: baseOrigin + 'models/hand_landmarker.task', delayMs: 2600 },
      ];

  function buildWasmMirrors(variant, ext) {
    const file = `vision_${variant}.${ext}`;
    if (ext === 'js') {
      return IS_LOCAL
        ? [
            { url: baseOrigin + 'wasm/' + file, delayMs: 0 },
            { url: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/' + file, delayMs: 1500 },
          ]
        : [
            { url: baseOrigin + 'wasm/' + file, delayMs: 0 },
            { url: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/' + file, delayMs: 500 },
          ];
    }
    return IS_LOCAL
      ? [
          { url: baseOrigin + 'wasm/' + file, delayMs: 0 },
          { url: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/' + file, delayMs: 1500 },
        ]
      : [
          { url: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/' + file, delayMs: 0 },
          { url: 'https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/' + file, delayMs: 350 },
          { url: baseOrigin + 'wasm/' + file, delayMs: 2400 },
        ];
  }

  let _landmarker = null;
  let _loadPromise = null;
  let _lastDetectTs = 0;
  let _state = 'idle'; // idle | loading | ready | error
  let _progressPct = 0;
  let _progressText = '准备手势引擎...';
  const _listeners = new Set();

  function _notify(pct, text, state) {
    if (typeof pct === 'number') _progressPct = Math.max(0, Math.min(100, Math.round(pct)));
    if (text) _progressText = text;
    if (state) _state = state;
    for (const fn of _listeners) {
      try {
        fn({ state: _state, pct: _progressPct, text: _progressText });
      } catch (_) {}
    }
  }

  /**
   * 错峰并发竞速下载：最快返回合法二进制的镜像立即胜出并自动 abort 其他请求，
   * 彻底杜绝单节点挂死拖慢 12~24 秒！
   */
  function raceFetchBytes(mirrors, minBytes, onProgress) {
    return new Promise((resolve, reject) => {
      let settled = false;
      let activeCount = mirrors.length;
      const controllers = [];
      const timers = [];

      function abortAll(exceptCtrl) {
        for (const t of timers) clearTimeout(t);
        for (const c of controllers) {
          if (c !== exceptCtrl) {
            try { c.abort(); } catch (_) {}
          }
        }
      }

      function markFail() {
        activeCount -= 1;
        if (!settled && activeCount <= 0) {
          settled = true;
          reject(new Error('All mirrors failed'));
        }
      }

      mirrors.forEach((m) => {
        const ctrl = new AbortController();
        controllers.push(ctrl);

        const startFetch = async () => {
          if (settled) return;
          const timeoutId = setTimeout(() => {
            try { ctrl.abort(); } catch (_) {}
          }, 25000);
          timers.push(timeoutId);

          try {
            const resp = await fetch(m.url, { signal: ctrl.signal, cache: 'force-cache' });
            if (!resp.ok) {
              clearTimeout(timeoutId);
              markFail();
              return;
            }
            const total = Number(resp.headers.get('content-length') || 0);
            let bytes;
            if (resp.body && resp.body.getReader) {
              const reader = resp.body.getReader();
              const chunks = [];
              let loaded = 0;
              while (true) {
                if (settled) {
                  try { reader.cancel(); } catch (_) {}
                  clearTimeout(timeoutId);
                  return;
                }
                const { done, value } = await reader.read();
                if (done) break;
                chunks.push(value);
                loaded += value.byteLength;
                if (onProgress && total > 0) {
                  onProgress(Math.min(0.99, loaded / total), loaded, total);
                }
              }
              bytes = new Uint8Array(loaded);
              let off = 0;
              for (const c of chunks) {
                bytes.set(c, off);
                off += c.byteLength;
              }
            } else {
              bytes = new Uint8Array(await resp.arrayBuffer());
            }
            clearTimeout(timeoutId);
            if (settled) return;
            if (!bytes || bytes.byteLength < minBytes) {
              markFail();
              return;
            }
            settled = true;
            abortAll(ctrl);
            resolve(bytes);
          } catch (_) {
            clearTimeout(timeoutId);
            markFail();
          }
        };

        if (m.delayMs > 0) {
          const delayId = setTimeout(startFetch, m.delayMs);
          timers.push(delayId);
        } else {
          startFetch();
        }
      });
    });
  }

  async function getCachedOrFetchBytes(cacheKey, mirrors, minBytes, onProgress) {
    try {
      const hit = await idbGet(modelDbPromise, 'assets', cacheKey);
      if (hit && hit.byteLength >= minBytes) {
        if (onProgress) onProgress(1.0, hit.byteLength, hit.byteLength, true);
        return hit instanceof Uint8Array ? hit : new Uint8Array(hit);
      }
    } catch (_) {}

    const bytes = await raceFetchBytes(mirrors, minBytes, onProgress);
    // 异步持久化到 IndexedDB，永久本地秒开
    idbPut(modelDbPromise, 'assets', cacheKey, bytes).catch(() => {});
    return bytes;
  }

  async function _doInitialize() {
    if (_landmarker) return _landmarker;
    _notify(5, '正在准备本地手势引擎...', 'loading');

    const t0 = performance.now();
    let wasmFrac = 0;
    let modelFrac = 0;
    let bothCached = true;

    const updateBar = () => {
      const pct = Math.min(92, Math.round(10 + wasmFrac * 38 + modelFrac * 44));
      const label = bothCached
        ? '从本地缓存秒载手势引擎...'
        : `首次高速载入手势引擎 ${pct}%（载入后永久秒开）`;
      _notify(pct, label, 'loading');
    };

    const hasSimd = await supportsWasmSimd();
    const wasmVariant = hasSimd ? 'wasm_internal' : 'wasm_nosimd_internal';
    const cacheKeyWasmJs = `vision_${wasmVariant}_0.10.14.js`;
    const cacheKeyWasmBin = `vision_${wasmVariant}_0.10.14.wasm`;

    // 三路完全并行：vision_bundle.mjs (同源130KB) + WASM (IDB/CDN并发) + Model (IDB/CDN并发)
    const bundlePromise = import(baseOrigin + 'vision_bundle.mjs').catch(() =>
      import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs')
    );

    const wasmJsPromise = getCachedOrFetchBytes(cacheKeyWasmJs, buildWasmMirrors(wasmVariant, 'js'), 80000);
    const wasmBinPromise = getCachedOrFetchBytes(cacheKeyWasmBin, buildWasmMirrors(wasmVariant, 'wasm'), 3000000, (f, _l, _t, hit) => {
      if (!hit) bothCached = false;
      wasmFrac = Math.max(wasmFrac, f);
      updateBar();
    });
    const modelPromise = getCachedOrFetchBytes(CACHE_KEY_MODEL, MODEL_MIRRORS, 4000000, (f, _l, _t, hit) => {
      if (!hit) bothCached = false;
      modelFrac = Math.max(modelFrac, f);
      updateBar();
    });

    const [mod, wasmJsBytes, wasmBinBytes, modelBytes] = await Promise.all([
      bundlePromise,
      wasmJsPromise,
      wasmBinPromise,
      modelPromise,
    ]);

    _notify(95, '正在初始化五指骨骼识别器...', 'loading');

    // 直接通过本地 Blob URL 注入 WASM 与 Loader，彻底绕开 FilesetResolver 的二次联网拉取！
    const wasmLoaderUrl = URL.createObjectURL(new Blob([wasmJsBytes], { type: 'application/javascript' }));
    const wasmBinaryUrl = URL.createObjectURL(new Blob([wasmBinBytes], { type: 'application/wasm' }));
    const vision = {
      wasmLoaderPath: wasmLoaderUrl,
      wasmBinaryPath: wasmBinaryUrl,
    };

    const HandLandmarker = mod.HandLandmarker;
    const preferredDelegates = IS_MOBILE ? ['CPU'] : ['GPU', 'CPU'];
    let created = null;
    for (const del of preferredDelegates) {
      try {
        created = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetBuffer: modelBytes.slice(), delegate: del },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.48,
          minHandPresenceConfidence: 0.48,
          minTrackingConfidence: 0.48,
        });
        break;
      } catch (_) {
        created = null;
      }
    }

    // 释放临时 Blob URL（WASM 已编译驻留内存）
    try { URL.revokeObjectURL(wasmLoaderUrl); } catch (_) {}
    try { URL.revokeObjectURL(wasmBinaryUrl); } catch (_) {}

    if (!created) throw new Error('HandLandmarker creation failed');

    _landmarker = created;
    const elapsedMs = Math.round(performance.now() - t0);
    console.info(`[SZX-HandEngine] Ready in ${elapsedMs}ms (cached=${bothCached}, mobile=${IS_MOBILE})`);
    _notify(100, '手势识别引擎就绪', 'ready');
    return _landmarker;
  }

  function ensureReady(onProgress) {
    if (typeof onProgress === 'function') {
      _listeners.add(onProgress);
      onProgress({ state: _state, pct: _progressPct, text: _progressText });
    }
    if (_landmarker) {
      return Promise.resolve(_landmarker);
    }
    if (!_loadPromise) {
      _loadPromise = _doInitialize().catch((err) => {
        _loadPromise = null;
        _notify(0, '手势引擎加载受阻，点右侧重试', 'error');
        throw err;
      });
    }
    return _loadPromise;
  }

  window.__szxHandEngine = {
    isMobile: IS_MOBILE,
    getStatus() {
      return { state: _state, pct: _progressPct, text: _progressText, ready: !!_landmarker };
    },
    subscribe(fn) {
      if (typeof fn !== 'function') return () => {};
      _listeners.add(fn);
      fn(this.getStatus());
      return () => _listeners.delete(fn);
    },
    prewarm() {
      if (_landmarker || _loadPromise) return _loadPromise || Promise.resolve(_landmarker);
      return ensureReady().catch(() => null);
    },
    ensureReady,
    detectForVideo(videoEl, nowMs) {
      if (!_landmarker) return null;
      const ts = Math.max(_lastDetectTs + 1, Math.floor(nowMs || performance.now()));
      _lastDetectTs = ts;
      return _landmarker.detectForVideo(videoEl, ts);
    },
    async recover() {
      if (_landmarker) {
        try { _landmarker.close(); } catch (_) {}
        _landmarker = null;
      }
      _loadPromise = null;
      _state = 'idle';
      return ensureReady();
    },
  };
})();
