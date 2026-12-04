import 'dart:async';
import 'dart:js_interop';
import 'dart:math' as math;
import 'dart:ui_web' as ui_web;

import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

int _dhViewSeq = 0;

/// 全局微片段内存 Blob 缓存（优先复用 window.__szxClipCache 的 IndexedDB 持久化缓存，二次 0ms 零流量！）
final Map<String, String> _globalClipBlobCache = {};
final Map<String, Future<String?>> _globalClipBlobPending = {};

@JS('window.__szxClipCache.fetchBlobUrl')
external JSPromise<JSString?>? _jsFetchCachedClipBlob(JSString url);

@JS('window.__szxClipCache')
external JSObject? get _jsClipCacheObj;

@JS('window.__szxStageMetrics')
external set _jsStageMetrics(JSObject? obj);

Future<String?> _fetchBlobUrlCached(String url) {
  if (url.isEmpty) return Future.value(null);
  final hit = _globalClipBlobCache[url];
  if (hit != null && hit.isNotEmpty) return Future.value(hit);
  final existing = _globalClipBlobPending[url];
  if (existing != null) return existing;

  final fut = () async {
    try {
      // 1. 优先走 IndexedDB + RAM 二级持久化缓存（跨刷新 0.5ms 命中，1Mbps 零重复下载）
      if (_jsClipCacheObj != null) {
        final jsProm = _jsFetchCachedClipBlob(url.toJS);
        if (jsProm != null) {
          final res = await jsProm.toDart;
          final objUrl = res?.toDart;
          if (objUrl != null && objUrl.isNotEmpty) {
            _globalClipBlobCache[url] = objUrl;
            return objUrl;
          }
        }
      }

      // 2. 兜底直拉并缓存到内存 Blob
      final resp = await web.window.fetch(url.toJS).toDart;
      if (!resp.ok) return null;
      final blob = await resp.blob().toDart;
      final objUrl = web.URL.createObjectURL(blob);
      if (_globalClipBlobCache.length >= 200) {
        final oldestKey = _globalClipBlobCache.keys.first;
        final oldestVal = _globalClipBlobCache.remove(oldestKey);
        if (oldestVal != null) {
          try {
            web.URL.revokeObjectURL(oldestVal);
          } catch (_) {}
        }
      }
      _globalClipBlobCache[url] = objUrl;
      return objUrl;
    } catch (_) {
      return null;
    } finally {
      _globalClipBlobPending.remove(url);
    }
  }();
  _globalClipBlobPending[url] = fut;
  return fut;
}

/// 2D 原创 AI 手语主播「零空白、真叠画、连贯无缝」画布渲染器（V11 Zero-Gap Overlap Engine）：
/// - Layer 0：0ms 永驻首帧无损底图 (`poster.png`)；
/// - Layer 1：内存 Blob 循环待机呼吸影像 (`idle.mp4`)；
/// - Layer 2a：离屏定格保底画布 (`_holdCanvas`) —— 词间切槽/解码瞬间数学级杜绝任何 1 帧白屏或掉回待机！
/// - Layer 2b+2c：双槽位「提前 220ms 并行预起播 + 180ms 平滑交叉叠画」：
///   - 严格按词序 1→2→3 串行高优预取 + IndexedDB 永久缓存，彻底解决 1Mbps 多词互抢带宽导致卡顿；
///   - 绝不对已就绪槽位误触 `currentTime = 0`（消除安卓夸克 `seeking=true` 200~500ms 空白黑洞）；
///   - 下一个词真正在后台解码出第 0 帧并开始运动后才切入 180ms smoothstep 叠画，双手自然连贯流动，零停顿、零空白期！
Widget buildDigitalHumanStage({
  required String idleUrl,
  String? activeVideoUrl,
  List<Map<String, dynamic>>? clipQueue,
  double playbackRate = 1.0,
  bool loop = false,
  int replayToken = 0,
  void Function(double currentSec)? onTimeUpdate,
  void Function(int glossIndex)? onClipIndexChanged,
  VoidCallback? onPlaybackDone,
}) {
  return _WebDigitalHumanStage(
    idleUrl: idleUrl,
    activeVideoUrl: activeVideoUrl,
    clipQueue: clipQueue,
    playbackRate: playbackRate,
    loop: loop,
    replayToken: replayToken,
    onTimeUpdate: onTimeUpdate,
    onClipIndexChanged: onClipIndexChanged,
    onPlaybackDone: onPlaybackDone,
  );
}

class _WebDigitalHumanStage extends StatefulWidget {
  final String idleUrl;
  final String? activeVideoUrl;
  final List<Map<String, dynamic>>? clipQueue;
  final double playbackRate;
  final bool loop;
  final int replayToken;
  final void Function(double currentSec)? onTimeUpdate;
  final void Function(int glossIndex)? onClipIndexChanged;
  final VoidCallback? onPlaybackDone;

  const _WebDigitalHumanStage({
    required this.idleUrl,
    this.activeVideoUrl,
    this.clipQueue,
    required this.playbackRate,
    required this.loop,
    required this.replayToken,
    this.onTimeUpdate,
    this.onClipIndexChanged,
    this.onPlaybackDone,
  });

  @override
  State<_WebDigitalHumanStage> createState() => _WebDigitalHumanStageState();
}

class _WebDigitalHumanStageState extends State<_WebDigitalHumanStage> {
  static const String _studioHex = '#F5F5F0';
  static const double _prerollLeadSec = 0.22; // 提前 220ms 并行预起播下一词，让双词同时运动衔接
  static const double _blendDurationMs = 180.0; // 180ms smoothstep 柔和交叉叠画

  late final String _viewType;
  web.HTMLDivElement? _hostEl;
  web.HTMLCanvasElement? _canvasEl;
  web.CanvasRenderingContext2D? _ctx;
  web.HTMLCanvasElement? _holdCanvas;
  web.CanvasRenderingContext2D? _holdCtx;
  bool _hasHoldFrame = false;

  web.HTMLDivElement? _hiddenBin;
  web.HTMLImageElement? _posterImg;
  web.HTMLVideoElement? _idleEl;
  web.HTMLVideoElement? _slotA;
  web.HTMLVideoElement? _slotB;

  String _loadedActiveUrl = '';
  bool _activeVisible = false;
  double _activeAlpha = 0.0;
  int _rafId = 0;
  bool _disposed = false;
  double _lastReportedSec = -1.0;

  // Ping-Pong 零空白叠画队列状态
  List<Map<String, dynamic>> _queue = const [];
  String _queueSignature = '';
  int _queueRunId = 0;
  int _queueIdx = -1;
  int _activeSlot = 0; // 0 => _slotA, 1 => _slotB
  double _slotBlend = 1.0; // 0..1，仅在 curSlot 真正有画面后才平滑推进！
  double _blendStartMs = 0.0;
  int _preloadedForIdx = -1;
  int _preloadedSlotId = -1;
  int _prerollingIdx = -1;
  double _prerollStartMs = 0.0;
  int _pendingLookaheadIdx = -1; // 等上一词完全淡出 (_slotBlend>=0.995) 后再回收槽位预载下一词
  bool _advancing = false;
  web.EventListener? _unlockListener;

  // 运行期可观测零空白指标（供 E2E 自动化验证）
  int _metricFrames = 0;
  int _metricBlankFrames = 0;
  int _metricTransitions = 0;
  double _metricMaxSwapWaitMs = 0.0;

  web.HTMLVideoElement? get _curSlotEl => _activeSlot == 0 ? _slotA : _slotB;
  web.HTMLVideoElement? get _prevSlotEl => _activeSlot == 0 ? _slotB : _slotA;

  String _derivePosterUrl(String idleUrl) {
    if (idleUrl.endsWith('/idle.mp4')) {
      return '${idleUrl.substring(0, idleUrl.length - '/idle.mp4'.length)}/poster.png';
    }
    return idleUrl.replaceFirst('idle.mp4', 'poster.png');
  }

  String _computeQueueSig(List<Map<String, dynamic>>? q) {
    if (q == null || q.isEmpty) return '';
    return q.map((e) => '${e['gloss_index']}:${e['url']}').join('|');
  }

  bool _isVideoDrawable(web.HTMLVideoElement? v) {
    return v != null && v.readyState >= 2 && v.videoWidth > 0 && !v.seeking;
  }

  void _captureHoldFrom(web.HTMLVideoElement? src) {
    final hc = _holdCanvas;
    final hctx = _holdCtx;
    if (hc == null || hctx == null || !_isVideoDrawable(src)) return;
    final vw = src!.videoWidth;
    final vh = src.videoHeight;
    if (hc.width != vw || hc.height != vh) {
      hc.width = vw;
      hc.height = vh;
    }
    try {
      hctx.drawImage(src, 0, 0, vw.toDouble(), vh.toDouble());
      _hasHoldFrame = true;
    } catch (_) {}
  }

  void _publishMetrics() {
    try {
      _jsStageMetrics = <String, Object>{
        'frames': _metricFrames,
        'blankFrames': _metricBlankFrames,
        'transitions': _metricTransitions,
        'maxSwapWaitMs': _metricMaxSwapWaitMs.round(),
        'queueIdx': _queueIdx,
        'queueLen': _queue.length,
      }.jsify() as JSObject?;
    } catch (_) {}
  }

  web.HTMLVideoElement _createDecoderVideo({required bool loop}) {
    final v = web.HTMLVideoElement()
      ..muted = true
      ..autoplay = false
      ..loop = loop
      ..playsInline = true
      ..controls = false
      ..preload = 'auto'
      ..crossOrigin = 'anonymous'
      ..style.width = '4px'
      ..style.height = '4px'
      ..style.display = 'block';
    v.setAttribute('muted', '');
    v.setAttribute('playsinline', '');
    v.setAttribute('webkit-playsinline', 'true');
    v.setAttribute('x5-playsinline', 'true');
    v.setAttribute('x5-video-player-type', 'h5');
    v.setAttribute('disableRemotePlayback', 'true');
    v.setAttribute('controlslist', 'nodownload nofullscreen noremoteplayback');
    return v;
  }

  void _pokePlay(web.HTMLVideoElement? el) {
    if (el == null || _disposed) return;
    try {
      el.muted = true;
      el.play().toDart.catchError((_) => null);
    } catch (_) {}
  }

  Future<void> _loadPosterIntoMemoryBlob(String idleUrl) async {
    final posterUrl = _derivePosterUrl(idleUrl);
    final blobUrl = await _fetchBlobUrlCached(posterUrl);
    final poster = _posterImg;
    if (poster == null || _disposed) return;
    poster.src = blobUrl ?? posterUrl;
  }

  Future<void> _loadIdleIntoMemoryBlob(String url) async {
    final blobUrl = await _fetchBlobUrlCached(url);
    final idle = _idleEl;
    if (idle == null || _disposed) return;
    idle.src = blobUrl ?? url;
    idle.load();
    _pokePlay(idle);
  }

  @override
  void initState() {
    super.initState();
    _viewType = 'shengzhixing-digital-human-canvas-${++_dhViewSeq}';

    ui_web.platformViewRegistry.registerViewFactory(_viewType, (int viewId) {
      final host = web.HTMLDivElement()
        ..style.position = 'relative'
        ..style.width = '100%'
        ..style.height = '100%'
        ..style.backgroundColor = _studioHex
        ..style.overflow = 'hidden'
        ..style.userSelect = 'none'
        ..style.pointerEvents = 'none';

      final canvas = web.HTMLCanvasElement()
        ..style.position = 'absolute'
        ..style.inset = '0'
        ..style.width = '100%'
        ..style.height = '100%'
        ..style.display = 'block'
        ..style.backgroundColor = _studioHex
        ..style.pointerEvents = 'none';

      final holdCanvas = web.HTMLCanvasElement()
        ..width = 576
        ..height = 576;

      final hiddenBin = web.HTMLDivElement()
        ..style.position = 'fixed'
        ..style.right = '0'
        ..style.bottom = '0'
        ..style.width = '4px'
        ..style.height = '4px'
        ..style.opacity = '0.001'
        ..style.overflow = 'hidden'
        ..style.pointerEvents = 'none'
        ..style.zIndex = '-1';

      final poster = web.HTMLImageElement()..crossOrigin = 'anonymous';
      final cachedPosterBlob = _globalClipBlobCache[_derivePosterUrl(widget.idleUrl)];
      if (cachedPosterBlob != null) {
        poster.src = cachedPosterBlob;
      }

      final idle = _createDecoderVideo(loop: true);
      final slotA = _createDecoderVideo(loop: widget.loop)
        ..defaultPlaybackRate = widget.playbackRate
        ..playbackRate = widget.playbackRate;
      final slotB = _createDecoderVideo(loop: false)
        ..defaultPlaybackRate = widget.playbackRate
        ..playbackRate = widget.playbackRate;

      idle.addEventListener('canplay', ((web.Event _) => _pokePlay(idle)).toJS);

      void bindSlotEvents(web.HTMLVideoElement slot, int slotId) {
        slot.addEventListener(
          'canplay',
          ((web.Event _) {
            if (_disposed) return;
            if (_queue.isEmpty && slotId == 0 && _loadedActiveUrl.isNotEmpty) {
              slot.playbackRate = widget.playbackRate;
              _activeVisible = true;
              _pokePlay(slot);
            }
          }).toJS,
        );

        slot.addEventListener(
          'timeupdate',
          ((web.Event _) {
            if (_disposed || !_activeVisible) return;
            if (_queue.isEmpty && slotId == 0) {
              final sec = slot.currentTime;
              if ((sec - _lastReportedSec).abs() >= 0.03) {
                _lastReportedSec = sec;
                widget.onTimeUpdate?.call(sec);
              }
            }
          }).toJS,
        );

        slot.addEventListener(
          'ended',
          ((web.Event _) {
            if (_disposed) return;
            if (_queue.isNotEmpty) {
              if (_activeSlot == slotId) {
                _captureHoldFrom(slot);
                _advanceQueueFallback();
              }
            } else if (slotId == 0 && !widget.loop) {
              _activeVisible = false;
              widget.onPlaybackDone?.call();
            }
          }).toJS,
        );
      }

      bindSlotEvents(slotA, 0);
      bindSlotEvents(slotB, 1);

      _unlockListener = ((web.Event _) {
        if (_disposed) return;
        if (idle.paused) _pokePlay(idle);
        final cur = _curSlotEl;
        if (_activeVisible && cur != null && cur.paused && !cur.ended) {
          _pokePlay(cur);
        }
      }).toJS;
      web.window.addEventListener('pointerdown', _unlockListener);

      hiddenBin.appendChild(idle);
      hiddenBin.appendChild(slotA);
      hiddenBin.appendChild(slotB);
      web.document.body?.appendChild(hiddenBin);
      host.appendChild(canvas);

      _hostEl = host;
      _canvasEl = canvas;
      _ctx = canvas.getContext('2d') as web.CanvasRenderingContext2D?;
      _holdCanvas = holdCanvas;
      _holdCtx = holdCanvas.getContext('2d') as web.CanvasRenderingContext2D?;
      _hiddenBin = hiddenBin;
      _posterImg = poster;
      _idleEl = idle;
      _slotA = slotA;
      _slotB = slotB;

      _loadPosterIntoMemoryBlob(widget.idleUrl);
      _loadIdleIntoMemoryBlob(widget.idleUrl);

      final initQueue = widget.clipQueue;
      if (initQueue != null && initQueue.isNotEmpty) {
        _startQueuePlayback(initQueue);
      } else if (widget.activeVideoUrl != null && widget.activeVideoUrl!.isNotEmpty) {
        _loadSingleActiveVideo(widget.activeVideoUrl!);
      }
      _scheduleFrame();
      return host;
    });
  }

  /// 严格按词序 1->2->3->... 串行预取，杜绝 1Mbps 下多词并发互抢带宽导致下一词饥饿！
  Future<void> _runPriorityPrefetch(List<Map<String, dynamic>> queue, int runId, int startIdx) async {
    for (int i = startIdx; i < queue.length; i++) {
      if (_disposed || runId != _queueRunId) return;
      final u = queue[i]['url']?.toString() ?? '';
      if (u.isEmpty) continue;
      await _fetchBlobUrlCached(u);
    }
  }

  Future<void> _preloadSlotForQueueIndex(int qIdx, int targetSlot, int runId) async {
    if (_disposed || runId != _queueRunId) return;
    if (qIdx < 0 || qIdx >= _queue.length) return;
    final url = _queue[qIdx]['url']?.toString() ?? '';
    if (url.isEmpty) return;

    final blobUrl = await _fetchBlobUrlCached(url);
    if (_disposed || runId != _queueRunId) return;
    // 防竞争：如果此刻该槽位已被切换为当前播放槽位，绝不覆盖！
    if (targetSlot == _activeSlot) return;

    final el = targetSlot == 0 ? _slotA : _slotB;
    if (el == null) return;
    final resolvedSrc = blobUrl ?? url;
    el.pause();
    el.loop = false;
    el.defaultPlaybackRate = widget.playbackRate;
    el.playbackRate = widget.playbackRate;
    if (el.src != resolvedSrc) {
      el.src = resolvedSrc;
      el.load();
    } else if (el.currentTime > 0.04) {
      try {
        el.currentTime = 0;
      } catch (_) {}
    }
    _preloadedForIdx = qIdx;
    _preloadedSlotId = targetSlot;
  }

  Future<void> _startQueuePlayback(List<Map<String, dynamic>> queue) async {
    if (queue.isEmpty) return;
    // 若上一句刚播完紧接下一句，先保留最后一帧在 _holdCanvas 避免闪回待机！
    if (_activeVisible) {
      _captureHoldFrom(_curSlotEl);
    }
    _loadedActiveUrl = '';
    _queue = List<Map<String, dynamic>>.from(queue);
    _queueSignature = _computeQueueSig(_queue);
    final runId = ++_queueRunId;
    _queueIdx = 0;
    _activeSlot = 0;
    _slotBlend = _hasHoldFrame ? 0.0 : 1.0;
    _blendStartMs = web.window.performance.now();
    _preloadedForIdx = -1;
    _preloadedSlotId = -1;
    _prerollingIdx = -1;
    _pendingLookaheadIdx = -1;
    _advancing = false;

    final firstUrl = _queue[0]['url']?.toString() ?? '';
    final firstGlossIdx = (_queue[0]['gloss_index'] as num?)?.toInt() ?? 0;

    // 仅先并发拉取第 0 词与第 1 词（确保 0->1 衔接零等待），第 2 词起严格按序串行预取不抢带宽！
    final firstFut = _fetchBlobUrlCached(firstUrl);
    if (_queue.length > 1) {
      final secondUrl = _queue[1]['url']?.toString() ?? '';
      if (secondUrl.isNotEmpty) {
        unawaited(_fetchBlobUrlCached(secondUrl).then((_) {
          if (!_disposed && runId == _queueRunId && _queue.length > 2) {
            _runPriorityPrefetch(_queue, runId, 2);
          }
        }));
      }
    }

    final firstBlob = await firstFut;
    if (_disposed || runId != _queueRunId) return;

    final slotA = _slotA;
    if (slotA == null) return;
    slotA.pause();
    slotA.loop = _queue.length == 1 && widget.loop;
    slotA.defaultPlaybackRate = widget.playbackRate;
    slotA.playbackRate = widget.playbackRate;
    slotA.src = firstBlob ?? firstUrl;
    slotA.load();
    _activeVisible = true;
    widget.onClipIndexChanged?.call(firstGlossIdx);
    _pokePlay(slotA);

    // 第 0 词刚起播的同时，立刻把第 1 词装入 _slotB 待命！
    if (_queue.length > 1) {
      unawaited(_preloadSlotForQueueIndex(1, 1, runId));
    }
  }

  /// 真正提交槽位切换：仅在下一词已解码出真实像素后才调用，零空白、180ms 双词同时运动叠画！
  void _commitSlotSwap(int nextIdx, int nextSlot, double nowMs) {
    final prevEl = _curSlotEl;
    _captureHoldFrom(prevEl);

    if (_prerollStartMs > 0) {
      final waitMs = nowMs - _prerollStartMs;
      if (waitMs > _metricMaxSwapWaitMs) _metricMaxSwapWaitMs = waitMs;
    }
    _metricTransitions += 1;

    _queueIdx = nextIdx;
    _activeSlot = nextSlot;
    _slotBlend = 0.0;
    _blendStartMs = nowMs;
    _preloadedForIdx = -1;
    _preloadedSlotId = -1;
    _prerollingIdx = -1;
    _prerollStartMs = 0.0;

    final glossIdx = (_queue[nextIdx]['gloss_index'] as num?)?.toInt() ?? 0;
    widget.onClipIndexChanged?.call(glossIdx);

    // 记录再下一个词索引：严格等到本次 180ms 交叉淡入彻底完成 (_slotBlend >= 0.995) 后才回收 prevEl 预载，
    // 彻底杜绝 90ms 盲目定时器抽走正在淡出的上一词导致闪白！
    final lookaheadIdx = nextIdx + 1 < _queue.length ? nextIdx + 1 : (widget.loop ? 0 : -1);
    _pendingLookaheadIdx = lookaheadIdx;
  }

  /// 提前 220ms 启动下一词后台预起播（预热安卓 MediaCodec 解码器，消除 0ms 切槽黑洞！）
  void _startNextSlotPreroll(int nextIdx, int nextSlot, double nowMs) {
    if (_prerollingIdx == nextIdx) return;
    final nxt = nextSlot == 0 ? _slotA : _slotB;
    if (nxt == null) return;
    _prerollingIdx = nextIdx;
    _prerollStartMs = nowMs;
    nxt.loop = false;
    nxt.defaultPlaybackRate = widget.playbackRate;
    nxt.playbackRate = widget.playbackRate;
    // 关键：仅当 currentTime > 0.04s 才归零！对刚 load() 完的新视频绝不重复设 currentTime=0，
    // 否则安卓夸克/Chrome 会立即置 seeking=true 导致 200~400ms 空白停滞！
    if (nxt.currentTime > 0.04) {
      try {
        nxt.currentTime = 0;
      } catch (_) {}
    }
    _pokePlay(nxt);
  }

  /// 兜底推进（仅当网络极慢、上一词 ended 时下一词尚未完成预起播时触发）：
  /// 期间由 _holdCanvas 稳稳托住上一词末帧，绝不闪白也不掉回待机！
  Future<void> _advanceQueueFallback() async {
    if (_disposed || _queue.isEmpty || _advancing) return;
    _advancing = true;
    final runId = _queueRunId;
    final startWaitMs = web.window.performance.now();

    try {
      int nextIdx = _queueIdx + 1;
      if (nextIdx >= _queue.length) {
        if (widget.loop) {
          nextIdx = 0;
        } else {
          _activeVisible = false;
          _hasHoldFrame = false;
          widget.onPlaybackDone?.call();
          return;
        }
      }

      final nextSlot = 1 - _activeSlot;
      final nextEl = nextSlot == 0 ? _slotA : _slotB;
      if (nextEl == null) return;

      // 如果已经在预起播且已就绪，直接无缝提交！
      if (_prerollingIdx == nextIdx && _isVideoDrawable(nextEl)) {
        _commitSlotSwap(nextIdx, nextSlot, web.window.performance.now());
        return;
      }

      if (_preloadedForIdx != nextIdx || _preloadedSlotId != nextSlot) {
        final url = _queue[nextIdx]['url']?.toString() ?? '';
        final blobUrl = await _fetchBlobUrlCached(url);
        if (_disposed || runId != _queueRunId) return;
        nextEl.pause();
        nextEl.loop = false;
        nextEl.defaultPlaybackRate = widget.playbackRate;
        nextEl.playbackRate = widget.playbackRate;
        nextEl.src = blobUrl ?? url;
        nextEl.load();
      } else {
        nextEl.loop = false;
        nextEl.defaultPlaybackRate = widget.playbackRate;
        nextEl.playbackRate = widget.playbackRate;
        if (nextEl.currentTime > 0.04) {
          try {
            nextEl.currentTime = 0;
          } catch (_) {}
        }
      }

      _pokePlay(nextEl);

      // 等待最多 450ms 直到下一词真正解码出第 0 帧（期间 _holdCanvas 持续托底，0 空白！）
      final deadline = web.window.performance.now() + 450.0;
      while (!_disposed && runId == _queueRunId && !_isVideoDrawable(nextEl)) {
        if (web.window.performance.now() >= deadline) break;
        await Future<void>.delayed(const Duration(milliseconds: 16));
      }
      if (_disposed || runId != _queueRunId) return;

      _prerollStartMs = startWaitMs;
      _commitSlotSwap(nextIdx, nextSlot, web.window.performance.now());
    } finally {
      _advancing = false;
    }
  }

  void _scheduleFrame() {
    if (_disposed) return;
    _rafId = web.window.requestAnimationFrame(
      ((num ts) {
        if (_disposed) return;
        _renderFrame(ts.toDouble());
        _scheduleFrame();
      }).toJS,
    );
  }

  void _drawFittedSource(
    web.CanvasRenderingContext2D ctx,
    web.CanvasImageSource src,
    double vw,
    double vh,
    double cw,
    double ch,
    double alpha,
    bool drawFeather,
  ) {
    if (vw <= 0 || vh <= 0 || alpha <= 0.004) return;
    final scale = math.min(cw / vw, ch / vh);
    final dw = vw * scale;
    final dh = vh * scale;
    final dx = (cw - dw) * 0.5;
    final dy = ch - dh;

    ctx.save();
    ctx.globalAlpha = alpha.clamp(0.0, 1.0);
    try {
      ctx.drawImage(src, dx, dy, dw, dh);
    } catch (_) {}
    ctx.restore();

    if (drawFeather && dx > 2.0 && alpha > 0.2) {
      final feather = math.min(18.0, dw * 0.06);
      final leftGrad = ctx.createLinearGradient(dx - 1, 0, dx + feather, 0)
        ..addColorStop(0.0, 'rgba(245, 245, 240, 1)')
        ..addColorStop(1.0, 'rgba(245, 245, 240, 0)');
      ctx.fillStyle = leftGrad;
      ctx.fillRect(dx - 1, dy, feather + 1, dh);

      final rightGrad = ctx.createLinearGradient(dx + dw - feather, 0, dx + dw + 1, 0)
        ..addColorStop(0.0, 'rgba(245, 245, 240, 0)')
        ..addColorStop(1.0, 'rgba(245, 245, 240, 1)');
      ctx.fillStyle = rightGrad;
      ctx.fillRect(dx + dw - feather, dy, feather + 1, dh);
    }
  }

  void _renderFrame(double nowMs) {
    final host = _hostEl;
    final canvas = _canvasEl;
    final ctx = _ctx;
    if (host == null || canvas == null || ctx == null) return;

    final rect = host.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;

    // 1. 提前 220ms 启动下一词后台预起播 + 检测到真实帧产出即无缝叠画切槽！
    if (_activeVisible && _queue.length > 1 && !_advancing) {
      final cur = _curSlotEl;
      final nextSlot = 1 - _activeSlot;
      final nxt = _prevSlotEl;
      final hasMore = (_queueIdx + 1 < _queue.length) || widget.loop;
      if (hasMore && cur != null && nxt != null) {
        final nextIdx = (_queueIdx + 1 < _queue.length) ? (_queueIdx + 1) : 0;
        if (!cur.paused && cur.duration.isFinite && cur.duration > 0.15) {
          final rem = (cur.duration - cur.currentTime) / math.max(0.5, widget.playbackRate);
          if (rem <= _prerollLeadSec && _preloadedForIdx == nextIdx && _preloadedSlotId == nextSlot && nxt.readyState >= 2) {
            _startNextSlotPreroll(nextIdx, nextSlot, nowMs);
          }
        }
        // 一旦预起播中的下一词已真正产出可绘制像素，立刻提交无缝交叉叠画！
        if (_prerollingIdx == nextIdx && _isVideoDrawable(nxt)) {
          final startedMoving = !nxt.paused && (nxt.currentTime > 0.004 || (nowMs - _prerollStartMs) >= 110.0);
          final curAlmostDone = cur.ended || (cur.duration.isFinite && (cur.duration - cur.currentTime) <= 0.05);
          if (startedMoving || curAlmostDone) {
            _commitSlotSwap(nextIdx, nextSlot, nowMs);
          }
        }
      }
    }

    final dpr = math.min(2.0, math.max(1.0, web.window.devicePixelRatio.toDouble()));
    final targetW = (rect.width * dpr).round();
    final targetH = (rect.height * dpr).round();
    if (canvas.width != targetW || canvas.height != targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    final poster = _posterImg;
    final idle = _idleEl;
    final curSlot = _curSlotEl;
    final prevSlot = _prevSlotEl;

    final hasPoster = poster != null && poster.complete && poster.naturalWidth > 0;
    final hasIdle = _isVideoDrawable(idle);
    final hasCur = _isVideoDrawable(curSlot);
    final hasPrev = _isVideoDrawable(prevSlot);

    if (!hasPoster && !hasIdle && !hasCur && !hasPrev && !_hasHoldFrame) return;

    final cw = canvas.width.toDouble();
    final ch = canvas.height.toDouble();

    // 关键修复：只要正在播句子 (_activeVisible)，绝不因瞬时切槽解码把 _activeAlpha 降回 0（彻底消除闪回待机垂手）！
    final canPaintActive = hasCur || hasPrev || _hasHoldFrame;
    final targetAlpha = (_activeVisible && canPaintActive) ? 1.0 : 0.0;
    if ((targetAlpha - _activeAlpha).abs() < 0.05) {
      _activeAlpha = targetAlpha;
    } else {
      _activeAlpha += (targetAlpha - _activeAlpha) * 0.34;
    }

    // 关键修复：仅当 curSlot 真正拥有可绘制像素 (hasCur) 时才推进交叉淡入进度，否则 100% 稳住上一词画面！
    if (_slotBlend < 1.0 && hasCur) {
      final elapsed = math.max(0.0, nowMs - _blendStartMs);
      final t = (elapsed / _blendDurationMs).clamp(0.0, 1.0);
      _slotBlend = t;
    }

    // 本次叠画完全结束后，才安全回收已淡出的 prevSlot 去预载下一个词！
    if (_pendingLookaheadIdx >= 0 && _slotBlend >= 0.995 && hasCur) {
      final lookIdx = _pendingLookaheadIdx;
      _pendingLookaheadIdx = -1;
      final freeSlot = 1 - _activeSlot;
      final runId = _queueRunId;
      unawaited(_preloadSlotForQueueIndex(lookIdx, freeSlot, runId));
    }

    // Smoothstep 缓动曲线，交叉过渡如电影溶画般柔和自然
    final smoothBlend = _slotBlend * _slotBlend * (3.0 - 2.0 * _slotBlend);

    ctx.globalAlpha = 1.0;
    ctx.fillStyle = _studioHex.toJS;
    ctx.fillRect(0, 0, cw, ch);

    bool drewOpaqueActive = false;
    bool drewAnything = false;

    // 计算当前是否能被活动层 100% 严密覆盖（若不能，则保留底层 poster/idle 防白屏兜底！）
    final activeFullyCovers = _activeAlpha >= 0.995 &&
        ((hasCur && (_queue.isEmpty || smoothBlend >= 0.995)) ||
            (_hasHoldFrame) ||
            (_queue.isNotEmpty && hasPrev && _pendingLookaheadIdx >= 0));

    // Layer 0：0.0px 首帧无损底图永驻兜底
    if (hasPoster && !activeFullyCovers) {
      _drawFittedSource(
        ctx,
        poster,
        poster.naturalWidth.toDouble(),
        poster.naturalHeight.toDouble(),
        cw,
        ch,
        1.0,
        !hasIdle,
      );
      drewAnything = true;
    }
    // Layer 1：内存 Blob 待机呼吸影像
    if (hasIdle && !activeFullyCovers) {
      _drawFittedSource(
        ctx,
        idle!,
        idle.videoWidth.toDouble(),
        idle.videoHeight.toDouble(),
        cw,
        ch,
        1.0,
        true,
      );
      drewAnything = true;
    }

    // Layer 2：零空白三明治叠画（_holdCanvas 保底 -> prevSlot 尾段余韵 -> curSlot 平滑溶入）
    if (_activeAlpha > 0.005) {
      final needBackdrop = !hasCur || (_queue.isNotEmpty && smoothBlend < 0.995);

      if (needBackdrop && _hasHoldFrame && _holdCanvas != null) {
        _drawFittedSource(
          ctx,
          _holdCanvas!,
          _holdCanvas!.width.toDouble(),
          _holdCanvas!.height.toDouble(),
          cw,
          ch,
          _activeAlpha,
          true,
        );
        drewAnything = true;
        if (_activeAlpha >= 0.995) drewOpaqueActive = true;
      }

      // 只要 prevSlot 还没被回收预载下一词，就绘制 prevSlot（让上一词继续走完最后 180ms 动作！）
      if (needBackdrop && _queue.isNotEmpty && hasPrev && _preloadedSlotId != (1 - _activeSlot)) {
        _drawFittedSource(
          ctx,
          prevSlot!,
          prevSlot.videoWidth.toDouble(),
          prevSlot.videoHeight.toDouble(),
          cw,
          ch,
          _activeAlpha,
          true,
        );
        drewAnything = true;
        if (_activeAlpha >= 0.995) drewOpaqueActive = true;
      }

      if (hasCur) {
        final curAlpha = _activeAlpha * (_queue.isNotEmpty ? smoothBlend : 1.0);
        if (curAlpha > 0.005) {
          _drawFittedSource(
            ctx,
            curSlot!,
            curSlot.videoWidth.toDouble(),
            curSlot.videoHeight.toDouble(),
            cw,
            ch,
            curAlpha,
            true,
          );
          drewAnything = true;
          if (curAlpha >= 0.995) {
            drewOpaqueActive = true;
            _captureHoldFrom(curSlot);
          }
        }
      }
    }

    _metricFrames += 1;
    if (!drewAnything || (_activeVisible && !drewOpaqueActive && !hasPoster && !hasIdle)) {
      _metricBlankFrames += 1;
    }
    if (_metricFrames % 15 == 0) {
      _publishMetrics();
    }
  }

  Future<void> _loadSingleActiveVideo(String url) async {
    _queue = const [];
    _queueSignature = '';
    final runId = ++_queueRunId;
    _activeSlot = 0;
    _slotBlend = 1.0;
    _preloadedForIdx = -1;
    _preloadedSlotId = -1;
    _prerollingIdx = -1;
    _pendingLookaheadIdx = -1;

    final el = _slotA;
    if (el == null) return;
    _loadedActiveUrl = url;
    _lastReportedSec = -1.0;
    final blobUrl = await _fetchBlobUrlCached(url);
    if (_disposed || runId != _queueRunId) return;
    el.loop = widget.loop;
    el.defaultPlaybackRate = widget.playbackRate;
    el.playbackRate = widget.playbackRate;
    el.src = blobUrl ?? url;
    el.load();
    _pokePlay(el);
  }

  @override
  void didUpdateWidget(covariant _WebDigitalHumanStage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.idleUrl != widget.idleUrl && widget.idleUrl.isNotEmpty) {
      _loadPosterIntoMemoryBlob(widget.idleUrl);
      _loadIdleIntoMemoryBlob(widget.idleUrl);
    }

    if (oldWidget.playbackRate != widget.playbackRate) {
      for (final el in [_slotA, _slotB]) {
        if (el != null) {
          el.defaultPlaybackRate = widget.playbackRate;
          el.playbackRate = widget.playbackRate;
        }
      }
    }

    final nextQueue = widget.clipQueue;
    final nextQueueSig = _computeQueueSig(nextQueue);

    if (nextQueue != null && nextQueue.isNotEmpty) {
      if (nextQueueSig != _queueSignature || oldWidget.replayToken != widget.replayToken) {
        _startQueuePlayback(nextQueue);
      }
      return;
    }

    // 队列清空 -> 平滑淡回待机态
    if (_queue.isNotEmpty && (nextQueue == null || nextQueue.isEmpty)) {
      _queue = const [];
      _queueSignature = '';
      _queueRunId++;
      _activeVisible = false;
      _hasHoldFrame = false;
      _prerollingIdx = -1;
      _pendingLookaheadIdx = -1;
      _slotA?.pause();
      _slotB?.pause();
    }

    final active = _slotA;
    if (active == null) return;
    if (oldWidget.loop != widget.loop) {
      active.loop = widget.loop;
    }

    final nextUrl = widget.activeVideoUrl ?? '';
    if (nextUrl.isNotEmpty && nextUrl != _loadedActiveUrl) {
      _loadSingleActiveVideo(nextUrl);
    } else if (nextUrl.isNotEmpty && oldWidget.replayToken != widget.replayToken) {
      _lastReportedSec = -1.0;
      if (active.currentTime > 0.04) {
        try {
          active.currentTime = 0;
        } catch (_) {}
      }
      active.loop = widget.loop;
      active.playbackRate = widget.playbackRate;
      _activeVisible = true;
      _pokePlay(active);
    } else if (nextUrl.isEmpty && (_loadedActiveUrl.isNotEmpty || _activeVisible)) {
      _loadedActiveUrl = '';
      _activeVisible = false;
      _hasHoldFrame = false;
      active.pause();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    _queueRunId++;
    if (_unlockListener != null) {
      web.window.removeEventListener('pointerdown', _unlockListener);
      _unlockListener = null;
    }
    if (_rafId != 0) {
      web.window.cancelAnimationFrame(_rafId);
      _rafId = 0;
    }
    for (final el in [_slotA, _slotB, _idleEl]) {
      if (el != null) {
        el.pause();
        el.removeAttribute('src');
        el.load();
      }
    }
    _hiddenBin?.remove();
    _slotA = null;
    _slotB = null;
    _idleEl = null;
    _posterImg = null;
    _holdCanvas = null;
    _holdCtx = null;
    _hiddenBin = null;
    _ctx = null;
    _canvasEl = null;
    _hostEl = null;
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return HtmlElementView(viewType: _viewType);
  }
}
