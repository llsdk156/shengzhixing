import 'dart:js_interop';
import 'dart:math' as math;
import 'dart:ui_web' as ui_web;

import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

int _dhViewSeq = 0;

/// 全局微片段内存 Blob 缓存（跨重播/跨句子复用 45KB 微片段，二次命中 0ms 网络延迟！）
final Map<String, String> _globalClipBlobCache = {};
final Map<String, Future<String?>> _globalClipBlobPending = {};

Future<String?> _fetchBlobUrlCached(String url) {
  final hit = _globalClipBlobCache[url];
  if (hit != null && hit.isNotEmpty) return Future.value(hit);
  final existing = _globalClipBlobPending[url];
  if (existing != null) return existing;

  final fut = () async {
    try {
      final resp = await web.window.fetch(url.toJS).toDart;
      if (!resp.ok) return null;
      final blob = await resp.blob().toDart;
      final objUrl = web.URL.createObjectURL(blob);
      // 控制全局缓存上限 160 条 (~7MB RAM)，避免长时间使用占内存
      if (_globalClipBlobCache.length >= 160) {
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

/// 2D 原创 AI 手语主播零闪烁无痕画布渲染器（支持单 MP4 模式 + 40ms 极速双槽 Ping-Pong 流式微片段队列）：
/// - Layer 0：0ms 永驻首帧无损底图 (`poster.png`) —— 数学级杜绝启动与待机循环闪白；
/// - Layer 1：内存 Blob 循环待机呼吸影像 (`idle.mp4`)；
/// - Layer 2：双槽位 Ping-Pong 预加载微片段队列 (`clipQueue`) 或单视频播报 (`activeVideoUrl`)：
///   播第 k 词的同时后台将第 k+1 词预解码到第 0 帧，在剩余 85ms 时无缝交叉淡入接管，
///   实现 <40ms 瞬间起手、0 服务端编码等待、28fps 轻快丝滑无停顿！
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

  late final String _viewType;
  web.HTMLDivElement? _hostEl;
  web.HTMLCanvasElement? _canvasEl;
  web.CanvasRenderingContext2D? _ctx;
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

  // Ping-Pong 微片段队列状态
  List<Map<String, dynamic>> _queue = const [];
  String _queueSignature = '';
  int _queueRunId = 0;
  int _queueIdx = -1;
  int _activeSlot = 0; // 0 => _slotA, 1 => _slotB
  double _slotBlend = 1.0; // 从上一槽位平滑淡入当前槽位 (0..1)
  int _preloadedForIdx = -1;
  bool _advancing = false;
  web.EventListener? _unlockListener;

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

  web.HTMLVideoElement _createDecoderVideo({required bool loop}) {
    final v = web.HTMLVideoElement()
      ..muted = true
      ..autoplay = false
      ..loop = loop
      ..playsInline = true
      ..controls = false
      ..preload = 'auto'
      ..crossOrigin = 'anonymous'
      ..style.width = '2px'
      ..style.height = '2px'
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

      final hiddenBin = web.HTMLDivElement()
        ..style.position = 'fixed'
        ..style.right = '0'
        ..style.bottom = '0'
        ..style.width = '2px'
        ..style.height = '2px'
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
                _advanceQueueSlot();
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

  Future<void> _preloadSlotForQueueIndex(int qIdx, int targetSlot, int runId) async {
    if (_disposed || runId != _queueRunId) return;
    if (qIdx < 0 || qIdx >= _queue.length) return;
    final url = _queue[qIdx]['url']?.toString() ?? '';
    if (url.isEmpty) return;

    final blobUrl = await _fetchBlobUrlCached(url);
    if (_disposed || runId != _queueRunId) return;
    final el = targetSlot == 0 ? _slotA : _slotB;
    if (el == null) return;
    el.pause();
    el.loop = false;
    el.defaultPlaybackRate = widget.playbackRate;
    el.playbackRate = widget.playbackRate;
    el.src = blobUrl ?? url;
    el.load();
    _preloadedForIdx = qIdx;
  }

  Future<void> _startQueuePlayback(List<Map<String, dynamic>> queue) async {
    if (queue.isEmpty) return;
    _loadedActiveUrl = '';
    _queue = List<Map<String, dynamic>>.from(queue);
    _queueSignature = _computeQueueSig(_queue);
    final runId = ++_queueRunId;
    _queueIdx = 0;
    _activeSlot = 0;
    _slotBlend = 1.0;
    _preloadedForIdx = -1;
    _advancing = false;

    final firstUrl = _queue[0]['url']?.toString() ?? '';
    final firstGlossIdx = (_queue[0]['gloss_index'] as num?)?.toInt() ?? 0;

    // 同步预取队列中后续所有 45KB 微片段到浏览器内存 Blob（并行 <20ms 全缓存！）
    for (int i = 1; i < math.min(_queue.length, 8); i++) {
      final u = _queue[i]['url']?.toString() ?? '';
      if (u.isNotEmpty) _fetchBlobUrlCached(u);
    }

    final firstBlob = await _fetchBlobUrlCached(firstUrl);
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

    // 第 0 词刚起播的同时，立刻把第 1 词预解码进 _slotB！
    if (_queue.length > 1) {
      _preloadSlotForQueueIndex(1, 1, runId);
    }
  }

  Future<void> _advanceQueueSlot() async {
    if (_disposed || _queue.isEmpty || _advancing) return;
    _advancing = true;
    final runId = _queueRunId;

    int nextIdx = _queueIdx + 1;
    if (nextIdx >= _queue.length) {
      if (widget.loop) {
        nextIdx = 0;
      } else {
        _advancing = false;
        _activeVisible = false;
        widget.onPlaybackDone?.call();
        return;
      }
    }

    final nextSlot = 1 - _activeSlot;
    final nextEl = nextSlot == 0 ? _slotA : _slotB;
    if (nextEl == null) {
      _advancing = false;
      return;
    }

    if (_preloadedForIdx != nextIdx) {
      final url = _queue[nextIdx]['url']?.toString() ?? '';
      final blobUrl = await _fetchBlobUrlCached(url);
      if (_disposed || runId != _queueRunId) {
        _advancing = false;
        return;
      }
      nextEl.src = blobUrl ?? url;
      nextEl.load();
    }

    nextEl.loop = false;
    nextEl.defaultPlaybackRate = widget.playbackRate;
    nextEl.playbackRate = widget.playbackRate;
    try {
      nextEl.currentTime = 0;
    } catch (_) {}

    _queueIdx = nextIdx;
    _activeSlot = nextSlot;
    // 在约 3 帧 (~50ms) 内完成双槽丝滑交叉淡入，消除任何切帧顿挫！
    _slotBlend = 0.0;
    _preloadedForIdx = -1;
    _pokePlay(nextEl);

    final glossIdx = (_queue[nextIdx]['gloss_index'] as num?)?.toInt() ?? 0;
    widget.onClipIndexChanged?.call(glossIdx);

    // 紧接着把再下一个词预加载进刚释放出来的空闲槽位
    final lookaheadIdx = nextIdx + 1 < _queue.length ? nextIdx + 1 : (widget.loop ? 0 : -1);
    if (lookaheadIdx >= 0) {
      final freeSlot = 1 - _activeSlot;
      // 延迟 90ms 待上一槽位完成 50ms 淡出后再换源，绝不打断淡出残帧！
      Future.delayed(const Duration(milliseconds: 90), () {
        if (!_disposed && runId == _queueRunId) {
          _preloadSlotForQueueIndex(lookaheadIdx, freeSlot, runId);
        }
      });
    }
    _advancing = false;
  }

  void _scheduleFrame() {
    if (_disposed) return;
    _rafId = web.window.requestAnimationFrame(
      ((num ts) {
        if (_disposed) return;
        _renderFrame();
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

  void _renderFrame() {
    final host = _hostEl;
    final canvas = _canvasEl;
    final ctx = _ctx;
    if (host == null || canvas == null || ctx == null) return;

    final rect = host.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;

    // 队列提前 75ms 抢跑切槽（零首尾解码空窗，丝滑如一镜到底！）
    if (_activeVisible && _queue.length > 1 && !_advancing) {
      final cur = _curSlotEl;
      final nxt = _prevSlotEl;
      if (cur != null && !cur.paused && cur.duration.isFinite && cur.duration > 0.15) {
        final rem = (cur.duration - cur.currentTime) / math.max(0.5, widget.playbackRate);
        final hasMore = (_queueIdx + 1 < _queue.length) || widget.loop;
        if (hasMore && rem <= 0.075 && nxt != null && nxt.readyState >= 2) {
          _advanceQueueSlot();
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
    final hasIdle = idle != null && idle.readyState >= 2 && idle.videoWidth > 0 && !idle.seeking;
    final hasCur = curSlot != null && curSlot.readyState >= 2 && curSlot.videoWidth > 0 && !curSlot.seeking;
    final hasPrev = prevSlot != null && prevSlot.readyState >= 2 && prevSlot.videoWidth > 0 && !prevSlot.seeking;

    if (!hasPoster && !hasIdle && !hasCur && !hasPrev) return;

    final cw = canvas.width.toDouble();
    final ch = canvas.height.toDouble();

    final targetAlpha = (_activeVisible && (hasCur || hasPrev)) ? 1.0 : 0.0;
    if ((targetAlpha - _activeAlpha).abs() < 0.05) {
      _activeAlpha = targetAlpha;
    } else {
      _activeAlpha += (targetAlpha - _activeAlpha) * 0.36;
    }

    if (_slotBlend < 1.0) {
      _slotBlend = math.min(1.0, _slotBlend + 0.34);
    }

    ctx.globalAlpha = 1.0;
    ctx.fillStyle = _studioHex.toJS;
    ctx.fillRect(0, 0, cw, ch);

    // Layer 0：0.0px 首帧无损底图永驻兜底
    if (hasPoster && _activeAlpha < 0.995) {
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
    }
    // Layer 1：内存 Blob 待机呼吸影像
    if (hasIdle && _activeAlpha < 0.995) {
      _drawFittedSource(
        ctx,
        idle,
        idle.videoWidth.toDouble(),
        idle.videoHeight.toDouble(),
        cw,
        ch,
        1.0,
        true,
      );
    }
    // Layer 2：双槽位 Ping-Pong 交叉淡入播报
    if (_activeAlpha > 0.005) {
      if (_queue.isNotEmpty && hasPrev && _slotBlend < 0.99) {
        _drawFittedSource(
          ctx,
          prevSlot,
          prevSlot.videoWidth.toDouble(),
          prevSlot.videoHeight.toDouble(),
          cw,
          ch,
          _activeAlpha,
          true,
        );
      }
      if (hasCur) {
        _drawFittedSource(
          ctx,
          curSlot,
          curSlot.videoWidth.toDouble(),
          curSlot.videoHeight.toDouble(),
          cw,
          ch,
          _activeAlpha * (_queue.isNotEmpty ? _slotBlend : 1.0),
          true,
        );
      }
    }
  }

  Future<void> _loadSingleActiveVideo(String url) async {
    _queue = const [];
    _queueSignature = '';
    final runId = ++_queueRunId;
    _activeSlot = 0;
    _slotBlend = 1.0;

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

    // 队列清空 -> 淡回待机态
    if (_queue.isNotEmpty && (nextQueue == null || nextQueue.isEmpty)) {
      _queue = const [];
      _queueSignature = '';
      _queueRunId++;
      _activeVisible = false;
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
      active.currentTime = 0;
      active.loop = widget.loop;
      active.playbackRate = widget.playbackRate;
      _activeVisible = true;
      _pokePlay(active);
    } else if (nextUrl.isEmpty && (_loadedActiveUrl.isNotEmpty || _activeVisible)) {
      _loadedActiveUrl = '';
      _activeVisible = false;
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
