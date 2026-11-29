import 'dart:ui_web' as ui_web;

import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

int _videoViewSeq = 0;

/// Web 端原生 HTML5 真人实拍高清教学视频播放器：
/// 直接对接后端 HTTP 206 Range 实时流，支持进度拖拽、0.5x~1.5x 慢放、原生全屏与真人高清封面。
Widget buildNativeVideoPlayer({
  required String streamUrl,
  required String posterUrl,
  double playbackRate = 1.0,
}) {
  return _WebNativeVideoPlayer(
    key: ValueKey(streamUrl),
    streamUrl: streamUrl,
    posterUrl: posterUrl,
    playbackRate: playbackRate,
  );
}

class _WebNativeVideoPlayer extends StatefulWidget {
  final String streamUrl;
  final String posterUrl;
  final double playbackRate;

  const _WebNativeVideoPlayer({
    super.key,
    required this.streamUrl,
    required this.posterUrl,
    required this.playbackRate,
  });

  @override
  State<_WebNativeVideoPlayer> createState() => _WebNativeVideoPlayerState();
}

class _WebNativeVideoPlayerState extends State<_WebNativeVideoPlayer> {
  late final String _viewType;
  web.HTMLVideoElement? _videoEl;

  @override
  void initState() {
    super.initState();
    _viewType = 'shengzhixing-real-video-${++_videoViewSeq}';
    final srcUrl = widget.streamUrl;
    final rate = widget.playbackRate;

    ui_web.platformViewRegistry.registerViewFactory(_viewType, (int viewId) {
      // 追加 #t=2 让浏览器在点击播放前即自动解码并展示真实讲师画面首帧，杜绝黑屏
      final effectiveSrc = srcUrl.contains('#') ? srcUrl : '$srcUrl#t=2';
      final el = web.HTMLVideoElement()
        ..src = effectiveSrc
        ..poster = widget.posterUrl
        ..controls = true
        ..playsInline = true
        ..preload = 'metadata'
        ..defaultPlaybackRate = rate
        ..playbackRate = rate
        ..style.width = '100%'
        ..style.height = '100%'
        ..style.display = 'block'
        ..style.objectFit = 'contain'
        ..style.backgroundColor = '#111317';
      el.setAttribute('controlsList', 'nodownload');
      el.setAttribute('playsinline', 'true');
      el.setAttribute('webkit-playsinline', 'true');
      _videoEl = el;
      return el;
    });
  }

  @override
  void didUpdateWidget(covariant _WebNativeVideoPlayer oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.playbackRate != widget.playbackRate && _videoEl != null) {
      _videoEl!.defaultPlaybackRate = widget.playbackRate;
      _videoEl!.playbackRate = widget.playbackRate;
    }
  }

  @override
  void dispose() {
    final el = _videoEl;
    if (el != null) {
      el.pause();
      el.removeAttribute('src');
      el.load();
      _videoEl = null;
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return HtmlElementView(viewType: _viewType);
  }
}
