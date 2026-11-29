import 'dart:convert';
import 'dart:js_interop';
import 'dart:ui_web' as ui_web;

import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

import 'unity_bridge_service.dart';

int _embedSeq = 0;
bool _cameraBridgeBound = false;
bool _iframesInteractive = true;
final Set<web.HTMLIFrameElement> _mountedIframes = {};

/// 在 Flutter Web 弹出 BottomSheet / Dialog 时临时暂停底层 iframe 及宿主槽位指针捕获，
/// 彻底防止摄像头/视频 iframe 穿透遮挡并吞掉弹窗内按钮与快捷短语芯片的点击事件！
void setWebIframesInteractive(bool interactive) {
  _iframesInteractive = interactive;
  final pe = interactive ? 'auto' : 'none';
  void applyToIframe(web.HTMLElement el) {
    el.style.pointerEvents = pe;
    final pv = el.parentElement;
    if (pv != null &&
        pv.isA<web.HTMLElement>() &&
        pv.tagName.toUpperCase().startsWith('FLT-PLATFORM-VIEW')) {
      (pv as web.HTMLElement).style.pointerEvents = pe;
      final slotParent = pv.assignedSlot?.parentElement;
      if (slotParent != null && slotParent.isA<web.HTMLElement>()) {
        (slotParent as web.HTMLElement).style.pointerEvents = pe;
      }
    }
  }

  for (final el in _mountedIframes.toList()) {
    applyToIframe(el);
  }
  final nodes = web.document.querySelectorAll('iframe');
  for (int i = 0; i < nodes.length; i++) {
    final node = nodes.item(i);
    if (node != null && node.isA<web.HTMLElement>()) {
      applyToIframe(node as web.HTMLElement);
    }
  }
}

/// 向已挂载的摄像头/手势 iframe 发送实时识别反馈消息（如在镜头 HUD 显示「✓ 已识别：你好」）。
void postMessageToWebIframes(Map<String, dynamic> message) {
  final jsPayload = message.jsify();
  for (final el in _mountedIframes.toList()) {
    try {
      el.contentWindow?.postMessage(jsPayload, '*'.toJS);
    } catch (_) {}
  }
}

dynamic _deepNormalize(dynamic val) {
  if (val is Map) {
    return Map<String, dynamic>.fromEntries(
      val.entries.map((e) => MapEntry(e.key.toString(), _deepNormalize(e.value))),
    );
  }
  if (val is List) {
    return val.map(_deepNormalize).toList();
  }
  return val;
}

void _ensureCameraMessageBridge() {
  if (_cameraBridgeBound) return;
  _cameraBridgeBound = true;
  web.window.addEventListener(
    'message',
    ((web.MessageEvent ev) {
      try {
        final dartVal = ev.data.dartify();
        if (dartVal is Map) {
          final normalized = _deepNormalize(dartVal) as Map<String, dynamic>;
          final type = normalized['type']?.toString() ?? '';
          if (type == 'CAMERA_GESTURE_COMM' ||
              type == 'CAMERA_GESTURE_BATTLE' ||
              type == 'CAMERA_COACH_FRAME' ||
              type == 'CAMERA_GESTURE_DIALOGUE' ||
              type == 'CAMERA_GESTURE_LEARN') {
            UnityBridgeService.instance.onUnityMessage(jsonEncode(normalized));
          }
        }
      } catch (_) {}
    }).toJS,
  );
}

/// Web 端通用安全 iframe 嵌入器：
/// 用于嵌入离线 MediaPipe 60fps 摄像头双手手势追踪与权威《国家通用手语》B站直看视频播放器。
Widget buildWebEmbedFrame({
  required String url,
  String fallbackText = '',
  bool allowCamera = false,
}) {
  return _WebEmbedIframe(
    key: ValueKey(url),
    url: url,
    allowCamera: allowCamera,
  );
}

class _WebEmbedIframe extends StatefulWidget {
  final String url;
  final bool allowCamera;

  const _WebEmbedIframe({
    super.key,
    required this.url,
    required this.allowCamera,
  });

  @override
  State<_WebEmbedIframe> createState() => _WebEmbedIframeState();
}

class _WebEmbedIframeState extends State<_WebEmbedIframe> {
  late final String _viewType;
  web.HTMLIFrameElement? _el;

  @override
  void initState() {
    super.initState();
    if (widget.allowCamera) {
      _ensureCameraMessageBridge();
    }
    _viewType = 'shengzhixing-embed-${++_embedSeq}';
    final targetUrl = widget.url;
    final needsCam = widget.allowCamera;

    ui_web.platformViewRegistry.registerViewFactory(_viewType, (int viewId) {
      final el = web.HTMLIFrameElement()
        ..src = targetUrl
        ..style.border = 'none'
        ..style.width = '100%'
        ..style.height = '100%'
        ..style.display = 'block'
        ..style.backgroundColor = '#18181B'
        ..style.pointerEvents = _iframesInteractive ? 'auto' : 'none';
      if (needsCam) {
        el.allow = 'camera; microphone; autoplay; fullscreen';
      } else {
        el.allow = 'autoplay; fullscreen; encrypted-media; picture-in-picture';
        el.setAttribute('allowfullscreen', 'true');
        el.setAttribute('scrolling', 'no');
        el.setAttribute('referrerpolicy', 'no-referrer');
      }
      _el = el;
      _mountedIframes.add(el);
      return el;
    });
  }

  @override
  void dispose() {
    if (_el != null) {
      _mountedIframes.remove(_el);
      _el = null;
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return HtmlElementView(viewType: _viewType);
  }
}
