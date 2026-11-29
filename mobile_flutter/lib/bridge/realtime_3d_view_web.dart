import 'dart:async';
import 'dart:convert';
import 'dart:js_interop';
import 'dart:ui_web' as ui_web;

import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

import 'unity_bridge_service.dart';

int _viewSeq = 0;
bool _globalMessageListenerBound = false;

void _ensureGlobalMessageBridge() {
  if (_globalMessageListenerBound) return;
  _globalMessageListenerBound = true;
  web.window.addEventListener(
    'message',
    ((web.MessageEvent ev) {
      try {
        final dartVal = ev.data.dartify();
        if (dartVal is Map) {
          final map = Map<String, dynamic>.from(
            dartVal.map((k, v) => MapEntry(k.toString(), v)),
          );
          final type = map['type']?.toString() ?? '';
          if (type == 'UNITY_EVENT') {
            UnityBridgeService.instance.onUnityMessage(jsonEncode(map));
          }
        }
      } catch (_) {}
    }).toJS,
  );
}

/// Web 端真实 60fps 3D 视口实现（默认加载中国现代真人 PBR 写实形象 cn_real_female.glb）
Widget buildRealtime3DViewport({
  required Unity3DMode mode,
  required String statusLabel,
  String? activeGloss,
}) {
  return _WebRealtime3DViewport(mode: mode, initialGloss: activeGloss);
}

class _WebRealtime3DViewport extends StatefulWidget {
  final Unity3DMode mode;
  final String? initialGloss;

  const _WebRealtime3DViewport({
    required this.mode,
    this.initialGloss,
  });

  @override
  State<_WebRealtime3DViewport> createState() => _WebRealtime3DViewportState();
}

class _WebRealtime3DViewportState extends State<_WebRealtime3DViewport> {
  late final String _viewType;
  web.HTMLIFrameElement? _iframe;
  StreamSubscription<Map<String, dynamic>>? _cmdSub;
  bool _loaded = false;
  final List<Map<String, dynamic>> _pendingCommands = [];

  @override
  void initState() {
    super.initState();
    _ensureGlobalMessageBridge();
    _viewType = 'shengzhixing-3d-stage-${widget.mode.wireName}-${++_viewSeq}';

    final avatarKey = _presetKeyFromUrl(
      UnityBridgeService.instance.activeAvatarGlb,
      fallback: 'linqing',
    );
    final glossParam = Uri.encodeComponent(
      (widget.initialGloss != null && widget.initialGloss!.isNotEmpty)
          ? widget.initialGloss!
          : (widget.mode == Unity3DMode.signStudio ? '你好' : ''),
    );
    final src = 'three_stage/index.html?mode=${widget.mode.wireName}&avatar=$avatarKey&gloss=$glossParam';

    ui_web.platformViewRegistry.registerViewFactory(_viewType, (int viewId) {
      final el = web.HTMLIFrameElement()
        ..src = src
        ..style.border = 'none'
        ..style.width = '100%'
        ..style.height = '100%'
        ..style.display = 'block'
        ..style.backgroundColor = '#FAF9F6';

      el.onLoad.listen((_) {
        _loaded = true;
        _syncInitialState();
        for (final cmd in _pendingCommands) {
          _postToIframe(cmd);
        }
        _pendingCommands.clear();
      });

      _iframe = el;
      return el;
    });

    _cmdSub = UnityBridgeService.instance.outboundCommands.listen(_handleCommand);
  }

  String _presetKeyFromUrl(String url, {required String fallback}) {
    final low = url.toLowerCase();
    if (low.contains('cn_real_male')) return 'cn_real_male';
    if (low.contains('cn_real_female')) return 'cn_real_female';
    if (low.contains('suqing')) return 'suqing';
    if (low.contains('guyan')) return 'guyan';
    if (low.contains('linqing')) return 'linqing';
    return fallback;
  }

  void _syncInitialState() {
    final svc = UnityBridgeService.instance;
    if (svc.playbackSpeed != 1.0) {
      _postToIframe({'action': 'SET_PLAYBACK_SPEED', 'payload': svc.playbackSpeed.toStringAsFixed(2)});
    }
  }

  void _handleCommand(Map<String, dynamic> cmd) {
    final action = cmd['action']?.toString() ?? '';
    final targetMode = cmd['targetMode']?.toString();
    if (action == 'SWITCH_MODE') return;
    if (targetMode != null && targetMode != widget.mode.wireName) return;
    if (action == 'BATTLE_CAST_SKILL' && widget.mode != Unity3DMode.battleArena) return;
    if ((action == 'PLAY_GLOSS_QUEUE' || action == 'REPLAY_LAST') && widget.mode == Unity3DMode.battleArena) return;

    if (!_loaded || _iframe == null) {
      _pendingCommands.add(cmd);
      return;
    }
    _postToIframe(cmd);
  }

  void _postToIframe(Map<String, dynamic> cmd) {
    final win = _iframe?.contentWindow;
    if (win == null) return;
    win.postMessage(cmd.jsify(), '*'.toJS);
  }

  @override
  void dispose() {
    _cmdSub?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return HtmlElementView(viewType: _viewType);
  }
}
