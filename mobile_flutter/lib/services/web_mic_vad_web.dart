import 'dart:convert';
import 'dart:js_interop';

import 'package:web/web.dart' as web;

import '../bridge/unity_bridge_service.dart';

@JS('SzxMicVad.start')
external JSPromise<JSBoolean> _jsStartMicVad(JSString apiBase);

@JS('SzxMicVad.stop')
external void _jsStopMicVad();

@JS('SzxMicVad.setMuted')
external void _jsSetMicMuted(JSBoolean muted);

@JS('SzxMicVad.flushNow')
external void _jsFlushMicNow();

bool _micBridgeBound = false;

void ensureWebMicMessageBridge() {
  if (_micBridgeBound) return;
  _micBridgeBound = true;
  web.window.addEventListener(
    'message',
    ((web.MessageEvent ev) {
      try {
        final dartVal = ev.data.dartify();
        if (dartVal is Map) {
          final type = dartVal['type']?.toString() ?? '';
          if (type == 'SZX_MIC_STATE' || type == 'SZX_MIC_TRANSCRIPT') {
            final clean = Map<String, dynamic>.fromEntries(
              dartVal.entries.map((e) => MapEntry(e.key.toString(), e.value)),
            );
            UnityBridgeService.instance.onUnityMessage(jsonEncode(clean));
          }
        }
      } catch (_) {}
    }).toJS,
  );
}

Future<bool> startWebMicVad(String apiBase) async {
  ensureWebMicMessageBridge();
  try {
    final res = await _jsStartMicVad(apiBase.toJS).toDart;
    return res.toDart;
  } catch (_) {
    return false;
  }
}

void stopWebMicVad() {
  try {
    _jsStopMicVad();
  } catch (_) {}
}

void setWebMicMuted(bool muted) {
  try {
    _jsSetMicMuted(muted.toJS);
  } catch (_) {}
}

void flushWebMicNow() {
  try {
    _jsFlushMicNow();
  } catch (_) {}
}
