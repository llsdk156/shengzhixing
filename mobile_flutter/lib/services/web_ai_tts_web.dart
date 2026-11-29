import 'dart:async';
import 'dart:convert';
import 'dart:js_interop';

import 'package:web/web.dart' as web;

web.HTMLAudioElement? _activeAiAudio;
String _activeAiAudioBlobUrl = '';

void stopWebAiTts() {
  final el = _activeAiAudio;
  if (el != null) {
    try {
      el.pause();
      el.removeAttribute('src');
      el.load();
    } catch (_) {}
    _activeAiAudio = null;
  }
  if (_activeAiAudioBlobUrl.isNotEmpty) {
    try {
      web.URL.revokeObjectURL(_activeAiAudioBlobUrl);
    } catch (_) {}
    _activeAiAudioBlobUrl = '';
  }
}

/// 通过后端 `POST /api/live/tts`（Edge Neural 神经语音：晓晓温润女声 / 云希自然男声）
/// 实时合成清晰自然的 AI 普通话 MP3 并完整播报给身旁听人听见，播毕自动触发回声锁解锁。
Future<bool> playWebAiTts({
  required String apiBaseUrl,
  required String text,
  String voice = 'zh-CN-XiaoxiaoNeural',
}) async {
  final trimmed = text.trim();
  if (trimmed.isEmpty || apiBaseUrl.isEmpty) return false;
  stopWebAiTts();

  try {
    final headers = web.Headers();
    headers.set('Content-Type', 'application/json');
    final init = web.RequestInit(
      method: 'POST',
      headers: headers,
      body: jsonEncode({'text': trimmed, 'voice': voice}).toJS,
    );
    final url = '${apiBaseUrl.replaceAll(RegExp(r'/+$'), '')}/api/live/tts';
    final resp = await web.window.fetch(url.toJS, init).toDart.timeout(const Duration(seconds: 8));
    if (!resp.ok) return false;

    final ctype = (resp.headers.get('content-type') ?? '').toLowerCase();
    if (!ctype.contains('audio')) {
      return false;
    }

    final blob = await resp.blob().toDart;
    final objUrl = web.URL.createObjectURL(blob);
    _activeAiAudioBlobUrl = objUrl;

    final audio = web.HTMLAudioElement()
      ..src = objUrl
      ..volume = 1.0
      ..preload = 'auto';
    _activeAiAudio = audio;

    final done = Completer<bool>();
    void finish(bool ok) {
      if (!done.isCompleted) done.complete(ok);
    }

    audio.addEventListener(
      'ended',
      ((web.Event _) {
        finish(true);
      }).toJS,
    );
    audio.addEventListener(
      'error',
      ((web.Event _) {
        finish(false);
      }).toJS,
    );

    try {
      await audio.play().toDart;
    } catch (_) {
      stopWebAiTts();
      return false;
    }

    final played = await done.future.timeout(const Duration(seconds: 15), onTimeout: () => true);
    stopWebAiTts();
    return played;
  } catch (_) {
    stopWebAiTts();
    return false;
  }
}
