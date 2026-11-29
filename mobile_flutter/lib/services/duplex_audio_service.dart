import 'dart:async';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_tts/flutter_tts.dart';
import 'package:speech_to_text/speech_to_text.dart';

import 'web_ai_tts_stub.dart'
    if (dart.library.js_interop) 'web_ai_tts_web.dart';

/// 全双工音频协调服务：
/// 负责听人连续高精度 ASR 收音 + 聋人确认后中文 TTS 播报，
/// 并提供严格的「300ms 防自听回声互斥锁」，确保播报期间绝不把自身扬声器声音录回字幕。
class DuplexAudioService {
  final FlutterTts _tts = FlutterTts();
  final SpeechToText _stt = SpeechToText();

  bool _echoShieldLocked = false;
  bool _sttInitialized = false;
  bool get isEchoShieldLocked => _echoShieldLocked;

  final StreamController<bool> _lockStateCtrl = StreamController<bool>.broadcast();
  Stream<bool> get echoShieldStream => _lockStateCtrl.stream;

  Future<void> init() async {
    try {
      await _tts.setLanguage('zh-CN');
      await _tts.setSpeechRate(0.5);
      await _tts.setVolume(1.0);
      await _tts.awaitSpeakCompletion(true);
    } catch (_) {}
    try {
      _sttInitialized = await _stt.initialize();
    } catch (_) {
      _sttInitialized = false;
    }
  }

  Future<void> startListening({
    required void Function(String transcript, bool isFinal) onTranscript,
  }) async {
    try {
      if (!_sttInitialized) {
        _sttInitialized = await _stt.initialize();
      }
      if (!_sttInitialized || _echoShieldLocked) return;

      await _stt.listen(
        listenOptions: SpeechListenOptions(
          partialResults: true,
          cancelOnError: false,
        ),
        onResult: (res) {
          if (_echoShieldLocked) return;
          if (res.recognizedWords.trim().isNotEmpty) {
            onTranscript(res.recognizedWords.trim(), res.finalResult);
          }
        },
      );
    } catch (_) {}
  }

  Future<void> stopListening() async {
    try {
      if (_stt.isListening) {
        await _stt.stop();
      }
    } catch (_) {}
  }

  /// 聋哑人点击「AI 语音播报」后调用：
  /// 1) 立即升起防回声锁并静音麦克风输入；
  /// 2) 优先走后端高质量 Neural AI 普通话人声（晓晓女声 / 云希男声）完整读给听人听，离线时平滑回退设备原生 TTS；
  /// 3) 完整播报结束后静默 350ms 消除环境尾音回声，再安全恢复监听。
  Future<bool> speakWithEchoShield({
    required String text,
    String? apiBaseUrl,
    String voice = 'zh-CN-XiaoxiaoNeural',
    void Function(bool locked)? onShieldChanged,
    Future<void> Function()? resumeListeningAfter,
  }) async {
    _echoShieldLocked = true;
    _lockStateCtrl.add(true);
    onShieldChanged?.call(true);
    await stopListening();

    bool usedAiVoice = false;
    try {
      if (kIsWeb && apiBaseUrl != null && apiBaseUrl.isNotEmpty) {
        usedAiVoice = await playWebAiTts(
          apiBaseUrl: apiBaseUrl,
          text: text,
          voice: voice,
        );
      }
      if (!usedAiVoice) {
        await _tts.speak(text).timeout(const Duration(seconds: 8));
      }
    } catch (_) {
      await Future.delayed(const Duration(milliseconds: 350));
    } finally {
      await Future.delayed(const Duration(milliseconds: 350));
      _echoShieldLocked = false;
      _lockStateCtrl.add(false);
      onShieldChanged?.call(false);
      if (resumeListeningAfter != null) {
        await resumeListeningAfter();
      }
    }
    return usedAiVoice;
  }

  void dispose() {
    try {
      stopWebAiTts();
      _tts.stop();
      _stt.stop();
    } catch (_) {}
    _lockStateCtrl.close();
  }
}
