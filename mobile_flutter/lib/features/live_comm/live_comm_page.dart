import 'dart:async';
import 'dart:convert';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import '../../bridge/digital_human_view_stub.dart'
    if (dart.library.js_interop) '../../bridge/digital_human_view_web.dart';
import '../../bridge/unity_bridge_service.dart';
import '../../bridge/web_embed_frame_stub.dart'
    if (dart.library.js_interop) '../../bridge/web_embed_frame_web.dart';
import '../../services/api_ws_client.dart';
import '../../services/duplex_audio_service.dart';
import '../../services/haptics_service.dart';
import '../../services/web_mic_vad_stub.dart'
    if (dart.library.js_interop) '../../services/web_mic_vad_web.dart';
import '../../theme/app_theme.dart';
import '../avatar/avatar_customizer_sheet.dart';

/// 生活沟通主页面（2D 实拍无痕画布手语主播 + 本地 CPU 中文收音 + 连续多词手语识别）：
/// - 上半屏 55%：无声时平稳保持林清微笑呼吸待机态；识别到完整普通话语音后连贯流畅比划一次并自动回待机，
///   支持随时「重播」、开启「循环」与调速，无黑边、绝不弹出手机浏览器视频控制条；
/// - 下半屏 45%：60fps 离线 MediaPipe 42 关节点前置连续多词手势识别，直接忠实输出识别结果（零套话前缀），
///   支持退格/清空/候选词纠偏及「确认并播报」防回声保护。
class _QueuedHearingSentence {
  final String text;
  List<Map<String, dynamic>> glossSeq = const [];
  List<Map<String, dynamic>> clipQueue = const [];
  bool ready = false;
  bool failed = false;
  Future<void>? _loader;

  _QueuedHearingSentence(this.text);
}

class LiveCommPage extends StatefulWidget {
  const LiveCommPage({super.key});

  @override
  State<LiveCommPage> createState() => _LiveCommPageState();
}

class _LiveCommPageState extends State<LiveCommPage> {
  static const Color _studioBg = Color(0xFFF5F5F0);

  final ApiWsClient _api = ApiWsClient();
  final DuplexAudioService _audio = DuplexAudioService();

  CameraController? _cameraController;
  WebSocketChannel? _ws;
  StreamSubscription? _wsSub;
  StreamSubscription? _engineEventSub;

  // 上半屏：听人语音 -> 2D 真人手语数字人（严格 FIFO 逐句排队演示：正在比划时绝不中断，新收到的句子先保留排队！）
  String _hearingTranscript = '';
  List<Map<String, dynamic>> _currentGlossSeq = [];
  List<Map<String, dynamic>> _activeClipQueue = [];
  List<Map<String, dynamic>> _lastClipQueue = [];
  final List<_QueuedHearingSentence> _pendingHearingQueue = [];
  bool _isSigningSentence = false;
  Timer? _nextSentenceTimer;
  int _replayToken = 0;
  bool _synthesizing = false;
  int _activeGlossIdx = -1;
  bool _echoShield = false;
  bool _repeatSign = false;
  double _signSpeed = 1.0;

  // 本地 WebAudio VAD 收音状态
  String _micState = kIsWeb ? 'need_tap' : 'listening';
  String _micNotice = '';

  // 下半屏：聋人连续多词手势识别 -> 忠实直接文本（零套话前缀）-> 高自然度 AI 神经语音外放
  final List<String> _recognizedWordStream = [];
  List<String> _candidates = const [];
  List<Map<String, dynamic>> _topWords = const [];
  int _selectedCandidateIdx = 0;
  String _recognizedRawHint = '比划手语，自动连词成句';
  String _lastAppendedWord = '';
  DateTime _lastAppendedAt = DateTime.fromMillisecondsSinceEpoch(0);
  bool _slrInFlight = false;
  DateTime _slrInFlightSince = DateTime.fromMillisecondsSinceEpoch(0);
  String _aiVoiceId = 'zh-CN-XiaoxiaoNeural'; // zh-CN-XiaoxiaoNeural (AI女声) | zh-CN-YunxiNeural (AI男声)
  String _lastSpokenText = '';

  final List<Map<String, String>> _conversationLog = [];

  @override
  void initState() {
    super.initState();
    _listenEngineEvents();
    _bootstrapDuplex();
  }

  void _onClipIndexChanged(int glossIndex) {
    if (!mounted) return;
    if (glossIndex != _activeGlossIdx && glossIndex >= 0 && glossIndex < _currentGlossSeq.length) {
      setState(() => _activeGlossIdx = glossIndex);
    }
  }

  void _onDhPlaybackDone() {
    if (!mounted) return;
    // 若待播队列里有新收到的句子，当前句完整比划完毕后自动停顿 320ms 再播放下一句（严守一句一句来）
    if (_pendingHearingQueue.isNotEmpty) {
      _nextSentenceTimer?.cancel();
      setState(() {
        _activeClipQueue = const [];
        _activeGlossIdx = -1;
      });
      _nextSentenceTimer = Timer(const Duration(milliseconds: 320), () {
        if (!mounted) return;
        _playNextQueuedSentence();
      });
      return;
    }
    if (!_repeatSign) {
      // 完整播毕且队列清空 -> 丝滑淡回林清待机呼吸态，同时保留 _lastClipQueue 随时 0ms「重播」
      setState(() {
        _activeClipQueue = const [];
        _activeGlossIdx = -1;
        _isSigningSentence = false;
      });
    }
  }

  void _listenEngineEvents() {
    _engineEventSub = UnityBridgeService.instance.events.listen((msg) {
      if (!mounted) return;
      final type = msg['type']?.toString();
      if (type == 'UNITY_EVENT' && msg['mode']?.toString() == Unity3DMode.signStudio.wireName) {
        final ev = msg['event']?.toString() ?? '';
        if (ev == 'GLOSS_STEP_ACTIVE') {
          final idx = (msg['index'] as num?)?.toInt() ?? 0;
          _onClipIndexChanged(idx);
        } else if (ev == 'GLOSS_QUEUE_DONE') {
          _onDhPlaybackDone();
        }
      } else if (type == 'SZX_MIC_STATE') {
        final st = msg['state']?.toString() ?? 'need_tap';
        final note = msg['message']?.toString() ?? '';
        setState(() {
          _micState = st;
          _micNotice = note;
        });
      } else if (type == 'SZX_MIC_TRANSCRIPT') {
        final text = msg['text']?.toString().trim() ?? '';
        if (text.isNotEmpty && !_echoShield) {
          HapticsService.newHearingCaption();
          _translateAndSignHearingSpeech(text, recordLog: true);
          _ws?.sink.add(jsonEncode({'type': 'hearing_transcript', 'text': text}));
        }
      } else if (type == 'CAMERA_GESTURE_COMM') {
        final lmRaw = msg['landmarks'];
        final twoHandRaw = msg['twoHandFrames'];
        final aspect = (msg['aspect'] as num?)?.toDouble() ?? (4.0 / 3.0);
        final recMode = msg['recognitionMode']?.toString() ?? 'auto';
        final label = msg['gestureLabel']?.toString() ?? '';
        final isManual = msg['isManual'] == true;
        if ((twoHandRaw is List && twoHandRaw.isNotEmpty) || (lmRaw is List && lmRaw.isNotEmpty)) {
          _handleLiveCameraLandmarks(
            lmRaw is List ? lmRaw : const [],
            label,
            twoHandFrames: twoHandRaw is List ? twoHandRaw : null,
            aspectRatio: aspect,
            mode: recMode,
            isManual: isManual,
          );
        }
      }
    });
  }

  Future<void> _handleLiveCameraLandmarks(
    List<dynamic> lmRaw,
    String quickLabel, {
    List<dynamic>? twoHandFrames,
    double aspectRatio = 4.0 / 3.0,
    String mode = 'auto',
    bool isManual = false,
  }) async {
    // 防卡死看门狗：若上一请求超 9 秒未回包则自动解锁，绝不永久锁死手势识别！
    if (_slrInFlight && DateTime.now().difference(_slrInFlightSince).inSeconds < 9) {
      return;
    }
    _slrInFlight = true;
    _slrInFlightSince = DateTime.now();
    try {
      final frame = lmRaw
          .map((pt) => (pt as List).map((v) => (v as num).toDouble()).toList())
          .toList();
      final prevSnapshot = List<String>.from(_recognizedWordStream);
      final payload = <String, dynamic>{
        'frames': frame.isNotEmpty ? [frame] : const [],
        'two_hand_frames': twoHandFrames ?? const [],
        'aspect_ratio': aspectRatio,
        'mode': mode,
        'hearing_context': _hearingTranscript,
        'previous_glosses': prevSnapshot,
      };
      final res = await _api.postJson(
        '/api/live/recognize-gesture',
        payload,
        timeout: const Duration(seconds: 8),
      );
      final newWords = (res['gloss_words'] as List?)
              ?.map((e) => e.toString().trim())
              .where((w) => w.isNotEmpty)
              .toList() ??
          const <String>[];
      final topPreds = (res['top_predictions'] as List?)
              ?.whereType<Map>()
              .map((e) => Map<String, dynamic>.from(e))
              .toList() ??
          const <Map<String, dynamic>>[];
      final recMode = res['recognition_mode']?.toString() ?? '';
      final hands = (res['hands_detected'] as num?)?.toInt() ?? 1;
      final modeLabel = (recMode == 'dynamic_sign' || recMode == 'dynamic_328') ? '动态手语' : '手势识别';

      if (newWords.isNotEmpty && mounted) {
        final now = DateTime.now();
        final latestWord = newWords.last;
        final isDupBurst = !isManual &&
            latestWord == _lastAppendedWord &&
            now.difference(_lastAppendedAt).inMilliseconds < 1500;
        if (isDupBurst) {
          return;
        }

        final updatedStream = List<String>.from(_recognizedWordStream);
        for (final w in newWords) {
          if (updatedStream.length >= 12) {
            updatedStream.removeAt(0);
          }
          updatedStream.add(w);
        }

        final cands = (res['candidates'] as List?)
                ?.map((e) => e.toString().trim())
                .where((s) => s.isNotEmpty)
                .toList() ??
            [updatedStream.join('')];

        setState(() {
          _recognizedWordStream
            ..clear()
            ..addAll(updatedStream);
          _lastAppendedWord = latestWord;
          _lastAppendedAt = now;
          _candidates = cands.isNotEmpty ? cands : [updatedStream.join('')];
          _topWords = topPreds.take(3).toList();
          _selectedCandidateIdx = 0;
          _recognizedRawHint = '连贯识别 ${updatedStream.length} 词 · $modeLabel · $hands手';
        });
        if (kIsWeb) {
          postMessageToWebIframes({'type': 'SLR_RESULT_FEEDBACK', 'label': latestWord});
        }
        HapticsService.newHearingCaption();
      }
    } catch (_) {
      if (quickLabel.isNotEmpty && mounted) {
        setState(() => _recognizedRawHint = '识别手势：$quickLabel');
      }
    } finally {
      _slrInFlight = false;
    }
  }

  Future<void> _refreshCandidatesForStream() async {
    if (_recognizedWordStream.isEmpty) {
      if (mounted) {
        setState(() {
          _candidates = const [];
          _topWords = const [];
          _selectedCandidateIdx = 0;
          _recognizedRawHint = '比划手语，自动连词成句';
        });
      }
      return;
    }
    try {
      final res = await _api.postJson('/api/live/recognize-gesture', {
        'explicit_gloss_hint': _recognizedWordStream,
        'hearing_context': _hearingTranscript,
      });
      final cands = (res['candidates'] as List?)
              ?.map((e) => e.toString().trim())
              .where((s) => s.isNotEmpty)
              .toList() ??
          [_recognizedWordStream.join('')];
      if (mounted) {
        setState(() {
          _candidates = cands;
          _selectedCandidateIdx = 0;
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _candidates = [_recognizedWordStream.join('')];
          _selectedCandidateIdx = 0;
        });
      }
    }
  }

  Future<void> _pickAlternativeWord(String word) async {
    final clean = word.trim();
    if (clean.isEmpty) return;
    setState(() {
      if (_recognizedWordStream.isEmpty) {
        _recognizedWordStream.add(clean);
      } else {
        _recognizedWordStream[_recognizedWordStream.length - 1] = clean;
      }
      _lastAppendedWord = clean;
      _recognizedRawHint = '已替换为「$clean」（共 ${_recognizedWordStream.length} 词）';
    });
    await _refreshCandidatesForStream();
  }

  Future<void> _popLastWord() async {
    if (_recognizedWordStream.isEmpty) return;
    setState(() {
      _recognizedWordStream.removeLast();
      _lastAppendedWord = _recognizedWordStream.isNotEmpty ? _recognizedWordStream.last : '';
      _recognizedRawHint = _recognizedWordStream.isEmpty
          ? '比划手语，自动连词成句'
          : '已保留 ${_recognizedWordStream.length} 词';
    });
    await _refreshCandidatesForStream();
  }

  void _clearRecognizedStream() {
    setState(() {
      _recognizedWordStream.clear();
      _candidates = const [];
      _topWords = const [];
      _selectedCandidateIdx = 0;
      _lastAppendedWord = '';
      _recognizedRawHint = '比划手语，自动连词成句';
    });
  }

  Future<void> _bootstrapDuplex() async {
    if (!kIsWeb) {
      await _initNativeFrontCamera();
    }
    await _audio.init();
    _connectDuplexSocket();
    await _startHearingListener();
  }

  Future<void> _initNativeFrontCamera() async {
    try {
      final cams = await availableCameras();
      if (cams.isEmpty) return;
      final front = cams.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => cams.first,
      );
      final ctrl = CameraController(front, ResolutionPreset.medium, enableAudio: false);
      await ctrl.initialize();
      if (!mounted) return;
      setState(() => _cameraController = ctrl);
    } catch (_) {}
  }

  void _connectDuplexSocket() {
    try {
      _ws = _api.connectLiveDuplex();
      if (_ws == null) return;
      _wsSub = _ws!.stream.listen((raw) {
        final msg = jsonDecode(raw as String) as Map<String, dynamic>;
        final type = msg['type'] as String?;
        if (type == 'sign_playback') {
          // HTTP /api/digital-human/synthesize 已主驱动，避免重复触发
        } else if (type == 'gesture_candidates') {
          final cands = (msg['data']['candidates'] as List).map((e) => e.toString()).toList();
          if (cands.isNotEmpty && mounted) {
            setState(() {
              _candidates = cands;
              _selectedCandidateIdx = 0;
            });
          }
        }
      });
    } catch (_) {}
  }

  Future<void> _prefetchSentenceQueue(_QueuedHearingSentence item) {
    item._loader ??= () async {
      try {
        final res = await _api.postJson('/api/digital-human/queue', {'text': item.text});
        final seq = (res['gloss_sequence'] as List?)?.cast<Map<String, dynamic>>() ?? const [];
        final rawQueue = (res['queue'] as List?)?.whereType<Map>().map((e) {
              final m = Map<String, dynamic>.from(e);
              final u = m['url']?.toString() ?? '';
              if (u.isNotEmpty && !u.startsWith('http') && !u.startsWith('dh_static/')) {
                m['url'] = '${ApiWsClient.baseUrl}$u';
              }
              return m;
            }).toList() ??
            const <Map<String, dynamic>>[];
        item.glossSeq = seq;
        item.clipQueue = rawQueue;
        item.ready = true;
      } catch (_) {
        item.failed = true;
      }
    }();
    return item._loader!;
  }

  Future<void> _startPreparedSentence(_QueuedHearingSentence item) async {
    _nextSentenceTimer?.cancel();
    if (mounted) {
      setState(() {
        _isSigningSentence = true;
        _hearingTranscript = item.text;
        _synthesizing = !item.ready;
      });
    }
    await _prefetchSentenceQueue(item);
    if (!mounted) return;

    if (item.clipQueue.isNotEmpty) {
      setState(() {
        _synthesizing = false;
        _currentGlossSeq = item.glossSeq;
        _activeGlossIdx = 0;
        _lastClipQueue = item.clipQueue;
        _activeClipQueue = item.clipQueue;
        _replayToken += 1;
      });
    } else {
      // 无可播片段（极罕见）：短暂展示字幕后自动推进下一句，避免队列卡死
      setState(() {
        _synthesizing = false;
        _currentGlossSeq = item.glossSeq;
        _activeClipQueue = const [];
        _activeGlossIdx = -1;
      });
      if (_pendingHearingQueue.isNotEmpty) {
        _nextSentenceTimer = Timer(const Duration(milliseconds: 800), () {
          if (mounted) _playNextQueuedSentence();
        });
      } else {
        setState(() => _isSigningSentence = false);
      }
    }
  }

  void _playNextQueuedSentence() {
    if (_pendingHearingQueue.isEmpty) {
      if (mounted) {
        setState(() {
          _isSigningSentence = false;
          _activeClipQueue = const [];
          _activeGlossIdx = -1;
        });
      }
      return;
    }
    final next = _pendingHearingQueue.removeAt(0);
    if (mounted) setState(() {});
    _startPreparedSentence(next);
  }

  Future<void> _translateAndSignHearingSpeech(String text, {bool recordLog = true}) async {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return;

    if (recordLog) {
      _conversationLog.insert(0, {'role': '对方语音', 'text': trimmed});
    }

    final item = _QueuedHearingSentence(trimmed);
    // 无论当前是否正在比划，立刻在后台预拉取该句的微片段队列（切下一句 0ms 等待！）
    unawaited(_prefetchSentenceQueue(item));

    if (_isSigningSentence || _activeClipQueue.isNotEmpty || _synthesizing) {
      // 严守「一句一句来」：绝不中断林清正在演示的句子，先把新收到的话按顺序保留进待播队列！
      if (mounted) {
        setState(() {
          if (_pendingHearingQueue.length >= 20) {
            _pendingHearingQueue.removeAt(0);
          }
          _pendingHearingQueue.add(item);
        });
      }
      return;
    }

    await _startPreparedSentence(item);
  }

  Future<void> _showPendingQueueSheet() async {
    setWebIframesInteractive(false);
    try {
      await showModalBottomSheet<void>(
        context: context,
        backgroundColor: AppColors.canvas,
        shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        ),
        builder: (ctx) => SafeArea(
          child: Padding(
            padding: const EdgeInsets.all(AppSpacing.lg),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    const Expanded(
                      child: Text('待依次演示的语音队列', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
                    ),
                    if (_pendingHearingQueue.isNotEmpty)
                      TextButton(
                        onPressed: () {
                          setState(() => _pendingHearingQueue.clear());
                          Navigator.of(ctx).pop();
                        },
                        child: const Text('清空待播', style: TextStyle(color: AppColors.danger, fontSize: 12)),
                      ),
                  ],
                ),
                const SizedBox(height: 6),
                Text(
                  '正在演示：${_hearingTranscript.isEmpty ? "待机中" : _hearingTranscript}',
                  style: const TextStyle(fontSize: 13, color: AppColors.accentInk, fontWeight: FontWeight.w500),
                ),
                const SizedBox(height: AppSpacing.md),
                if (_pendingHearingQueue.isEmpty)
                  const Padding(
                    padding: EdgeInsets.symmetric(vertical: 16),
                    child: Text('暂无排队中的下一句。', style: TextStyle(color: AppColors.inkSecondary)),
                  )
                else
                  ConstrainedBox(
                    constraints: const BoxConstraints(maxHeight: 260),
                    child: ListView.separated(
                      shrinkWrap: true,
                      itemCount: _pendingHearingQueue.length,
                      separatorBuilder: (_, __) => const Divider(height: 14),
                      itemBuilder: (_, i) => Row(
                        children: [
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                            decoration: BoxDecoration(
                              color: AppColors.accentSoft,
                              borderRadius: BorderRadius.circular(6),
                            ),
                            child: Text(
                              '第 ${i + 1} 句',
                              style: const TextStyle(fontSize: 11, color: AppColors.accentInk, fontWeight: FontWeight.w600),
                            ),
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(_pendingHearingQueue[i].text, style: const TextStyle(fontSize: 14)),
                          ),
                        ],
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
      );
    } finally {
      setWebIframesInteractive(true);
    }
  }

  Future<void> _startHearingListener() async {
    if (kIsWeb) {
      ensureWebMicMessageBridge();
      final ok = await startWebMicVad(ApiWsClient.baseUrl);
      if (mounted && !ok && _micState != 'listening') {
        setState(() => _micState = 'need_tap');
      }
      return;
    }
    await _audio.startListening(
      onTranscript: (text, isFinal) {
        if (!mounted || !isFinal) return;
        _translateAndSignHearingSpeech(text, recordLog: true);
        _ws?.sink.add(jsonEncode({'type': 'hearing_transcript', 'text': text}));
      },
    );
  }

  Future<void> _handleMicPillTap() async {
    if (_echoShield) return;
    if (!kIsWeb) {
      await _startHearingListener();
      return;
    }
    if (_micState == 'speaking') {
      flushWebMicNow();
      return;
    }
    if (_micState == 'listening') {
      stopWebMicVad();
      return;
    }
    await startWebMicVad(ApiWsClient.baseUrl);
  }

  void _replayHearingSign() {
    _nextSentenceTimer?.cancel();
    if (_lastClipQueue.isNotEmpty) {
      setState(() {
        _isSigningSentence = true;
        _activeClipQueue = List<Map<String, dynamic>>.from(_lastClipQueue);
        _activeGlossIdx = 0;
        _replayToken += 1;
      });
      HapticsService.newHearingCaption();
    } else if (_hearingTranscript.isNotEmpty) {
      _startPreparedSentence(_QueuedHearingSentence(_hearingTranscript));
      HapticsService.newHearingCaption();
    }
  }

  void _toggleRepeat() {
    setState(() {
      _repeatSign = !_repeatSign;
      if (_repeatSign && _activeClipQueue.isEmpty && _lastClipQueue.isNotEmpty) {
        _activeClipQueue = List<Map<String, dynamic>>.from(_lastClipQueue);
        _activeGlossIdx = 0;
        _replayToken += 1;
      }
    });
  }

  Future<void> _showHearingInputModal() async {
    final ctrl = TextEditingController(text: _hearingTranscript);
    setWebIframesInteractive(false);
    String? submitted;
    try {
      submitted = await showModalBottomSheet<String>(
        context: context,
        isScrollControlled: true,
        backgroundColor: AppColors.canvas,
        shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        ),
        builder: (ctx) => Padding(
          padding: EdgeInsets.fromLTRB(
            AppSpacing.lg,
            AppSpacing.lg,
            AppSpacing.lg,
            MediaQuery.of(ctx).viewInsets.bottom + AppSpacing.lg,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Text('输入普通话转连贯手语', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
              const SizedBox(height: 6),
              const Text(
                '嘈杂环境或不便说话时，直接输入任意中文普通话，林清将立即连贯示范完整手语。',
                style: TextStyle(fontSize: 12, color: AppColors.inkSecondary),
              ),
              const SizedBox(height: AppSpacing.md),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: const [
                  '你好，请问这杯拿铁需要少冰吗？',
                  '请问地铁站在哪里？',
                  '我头痛发烧，请问挂号处在哪里？',
                ].map((s) {
                  return ActionChip(
                    label: Text(s, style: const TextStyle(fontSize: 12)),
                    onPressed: () => Navigator.of(ctx).pop(s),
                  );
                }).toList(),
              ),
              const SizedBox(height: AppSpacing.md),
              TextField(
                controller: ctrl,
                autofocus: true,
                decoration: const InputDecoration(hintText: '输入任意中文普通话句子...'),
                onSubmitted: (v) => Navigator.of(ctx).pop(v),
              ),
              const SizedBox(height: AppSpacing.md),
              FilledButton(
                onPressed: () => Navigator.of(ctx).pop(ctrl.text),
                child: const Text('立即转为连贯手语', maxLines: 1),
              ),
            ],
          ),
        ),
      );
    } finally {
      setWebIframesInteractive(true);
      ctrl.dispose();
    }
    if (submitted != null && submitted.trim().isNotEmpty) {
      await _translateAndSignHearingSpeech(submitted);
    }
  }

  void _toggleAiVoice() {
    setState(() {
      _aiVoiceId = _aiVoiceId == 'zh-CN-XiaoxiaoNeural'
          ? 'zh-CN-YunxiNeural'
          : 'zh-CN-XiaoxiaoNeural';
    });
  }

  Future<void> _speakTextWithAiVoice(String sentence, {bool clearAfter = false, bool recordLog = true}) async {
    final trimmed = sentence.trim();
    if (trimmed.isEmpty || _echoShield) return;
    await HapticsService.confirmSpeak();
    if (recordLog) {
      _conversationLog.insert(0, {'role': '我的手势', 'text': trimmed});
    }

    final usedAi = await _audio.speakWithEchoShield(
      text: trimmed,
      apiBaseUrl: ApiWsClient.baseUrl,
      voice: _aiVoiceId,
      onShieldChanged: (locked) {
        if (kIsWeb) setWebMicMuted(locked);
        _ws?.sink.add(jsonEncode({'type': 'tts_lock', 'locked': locked}));
        if (mounted) setState(() => _echoShield = locked);
      },
      resumeListeningAfter: kIsWeb ? null : _startHearingListener,
    );

    if (mounted) {
      setState(() {
        _lastSpokenText = trimmed;
        if (clearAfter) {
          _recognizedWordStream.clear();
          _candidates = const [];
          _topWords = const [];
          _selectedCandidateIdx = 0;
          _lastAppendedWord = '';
          _recognizedRawHint = usedAi ? 'AI 语音已播报，可继续比划下一句' : '语音已播报，可继续比划下一句';
        }
      });
    }
  }

  Future<void> _showSignTextEditModal() async {
    final initial = _candidates.isNotEmpty
        ? _candidates[_selectedCandidateIdx]
        : _recognizedWordStream.join('');
    final ctrl = TextEditingController(text: initial);
    setWebIframesInteractive(false);
    String? submitted;
    try {
      submitted = await showModalBottomSheet<String>(
        context: context,
        isScrollControlled: true,
        backgroundColor: AppColors.canvas,
        shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        ),
        builder: (ctx) => Padding(
          padding: EdgeInsets.fromLTRB(
            AppSpacing.lg,
            AppSpacing.lg,
            AppSpacing.lg,
            MediaQuery.of(ctx).viewInsets.bottom + AppSpacing.lg,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Text('手势识别结果微调 / AI 语音播报', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
              const SizedBox(height: 6),
              const Text(
                '可补充或微调手语识别文字，确认后将使用自然 AI 普通话语音清晰读给对方听。',
                style: TextStyle(fontSize: 12, color: AppColors.inkSecondary),
              ),
              const SizedBox(height: AppSpacing.md),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: const [
                  '你好，这杯拿铁麻烦少冰，谢谢！',
                  '你好，请问医院挂号处在哪里？',
                  '谢谢你的耐心帮助，再见！',
                ].map((s) {
                  return ActionChip(
                    label: Text(s, style: const TextStyle(fontSize: 12)),
                    onPressed: () => Navigator.of(ctx).pop(s),
                  );
                }).toList(),
              ),
              const SizedBox(height: AppSpacing.md),
              TextField(
                controller: ctrl,
                autofocus: true,
                decoration: const InputDecoration(hintText: '输入或微调要播报给对方的话...'),
                onSubmitted: (v) => Navigator.of(ctx).pop(v),
              ),
              const SizedBox(height: AppSpacing.md),
              FilledButton(
                onPressed: () => Navigator.of(ctx).pop(ctrl.text),
                child: const Text('确认并准备 AI 语音播报', maxLines: 1),
              ),
            ],
          ),
        ),
      );
    } finally {
      setWebIframesInteractive(true);
      ctrl.dispose();
    }
    if (submitted != null && submitted.trim().isNotEmpty && mounted) {
      final clean = submitted.trim();
      setState(() {
        _recognizedWordStream
          ..clear()
          ..add(clean);
        _candidates = [clean];
        _selectedCandidateIdx = 0;
        _recognizedRawHint = '已就绪，点击下方按钮 AI 语音播报';
      });
    }
  }

  Future<void> _confirmAndSpeak() async {
    final sentence = _candidates.isNotEmpty
        ? _candidates[_selectedCandidateIdx]
        : _recognizedWordStream.join('');
    if (sentence.trim().isEmpty) return;
    await _speakTextWithAiVoice(sentence, clearAfter: true, recordLog: true);
  }

  void _toggleSpeed() {
    setState(() {
      _signSpeed = _signSpeed == 1.0 ? 1.25 : (_signSpeed == 1.25 ? 0.75 : 1.0);
    });
    if (ApiWsClient.isStandaloneCloud) {
      UnityBridgeService.instance.setPlaybackSpeed(_signSpeed, targetMode: Unity3DMode.signStudio);
    }
  }

  Future<void> _appendQuickSignWord(String word) async {
    setState(() {
      if (_recognizedWordStream.length >= 12) {
        _recognizedWordStream.removeAt(0);
      }
      _recognizedWordStream.add(word);
      _lastAppendedWord = word;
      _recognizedRawHint = '已添加手势词「$word」（共 ${_recognizedWordStream.length} 词）';
    });
    await _refreshCandidatesForStream();
  }

  String _micBadgeText() {
    if (_synthesizing) return '生成手语中...';
    if (_echoShield) return '播报防回声中';
    switch (_micState) {
      case 'speaking':
        return '收音中 · 点此翻译';
      case 'transcribing':
        return '语音识别中...';
      case 'listening':
        return '待机收音中';
      case 'stopped':
        return '点击恢复收音';
      case 'error':
        return '手动输入模式';
      default:
        return '点击开启收音';
    }
  }

  Color _micBadgeBg() {
    if (_echoShield) return AppColors.warningSoft;
    if (_micState == 'speaking' || _micState == 'transcribing') return AppColors.accent;
    if (_micState == 'need_tap' || _micState == 'stopped') return AppColors.accentSoft;
    return AppColors.surface.withValues(alpha: 0.94);
  }

  Color _micBadgeFg() {
    if (_echoShield) return AppColors.warning;
    if (_micState == 'speaking' || _micState == 'transcribing') return Colors.white;
    return AppColors.accentInk;
  }

  Future<void> _showHistorySheet() async {
    setWebIframesInteractive(false);
    try {
      await showModalBottomSheet<void>(
        context: context,
        backgroundColor: AppColors.canvas,
        shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        ),
        builder: (ctx) => SafeArea(
          child: Padding(
            padding: const EdgeInsets.all(AppSpacing.lg),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const Text('本次双边对话记录', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
                const SizedBox(height: AppSpacing.md),
                if (_conversationLog.isEmpty)
                  const Padding(
                    padding: EdgeInsets.symmetric(vertical: 24),
                    child: Text('暂无对话记录，开始双向沟通后会自动留存。', style: TextStyle(color: AppColors.inkSecondary)),
                  )
                else
                  ConstrainedBox(
                    constraints: const BoxConstraints(maxHeight: 320),
                    child: ListView.separated(
                      shrinkWrap: true,
                      itemCount: _conversationLog.length,
                      separatorBuilder: (_, __) => const Divider(height: 16),
                      itemBuilder: (_, i) {
                        final item = _conversationLog[i];
                        return Row(
                          crossAxisAlignment: CrossAxisAlignment.center,
                          children: [
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(item['role']!, style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary)),
                                  const SizedBox(height: 2),
                                  Text(item['text']!, style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w500)),
                                ],
                              ),
                            ),
                            TextButton(
                              onPressed: _echoShield
                                  ? null
                                  : () {
                                      Navigator.of(ctx).pop();
                                      _speakTextWithAiVoice(item['text']!, clearAfter: false, recordLog: false);
                                    },
                              child: const Text('AI 朗读', maxLines: 1, style: TextStyle(fontSize: 12)),
                            ),
                          ],
                        );
                      },
                    ),
                  ),
              ],
            ),
          ),
        ),
      );
    } finally {
      setWebIframesInteractive(true);
    }
  }

  @override
  void dispose() {
    _nextSentenceTimer?.cancel();
    if (kIsWeb) stopWebMicVad();
    _engineEventSub?.cancel();
    _wsSub?.cancel();
    _ws?.sink.close();
    _cameraController?.dispose();
    _audio.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final currentText = _candidates.isNotEmpty
        ? _candidates[_selectedCandidateIdx]
        : _recognizedWordStream.join('');
    final hasSignedOnce = _lastClipQueue.isNotEmpty || _hearingTranscript.isNotEmpty;

    return Scaffold(
      appBar: AppBar(
        leadingWidth: 84,
        leading: TextButton(
          onPressed: _showHistorySheet,
          child: const Text('对话记录', maxLines: 1, style: TextStyle(color: AppColors.inkSecondary, fontSize: 13)),
        ),
        title: const Text('沟通'),
        actions: [
          TextButton(
            onPressed: () => showAvatarCustomizerSheet(context),
            child: const Text('人物形象', maxLines: 1, style: TextStyle(color: AppColors.inkSecondary, fontSize: 13)),
          ),
        ],
      ),
      body: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(AppSpacing.lg, AppSpacing.xs, AppSpacing.lg, AppSpacing.md),
          child: Column(
            children: [
              // 上半屏 55%：无痕满屏棚拍画布 + 林清待机呼吸 / 完整语音连贯比划 + 字幕与重播/循环控制
              Expanded(
                flex: 55,
                child: Column(
                  children: [
                    Expanded(
                      child: Container(
                        decoration: BoxDecoration(
                          color: _studioBg,
                          borderRadius: BorderRadius.circular(AppRadius.card),
                          border: Border.all(color: AppColors.border),
                        ),
                        clipBehavior: Clip.antiAlias,
                        child: Stack(
                          fit: StackFit.expand,
                          children: [
                            buildDigitalHumanStage(
                              idleUrl: ApiWsClient.isStandaloneCloud
                                  ? 'dh_static/idle.mp4'
                                  : '${ApiWsClient.baseUrl}/api/digital-human/idle.mp4',
                              clipQueue: _activeClipQueue,
                              playbackRate: _signSpeed,
                              loop: _repeatSign && _pendingHearingQueue.isEmpty,
                              replayToken: _replayToken,
                              onClipIndexChanged: _onClipIndexChanged,
                              onPlaybackDone: _onDhPlaybackDone,
                            ),
                            // 右上角：真实本地收音状态与一键启停/立即翻译控制
                            Positioned(
                              top: 10,
                              right: 10,
                              child: InkWell(
                                onTap: _handleMicPillTap,
                                borderRadius: BorderRadius.circular(AppRadius.pill),
                                child: Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 5),
                                  decoration: BoxDecoration(
                                    color: _micBadgeBg(),
                                    borderRadius: BorderRadius.circular(AppRadius.pill),
                                    border: Border.all(
                                      color: _echoShield
                                          ? AppColors.warning.withValues(alpha: 0.4)
                                          : (_micState == 'speaking' || _micState == 'need_tap'
                                              ? AppColors.accent
                                              : AppColors.border),
                                    ),
                                  ),
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      Container(
                                        width: 7,
                                        height: 7,
                                        margin: const EdgeInsets.only(right: 6),
                                        decoration: BoxDecoration(
                                          shape: BoxShape.circle,
                                          color: _echoShield
                                              ? AppColors.warning
                                              : (_micState == 'speaking'
                                                  ? Colors.white
                                                  : (_micState == 'listening'
                                                      ? AppColors.accent
                                                      : AppColors.inkSecondary)),
                                        ),
                                      ),
                                      Text(
                                        _micBadgeText(),
                                        maxLines: 1,
                                        style: TextStyle(
                                          fontSize: 12,
                                          fontWeight: FontWeight.w600,
                                          color: _micBadgeFg(),
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                            ),
                            // 左下角静默待机轻提示（仅在待机态且尚未播报时显示）
                            if (_activeClipQueue.isEmpty && !_synthesizing)
                              Positioned(
                                left: 10,
                                bottom: 10,
                                child: IgnorePointer(
                                  child: Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                                    decoration: BoxDecoration(
                                      color: AppColors.surface.withValues(alpha: 0.90),
                                      borderRadius: BorderRadius.circular(AppRadius.pill),
                                      border: Border.all(color: AppColors.border),
                                    ),
                                    child: Text(
                                      _micNotice.isNotEmpty && _micState == 'error'
                                          ? '待机中 · 点下方输入'
                                          : '待机中',
                                      maxLines: 1,
                                      style: const TextStyle(
                                        fontSize: 11,
                                        fontWeight: FontWeight.w500,
                                        color: AppColors.inkSecondary,
                                      ),
                                    ),
                                  ),
                                ),
                              ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: AppSpacing.sm),
                    // 字幕条 + 逐词同步高亮 + 重播 / 循环 / 调速
                    Container(
                      width: double.infinity,
                      padding: const EdgeInsets.fromLTRB(12, 9, 8, 9),
                      decoration: BoxDecoration(
                        color: AppColors.surface,
                        borderRadius: BorderRadius.circular(AppRadius.card),
                        border: Border.all(color: AppColors.border),
                      ),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.center,
                        children: [
                          Expanded(
                            child: InkWell(
                              onTap: _showHearingInputModal,
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Text(
                                    _hearingTranscript.isEmpty
                                        ? '等待对方说话，或点此手动输入文字'
                                        : _hearingTranscript,
                                    maxLines: 2,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      fontSize: _hearingTranscript.isEmpty ? 14 : 16,
                                      fontWeight: _hearingTranscript.isEmpty ? FontWeight.w400 : FontWeight.w600,
                                      color: _hearingTranscript.isEmpty ? AppColors.inkSecondary : AppColors.inkPrimary,
                                      height: 1.32,
                                    ),
                                  ),
                                  if (_currentGlossSeq.isNotEmpty) ...[
                                    const SizedBox(height: 5),
                                    SingleChildScrollView(
                                      scrollDirection: Axis.horizontal,
                                      child: Row(
                                        children: List.generate(_currentGlossSeq.length, (i) {
                                          final active = i == _activeGlossIdx;
                                          final g = _currentGlossSeq[i]['gloss'].toString();
                                          return Container(
                                            margin: const EdgeInsets.only(right: 5),
                                            padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                                            decoration: BoxDecoration(
                                              color: active ? AppColors.accent : AppColors.surfaceSubtle,
                                              borderRadius: BorderRadius.circular(6),
                                            ),
                                            child: Text(
                                              g,
                                              maxLines: 1,
                                              style: TextStyle(
                                                fontSize: 12,
                                                fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                                                color: active ? Colors.white : AppColors.inkSecondary,
                                              ),
                                            ),
                                          );
                                        }),
                                      ),
                                    ),
                                  ],
                                  if (_pendingHearingQueue.isNotEmpty) ...[
                                    const SizedBox(height: 6),
                                    Row(
                                      children: [
                                        InkWell(
                                          onTap: _showPendingQueueSheet,
                                          borderRadius: BorderRadius.circular(AppRadius.pill),
                                          child: Container(
                                            padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                                            decoration: BoxDecoration(
                                              color: AppColors.accentSoft,
                                              borderRadius: BorderRadius.circular(AppRadius.pill),
                                            ),
                                            child: Text(
                                              '待播 ${_pendingHearingQueue.length} 句',
                                              maxLines: 1,
                                              style: const TextStyle(
                                                fontSize: 11,
                                                fontWeight: FontWeight.w600,
                                                color: AppColors.accentInk,
                                              ),
                                            ),
                                          ),
                                        ),
                                        const SizedBox(width: 6),
                                        Expanded(
                                          child: InkWell(
                                            onTap: _showPendingQueueSheet,
                                            child: Text(
                                              '下一句：${_pendingHearingQueue.first.text}',
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                              style: const TextStyle(fontSize: 11, color: AppColors.inkSecondary),
                                            ),
                                          ),
                                        ),
                                        InkWell(
                                          onTap: _playNextQueuedSentence,
                                          borderRadius: BorderRadius.circular(6),
                                          child: const Padding(
                                            padding: EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                                            child: Text(
                                              '播下句',
                                              maxLines: 1,
                                              style: TextStyle(
                                                fontSize: 11,
                                                fontWeight: FontWeight.w600,
                                                color: AppColors.accentInk,
                                              ),
                                            ),
                                          ),
                                        ),
                                      ],
                                    ),
                                  ],
                                ],
                              ),
                            ),
                          ),
                          const SizedBox(width: 6),
                          Column(
                            mainAxisSize: MainAxisSize.min,
                            crossAxisAlignment: CrossAxisAlignment.end,
                            children: [
                              OutlinedButton(
                                onPressed: hasSignedOnce ? _replayHearingSign : _showHearingInputModal,
                                style: OutlinedButton.styleFrom(
                                  minimumSize: const Size(64, 30),
                                  padding: const EdgeInsets.symmetric(horizontal: 10),
                                ),
                                child: Text(hasSignedOnce ? '重播' : '输入', maxLines: 1, style: const TextStyle(fontSize: 12)),
                              ),
                              const SizedBox(height: 4),
                              Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  InkWell(
                                    onTap: _toggleRepeat,
                                    borderRadius: BorderRadius.circular(6),
                                    child: Container(
                                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                      decoration: BoxDecoration(
                                        color: _repeatSign ? AppColors.accentSoft : Colors.transparent,
                                        borderRadius: BorderRadius.circular(6),
                                      ),
                                      child: Text(
                                        _repeatSign ? '循环开' : '单次',
                                        maxLines: 1,
                                        style: TextStyle(
                                          fontSize: 11,
                                          fontWeight: _repeatSign ? FontWeight.w600 : FontWeight.w400,
                                          color: _repeatSign ? AppColors.accentInk : AppColors.inkSecondary,
                                        ),
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 4),
                                  InkWell(
                                    onTap: _toggleSpeed,
                                    borderRadius: BorderRadius.circular(6),
                                    child: Padding(
                                      padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                                      child: Text(
                                        _signSpeed == 1.0 ? '原速' : '${_signSpeed}x',
                                        maxLines: 1,
                                        style: const TextStyle(
                                          fontSize: 11,
                                          color: AppColors.accentInk,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: AppSpacing.md),
              // 下半屏 45%：前置摄像头 42 点连续多词识别 -> 忠实直接输出（零套话前缀）-> 确认并播报
              Expanded(
                flex: 45,
                child: Container(
                  padding: const EdgeInsets.all(AppSpacing.md),
                  decoration: BoxDecoration(
                    color: AppColors.surface,
                    borderRadius: BorderRadius.circular(AppRadius.card),
                    border: Border.all(color: AppColors.border),
                  ),
                  child: Column(
                    children: [
                      Expanded(
                        child: Row(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            // 左侧：离线 MediaPipe 连续手语捕捉
                            AspectRatio(
                              aspectRatio: 0.85,
                              child: ClipRRect(
                                borderRadius: BorderRadius.circular(AppRadius.control),
                                child: kIsWeb
                                    ? buildWebEmbedFrame(
                                        url: 'mediapipe/camera_hand_tracker.html?mode=comm',
                                        allowCamera: true,
                                      )
                                    : (_cameraController != null && _cameraController!.value.isInitialized
                                        ? CameraPreview(_cameraController!)
                                        : Container(
                                            color: AppColors.surfaceSubtle,
                                            alignment: Alignment.center,
                                            padding: const EdgeInsets.all(8),
                                            child: const Text(
                                              '前置视频手势识别区\n请授予摄像头权限',
                                              textAlign: TextAlign.center,
                                              style: TextStyle(fontSize: 12, color: AppColors.inkSecondary),
                                            ),
                                          )),
                              ),
                            ),
                            const SizedBox(width: AppSpacing.md),
                            // 右侧：连贯识别词流 + 直接结果（零前缀套话）+ 退格/清空/候选纠偏
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  Row(
                                    children: [
                                      Expanded(
                                        child: Text(
                                          _recognizedRawHint,
                                          maxLines: 1,
                                          overflow: TextOverflow.ellipsis,
                                          style: const TextStyle(fontSize: 11, color: AppColors.accentInk),
                                        ),
                                      ),
                                      if (_recognizedWordStream.isNotEmpty) ...[
                                        InkWell(
                                          onTap: _popLastWord,
                                          child: const Padding(
                                            padding: EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                                            child: Text('删词', maxLines: 1, style: TextStyle(fontSize: 11, color: AppColors.inkSecondary)),
                                          ),
                                        ),
                                        InkWell(
                                          onTap: _clearRecognizedStream,
                                          child: const Padding(
                                            padding: EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                                            child: Text('清空', maxLines: 1, style: TextStyle(fontSize: 11, color: AppColors.danger)),
                                          ),
                                        ),
                                      ],
                                    ],
                                  ),
                                  if (_recognizedWordStream.isNotEmpty) ...[
                                    const SizedBox(height: 4),
                                    SingleChildScrollView(
                                      scrollDirection: Axis.horizontal,
                                      child: Row(
                                        children: _recognizedWordStream.asMap().entries.map((entry) {
                                          final isLast = entry.key == _recognizedWordStream.length - 1;
                                          return Container(
                                            margin: const EdgeInsets.only(right: 5),
                                            padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                                            decoration: BoxDecoration(
                                              color: isLast ? AppColors.accentSoft : AppColors.surfaceSubtle,
                                              borderRadius: BorderRadius.circular(6),
                                              border: Border.all(
                                                color: isLast ? AppColors.accent.withValues(alpha: 0.45) : AppColors.border,
                                              ),
                                            ),
                                            child: Text(
                                              entry.value,
                                              maxLines: 1,
                                              style: TextStyle(
                                                fontSize: 11,
                                                fontWeight: isLast ? FontWeight.w600 : FontWeight.w400,
                                                color: isLast ? AppColors.accentInk : AppColors.inkPrimary,
                                              ),
                                            ),
                                          );
                                        }).toList(),
                                      ),
                                    ),
                                  ],
                                  if (_topWords.length > 1) ...[
                                    const SizedBox(height: 4),
                                    SingleChildScrollView(
                                      scrollDirection: Axis.horizontal,
                                      child: Row(
                                        children: _topWords.map((item) {
                                          final w = item['word']?.toString() ?? '';
                                          final pct = (((item['confidence'] as num?)?.toDouble() ?? 0.0) * 100).round();
                                          return Padding(
                                            padding: const EdgeInsets.only(right: 5),
                                            child: InkWell(
                                              onTap: () => _pickAlternativeWord(w),
                                              borderRadius: BorderRadius.circular(AppRadius.pill),
                                              child: Container(
                                                padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                                                decoration: BoxDecoration(
                                                  color: AppColors.surfaceSubtle,
                                                  borderRadius: BorderRadius.circular(AppRadius.pill),
                                                  border: Border.all(color: AppColors.border),
                                                ),
                                                child: Text(
                                                  '$w $pct%',
                                                  maxLines: 1,
                                                  style: const TextStyle(fontSize: 10, color: AppColors.inkSecondary),
                                                ),
                                              ),
                                            ),
                                          );
                                        }).toList(),
                                      ),
                                    ),
                                  ],
                                  const SizedBox(height: 6),
                                  InkWell(
                                    onTap: _showSignTextEditModal,
                                    borderRadius: BorderRadius.circular(8),
                                    child: Padding(
                                      padding: const EdgeInsets.symmetric(vertical: 2),
                                      child: Text(
                                        currentText.isEmpty ? '比划手势后直接显示，点此也可微调' : currentText,
                                        maxLines: 3,
                                        overflow: TextOverflow.ellipsis,
                                        style: TextStyle(
                                          fontSize: currentText.isEmpty ? 13 : 18,
                                          fontWeight: currentText.isEmpty ? FontWeight.w400 : FontWeight.w600,
                                          color: currentText.isEmpty ? AppColors.inkSecondary : AppColors.inkPrimary,
                                          height: 1.35,
                                        ),
                                      ),
                                    ),
                                  ),
                                  if (ApiWsClient.isStandaloneCloud) ...[
                                    const SizedBox(height: 6),
                                    SingleChildScrollView(
                                      scrollDirection: Axis.horizontal,
                                      child: Row(
                                        children: ['你好', '少冰', '谢谢', '挂号', '请问', '没问题'].map((w) {
                                          return Padding(
                                            padding: const EdgeInsets.only(right: 5),
                                            child: InkWell(
                                              onTap: () => _appendQuickSignWord(w),
                                              borderRadius: BorderRadius.circular(AppRadius.pill),
                                              child: Container(
                                                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                                                decoration: BoxDecoration(
                                                  color: AppColors.surfaceSubtle,
                                                  borderRadius: BorderRadius.circular(AppRadius.pill),
                                                  border: Border.all(color: AppColors.border),
                                                ),
                                                child: Text(
                                                  '+ $w',
                                                  maxLines: 1,
                                                  style: const TextStyle(fontSize: 11, color: AppColors.accentInk),
                                                ),
                                              ),
                                            ),
                                          );
                                        }).toList(),
                                      ),
                                    ),
                                  ],
                                  if (_candidates.length > 1) ...[
                                    const SizedBox(height: AppSpacing.xs),
                                    Wrap(
                                      spacing: 6,
                                      runSpacing: 6,
                                      children: List.generate(_candidates.length, (i) {
                                        final active = i == _selectedCandidateIdx;
                                        return InkWell(
                                          onTap: () => setState(() => _selectedCandidateIdx = i),
                                          borderRadius: BorderRadius.circular(AppRadius.pill),
                                          child: Container(
                                            padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 3),
                                            decoration: BoxDecoration(
                                              color: active ? AppColors.accentSoft : AppColors.surfaceSubtle,
                                              borderRadius: BorderRadius.circular(AppRadius.pill),
                                            ),
                                            child: Text(
                                              i == 0 ? '原词直出' : '顺句 $i',
                                              maxLines: 1,
                                              style: TextStyle(
                                                fontSize: 11,
                                                fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                                                color: active ? AppColors.accentInk : AppColors.inkSecondary,
                                              ),
                                            ),
                                          ),
                                        );
                                      }),
                                    ),
                                  ],
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(height: AppSpacing.md),
                      Row(
                        children: [
                          OutlinedButton(
                            onPressed: _echoShield ? null : _toggleAiVoice,
                            style: OutlinedButton.styleFrom(
                              minimumSize: const Size(74, 44),
                              padding: const EdgeInsets.symmetric(horizontal: 10),
                            ),
                            child: Text(
                              _aiVoiceId == 'zh-CN-XiaoxiaoNeural' ? 'AI女声' : 'AI男声',
                              maxLines: 1,
                              style: const TextStyle(fontSize: 12),
                            ),
                          ),
                          const SizedBox(width: AppSpacing.sm),
                          Expanded(
                            child: FilledButton(
                              onPressed: _echoShield
                                  ? null
                                  : (currentText.isNotEmpty
                                      ? _confirmAndSpeak
                                      : (_lastSpokenText.isNotEmpty
                                          ? () => _speakTextWithAiVoice(_lastSpokenText, clearAfter: false, recordLog: false)
                                          : null)),
                              child: Text(
                                _echoShield
                                    ? 'AI 语音播报中...'
                                    : (currentText.isNotEmpty
                                        ? '确认并 AI 语音播报'
                                        : (_lastSpokenText.isNotEmpty ? '重播上次 AI 语音' : '确认并 AI 语音播报')),
                                maxLines: 1,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
