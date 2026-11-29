import 'dart:async';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';

import '../../bridge/digital_human_view_stub.dart'
    if (dart.library.js_interop) '../../bridge/digital_human_view_web.dart';
import '../../bridge/unity_bridge_service.dart';
import '../../bridge/web_embed_frame_stub.dart'
    if (dart.library.js_interop) '../../bridge/web_embed_frame_web.dart';
import '../../services/api_ws_client.dart';
import '../../services/haptics_service.dart';
import '../../theme/app_theme.dart';
import 'dialogue_result_page.dart';

/// 活动一：2D 原创 AI 真人手语主播「林清」× 前置摄像头 328 词双手动态手语对话挑战。
class DialogueLivePage extends StatefulWidget {
  const DialogueLivePage({super.key});

  @override
  State<DialogueLivePage> createState() => _DialogueLivePageState();
}

class _DialogueLivePageState extends State<DialogueLivePage> {
  final ApiWsClient _api = ApiWsClient();
  StreamSubscription? _camSub;

  String? _sessionId;
  String _scenario = '咖啡店点单';
  int _round = 1;
  int _totalRounds = 3;
  String _aiText = '';
  String _hint = '';
  String _activeGloss = '';
  bool _showHint = true;
  bool _loading = true;
  bool _synthesizing = false;
  bool _repeatSign = false;
  double _signSpeed = 1.0;
  List<Map<String, dynamic>> _activeClipQueue = [];
  List<Map<String, dynamic>> _lastClipQueue = [];
  String? _activeDhVideoUrl;
  String? _lastDhVideoUrl;
  int _replayToken = 0;

  double _lastHandConf = 0.92;
  DateTime _roundStartAt = DateTime.now();
  final TextEditingController _recognizedSignCtrl = TextEditingController();

  @override
  void initState() {
    super.initState();
    _camSub = UnityBridgeService.instance.events.listen((msg) {
      if (!mounted) return;
      if (msg['type']?.toString() == 'CAMERA_GESTURE_DIALOGUE') {
        _handleDialogueCameraGesture(msg);
      }
    });
    _startSession();
  }

  Future<void> _synthesizeAiRoundSign(List<Map<String, dynamic>> seq, String fallbackText) async {
    if (mounted) setState(() => _synthesizing = true);
    try {
      // 优先走 <2ms 零编码自然语速队列 (18fps, 1.0s/词)，播完一次回待机，随时可点重播或切换循环！
      final payload = seq.isNotEmpty ? {'gloss_sequence': seq} : {'text': fallbackText};
      final res = await _api.postJson('/api/digital-human/queue', payload);
      final rawQueue = (res['queue'] as List?)?.whereType<Map>().map((e) {
            final m = Map<String, dynamic>.from(e);
            final u = m['url']?.toString() ?? '';
            if (u.isNotEmpty && !u.startsWith('http') && !u.startsWith('dh_static/')) {
              m['url'] = '${ApiWsClient.baseUrl}$u';
            }
            return m;
          }).toList() ??
          const <Map<String, dynamic>>[];
      if (rawQueue.isNotEmpty) {
        if (mounted) {
          setState(() {
            _lastClipQueue = rawQueue;
            _activeClipQueue = rawQueue;
            _activeDhVideoUrl = null;
            _lastDhVideoUrl = null;
            _replayToken += 1;
          });
        }
        return;
      }
      final fallbackRes = await _api.postJson('/api/digital-human/synthesize', {
        ...payload,
        'fluent': true,
      });
      final vUrl = fallbackRes['video_url']?.toString() ?? '';
      if (mounted && vUrl.isNotEmpty) {
        final resolved = vUrl.startsWith('dh_static/') ? vUrl : '${ApiWsClient.baseUrl}$vUrl';
        setState(() {
          _activeClipQueue = const [];
          _lastClipQueue = const [];
          _lastDhVideoUrl = resolved;
          _activeDhVideoUrl = resolved;
          _replayToken += 1;
        });
      }
    } catch (_) {
    } finally {
      if (mounted) setState(() => _synthesizing = false);
    }
  }

  Future<void> _handleDialogueCameraGesture(Map<String, dynamic> msg) async {
    try {
      final lmRaw = msg['landmarks'];
      final twoHandRaw = msg['twoHandFrames'];
      final aspect = (msg['aspect'] as num?)?.toDouble() ?? (4.0 / 3.0);
      final recMode = msg['recognitionMode']?.toString() ?? 'auto';
      final frame = (lmRaw is List)
          ? lmRaw.map((pt) => (pt as List).map((v) => (v as num).toDouble()).toList()).toList()
          : const <List<double>>[];

      final res = await _api.postJson('/api/live/recognize-gesture', {
        'frames': frame.isNotEmpty ? [frame] : const [],
        'two_hand_frames': twoHandRaw is List ? twoHandRaw : const [],
        'aspect_ratio': aspect,
        'mode': recMode,
        'hearing_context': _aiText,
      });
      final words = (res['gloss_words'] as List?)?.map((e) => e.toString()).where((e) => e.isNotEmpty).toList() ?? [];
      final conf = (res['confidence'] as num?)?.toDouble() ?? 0.9;
      if (words.isNotEmpty && mounted) {
        final cur = _recognizedSignCtrl.text.trim();
        final next = cur.isEmpty ? words.join(' ') : '$cur ${words.join(' ')}';
        setState(() {
          _recognizedSignCtrl.text = next;
          _lastHandConf = conf.clamp(0.55, 0.99);
        });
        HapticsService.newHearingCaption();
      }
    } catch (_) {}
  }

  Future<void> _startSession({String? scenario}) async {
    setState(() => _loading = true);
    try {
      final res = await _api.postJson('/api/activity/dialogue/start', {
        'user_id': 'demo_user',
        'nickname': '林清',
        'scenario': scenario,
      });
      final seq = (res['ai_gloss_sequence'] as List).cast<Map<String, dynamic>>();
      final aiText = res['ai_text'].toString();
      setState(() {
        _sessionId = res['session_id'].toString();
        _scenario = res['scenario'].toString();
        _round = res['round_index'] as int;
        _totalRounds = res['total_rounds'] as int;
        _aiText = aiText;
        _hint = res['hint'].toString();
        _activeGloss = seq.map((e) => e['gloss']).join(' · ');
        _roundStartAt = DateTime.now();
      });
      await _synthesizeAiRoundSign(seq, aiText);
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _submitRound() async {
    if (_sessionId == null) return;
    final reply = _recognizedSignCtrl.text.trim().isEmpty ? '你好 谢谢 没问题' : _recognizedSignCtrl.text.trim();
    final glossWords = reply.split(RegExp(r'[\s，。]+')).where((e) => e.isNotEmpty).toList();
    final elapsedSec = DateTime.now().difference(_roundStartAt).inMilliseconds / 1000.0;
    setState(() => _loading = true);

    try {
      final res = await _api.postJson('/api/activity/dialogue/submit-round', {
        'session_id': _sessionId,
        'user_gloss_words': glossWords,
        'user_sentence': reply,
        'handshape_conf': _lastHandConf,
        'response_seconds': elapsedSec.clamp(1.0, 20.0),
      });
      await HapticsService.confirmSpeak();
      _recognizedSignCtrl.clear();

      if (res['finished'] == true && mounted) {
        await Navigator.of(context).push(
          MaterialPageRoute(
            builder: (_) => DialogueResultPage(result: res['result'] as Map<String, dynamic>),
          ),
        );
        if (mounted) Navigator.of(context).pop(true);
        return;
      }

      final seq = (res['ai_gloss_sequence'] as List).cast<Map<String, dynamic>>();
      final aiText = res['ai_text'].toString();
      setState(() {
        _round = res['round_index'] as int;
        _aiText = aiText;
        _hint = res['hint'].toString();
        _activeGloss = seq.map((e) => e['gloss']).join(' · ');
        _roundStartAt = DateTime.now();
      });
      await _synthesizeAiRoundSign(seq, aiText);
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  void _onAiPlaybackDone() {
    if (!mounted || _repeatSign) return;
    setState(() {
      _activeClipQueue = const [];
      _activeDhVideoUrl = null;
    });
  }

  void _replayAiSign() {
    if (_lastClipQueue.isNotEmpty) {
      setState(() {
        _activeClipQueue = List<Map<String, dynamic>>.from(_lastClipQueue);
        _replayToken += 1;
      });
      HapticsService.newHearingCaption();
    } else if (_lastDhVideoUrl != null && _lastDhVideoUrl!.isNotEmpty) {
      setState(() {
        _activeDhVideoUrl = _lastDhVideoUrl;
        _replayToken += 1;
      });
      HapticsService.newHearingCaption();
    }
  }

  void _toggleRepeat() {
    setState(() {
      _repeatSign = !_repeatSign;
      if (_repeatSign && _activeClipQueue.isEmpty && _lastClipQueue.isNotEmpty) {
        _activeClipQueue = List<Map<String, dynamic>>.from(_lastClipQueue);
        _replayToken += 1;
      } else if (_repeatSign && _activeDhVideoUrl == null && _lastDhVideoUrl != null) {
        _activeDhVideoUrl = _lastDhVideoUrl;
        _replayToken += 1;
      }
    });
  }

  void _toggleSpeed() {
    setState(() {
      _signSpeed = _signSpeed == 1.0 ? 0.75 : (_signSpeed == 0.75 ? 0.5 : 1.0);
    });
  }

  @override
  void dispose() {
    _camSub?.cancel();
    _recognizedSignCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('$_scenario · 第 $_round/$_totalRounds 轮'),
        actions: [
          TextButton(
            onPressed: () => setState(() => _showHint = !_showHint),
            child: Text(_showHint ? '切纯手语' : '开提示'),
          ),
        ],
      ),
      body: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(AppSpacing.lg, AppSpacing.xs, AppSpacing.lg, AppSpacing.md),
          child: Column(
            children: [
              // 上半屏：100% 原创 2D AI 真人手语主播「林清」（禁用动漫形象）
              Expanded(
                flex: 48,
                child: Container(
                  width: double.infinity,
                  decoration: BoxDecoration(
                    color: const Color(0xFFF5F5F0),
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
                        activeVideoUrl: _activeDhVideoUrl,
                        clipQueue: _activeClipQueue.isNotEmpty ? _activeClipQueue : null,
                        playbackRate: _signSpeed,
                        loop: _repeatSign,
                        replayToken: _replayToken,
                        onPlaybackDone: _onAiPlaybackDone,
                      ),
                      Positioned(
                        top: 10,
                        left: 10,
                        child: Container(
                          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                          decoration: BoxDecoration(
                            color: AppColors.surface.withValues(alpha: 0.94),
                            borderRadius: BorderRadius.circular(AppRadius.pill),
                            border: Border.all(color: AppColors.border),
                          ),
                          child: Text(
                            _synthesizing
                                ? '提问生成中...'
                                : (_activeClipQueue.isEmpty && _activeDhVideoUrl == null
                                    ? '林清待机 · 可重播'
                                    : 'AI 主播 · 林清提问'),
                            maxLines: 1,
                            style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600, color: AppColors.accentInk),
                          ),
                        ),
                      ),
                      Positioned(
                        top: 10,
                        right: 10,
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            OutlinedButton(
                              onPressed: _toggleRepeat,
                              style: OutlinedButton.styleFrom(
                                backgroundColor: _repeatSign ? AppColors.accentSoft : AppColors.surface,
                                foregroundColor: _repeatSign ? AppColors.accentInk : AppColors.inkPrimary,
                                minimumSize: const Size(48, 30),
                                padding: const EdgeInsets.symmetric(horizontal: 8),
                              ),
                              child: Text(_repeatSign ? '循环开' : '单次', maxLines: 1, style: const TextStyle(fontSize: 11)),
                            ),
                            const SizedBox(width: 5),
                            OutlinedButton(
                              onPressed: _toggleSpeed,
                              style: OutlinedButton.styleFrom(
                                backgroundColor: AppColors.surface,
                                minimumSize: const Size(48, 30),
                                padding: const EdgeInsets.symmetric(horizontal: 8),
                              ),
                              child: Text(_signSpeed == 1.0 ? '原速' : '${_signSpeed}x', maxLines: 1, style: const TextStyle(fontSize: 11)),
                            ),
                            const SizedBox(width: 5),
                            OutlinedButton(
                              onPressed: _replayAiSign,
                              style: OutlinedButton.styleFrom(
                                backgroundColor: AppColors.surface,
                                minimumSize: const Size(48, 30),
                                padding: const EdgeInsets.symmetric(horizontal: 8),
                              ),
                              child: const Text('重播', maxLines: 1, style: TextStyle(fontSize: 11)),
                            ),
                          ],
                        ),
                      ),
                      if (_showHint && _aiText.isNotEmpty)
                        Positioned(
                          left: 10,
                          right: 10,
                          bottom: 10,
                          child: Container(
                            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                            decoration: BoxDecoration(
                              color: AppColors.surface.withValues(alpha: 0.95),
                              borderRadius: BorderRadius.circular(AppRadius.control),
                              border: Border.all(color: AppColors.border),
                            ),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  _aiText,
                                  maxLines: 2,
                                  overflow: TextOverflow.ellipsis,
                                  style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w600),
                                ),
                                if (_activeGloss.isNotEmpty) ...[
                                  const SizedBox(height: 2),
                                  Text(
                                    '手语词序：$_activeGloss',
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: const TextStyle(fontSize: 11, color: AppColors.accentInk),
                                  ),
                                ],
                              ],
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: AppSpacing.md),
              // 下半屏：移动端防裁切纵向排布（前置双手识别镜头 + 识别结果栏 + 完整提交按钮）
              Expanded(
                flex: 52,
                child: Container(
                  padding: const EdgeInsets.all(AppSpacing.md),
                  decoration: BoxDecoration(
                    color: AppColors.surface,
                    borderRadius: BorderRadius.circular(AppRadius.card),
                    border: Border.all(color: AppColors.border),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Text(
                        _showHint ? _hint : '请面向前置摄像头全程用手势作答',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary),
                      ),
                      const SizedBox(height: AppSpacing.sm),
                      Expanded(
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(AppRadius.control),
                          child: kIsWeb
                              ? buildWebEmbedFrame(
                                  url: 'mediapipe/camera_hand_tracker.html?mode=dialogue',
                                  allowCamera: true,
                                )
                              : Container(
                                  color: AppColors.surfaceSubtle,
                                  alignment: Alignment.center,
                                  child: const Text('前置双手手语识别镜头', style: TextStyle(fontSize: 12)),
                                ),
                        ),
                      ),
                      const SizedBox(height: AppSpacing.sm),
                      TextField(
                        controller: _recognizedSignCtrl,
                        maxLines: 1,
                        decoration: const InputDecoration(
                          isDense: true,
                          labelText: '摄像头识别到的手语词句',
                          hintText: '比划手势自动填入，如：你好 咖啡',
                        ),
                      ),
                      const SizedBox(height: AppSpacing.sm),
                      Row(
                        children: [
                          OutlinedButton(
                            onPressed: () => _recognizedSignCtrl.clear(),
                            style: OutlinedButton.styleFrom(
                              minimumSize: const Size(74, 44),
                              padding: const EdgeInsets.symmetric(horizontal: 14),
                            ),
                            child: const Text('清空', maxLines: 1),
                          ),
                          const SizedBox(width: AppSpacing.sm),
                          Expanded(
                            child: FilledButton(
                              onPressed: (_loading || _synthesizing) ? null : _submitRound,
                              style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(44)),
                              child: Text(
                                _loading
                                    ? (_aiText.isEmpty ? '题目加载中...' : '评分中...')
                                    : (_synthesizing ? '提问生成中...' : '提交本轮作答'),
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
