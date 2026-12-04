import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../../bridge/digital_human_view_stub.dart'
    if (dart.library.js_interop) '../../bridge/digital_human_view_web.dart';
import '../../bridge/unity_bridge_service.dart';
import '../../bridge/web_embed_frame_stub.dart'
    if (dart.library.js_interop) '../../bridge/web_embed_frame_web.dart';
import '../../services/api_ws_client.dart';
import '../../services/duplex_audio_service.dart';
import '../../services/haptics_service.dart';
import '../../theme/app_theme.dart';

/// 学习实验室（深藏青 AI 主播林清 + 实时摄像头双手跟练 + 视频逐势骨骼分析 + 图片五指骨骼诊断）：
/// 1) 文字转手势：逐字单步 / 全句连贯慢放示范 + 可展开前置摄像头实时跟练比对；
/// 2) 视频逐势：支持直拍/上传手语短视频，自动切分逐势识别、展示关键帧骨骼缩略图、一键 AI 语音朗读并联动林清慢放对照；
/// 3) 图片诊断：支持拍照/相册上传，返回带松绿骨骼与琥珀纠偏环的可视化标注图、全中文五指状态清单、0~100 评分与林清标准对照。
class LearnLabPage extends StatefulWidget {
  const LearnLabPage({super.key});

  @override
  State<LearnLabPage> createState() => _LearnLabPageState();
}

class _LearnLabPageState extends State<LearnLabPage> {
  static const List<String> _quickImageTargets = [
    '自动识别',
    '你好',
    '谢谢',
    '没问题',
    '请问',
    '地铁',
    '医生',
    '爱',
    '手机',
    '水',
    '稳',
    '再见',
  ];

  final ApiWsClient _api = ApiWsClient();
  final DuplexAudioService _audio = DuplexAudioService();
  final TextEditingController _textCtrl = TextEditingController(text: '你好，请问商店在哪里？');
  final ImagePicker _picker = ImagePicker();
  StreamSubscription? _camSub;

  int _modeIndex = 0; // 0: 文字转手势 | 1: 视频逐势 | 2: 图片诊断
  bool _loading = false;
  String _loadingHint = '';
  double _speed = 0.75;
  bool _fullSentenceMode = false;
  bool _cameraPracticeOpen = false;
  String _practiceFeedback = '开启摄像头后对着镜头模仿当前手语动作，系统实时核验是否标准';
  bool _practiceMatched = false;

  // 模式 0：文字转手势
  List<Map<String, dynamic>> _steps = [];
  List<Map<String, dynamic>> _dhSegments = [];
  List<Map<String, dynamic>> _activeClipQueue = [];
  String? _activeDhVideoUrl;
  int _replayToken = 0;
  int _selectedStep = 0;

  // 模式 1：视频逐势
  Map<String, dynamic>? _videoAnalysis;
  List<Map<String, dynamic>> _videoSegments = [];
  int _selectedVideoSeg = 0;
  String _videoRefGloss = '';
  List<Map<String, dynamic>> _videoRefQueue = [];
  int _videoRefToken = 0;
  double _videoRefSpeed = 0.75;
  bool _speakingVideoResult = false;

  // 模式 2：图片诊断
  String _selectedImageTarget = '自动识别';
  Map<String, dynamic>? _imageDiagnosis;
  Uint8List? _imageAnnotatedBytes;
  List<Map<String, dynamic>> _imageRefQueue = [];
  int _imageRefToken = 0;
  double _imageRefSpeed = 0.75;

  String? _uploadError;

  @override
  void initState() {
    super.initState();
    _audio.init();
    _breakdownText();
    _camSub = UnityBridgeService.instance.events.listen((msg) {
      if (!mounted) return;
      final type = msg['type']?.toString();
      if (type == 'CAMERA_GESTURE_LEARN' && _cameraPracticeOpen) {
        _evaluatePracticeCamera(msg);
      } else if (type == 'UNITY_EVENT' &&
          msg['event']?.toString() == 'GLOSS_STEP_ACTIVE' &&
          msg['mode']?.toString() == Unity3DMode.learnOrbit.wireName) {
        final idx = (msg['index'] as num?)?.toInt() ?? 0;
        if (_fullSentenceMode && idx >= 0 && idx < _steps.length && idx != _selectedStep) {
          setState(() => _selectedStep = idx);
        }
      }
    });
  }

  static Uint8List? _decodeDataUriImage(dynamic raw) {
    final s = raw?.toString() ?? '';
    if (s.isEmpty) return null;
    try {
      final comma = s.indexOf(',');
      final b64 = comma >= 0 ? s.substring(comma + 1) : s;
      return base64Decode(b64);
    } catch (_) {
      return null;
    }
  }

  Future<List<Map<String, dynamic>>> _fetchLinQingQueueForGloss(String gloss) async {
    final clean = gloss.trim();
    if (clean.isEmpty || clean == '未定型') return const [];
    try {
      final res = await _api.postJson('/api/digital-human/queue', {
        'gloss_sequence': [
          {'gloss': clean, 'clip_id': 'csl_$clean'}
        ],
      });
      return (res['queue'] as List?)?.whereType<Map>().map((e) {
            final m = Map<String, dynamic>.from(e);
            final u = m['url']?.toString() ?? '';
            if (u.isNotEmpty && !u.startsWith('http') && !u.startsWith('dh_static/')) {
              m['url'] = '${ApiWsClient.baseUrl}$u';
            }
            return m;
          }).toList() ??
          const <Map<String, dynamic>>[];
    } catch (_) {
      return const [];
    }
  }

  Future<void> _loadVideoRefDemo(String gloss) async {
    final queue = await _fetchLinQingQueueForGloss(gloss);
    if (!mounted) return;
    setState(() {
      _videoRefGloss = gloss;
      _videoRefQueue = queue;
      _videoRefToken += 1;
    });
  }

  Future<void> _loadImageRefDemo(String gloss) async {
    final queue = await _fetchLinQingQueueForGloss(gloss);
    if (!mounted) return;
    setState(() {
      _imageRefQueue = queue;
      _imageRefToken += 1;
    });
  }

  Future<void> _evaluatePracticeCamera(Map<String, dynamic> msg) async {
    final target = _steps.isNotEmpty ? _steps[_selectedStep]['gloss'].toString() : '';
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
        'hearing_context': target,
      });
      final glossWords = (res['gloss_words'] as List?)?.map((e) => e.toString()).toList() ?? const [];
      final topPreds = (res['top_predictions'] as List?)
              ?.whereType<Map>()
              .map((e) => e['word']?.toString() ?? '')
              .where((w) => w.isNotEmpty)
              .toList() ??
          const [];
      final topWord = glossWords.isNotEmpty ? glossWords.first : (topPreds.isNotEmpty ? topPreds.first : '');
      final confPct = (((res['confidence'] as num?)?.toDouble() ?? 0.0) * 100).round();
      final hit = target.isNotEmpty &&
          (topWord == target ||
              topPreds.take(3).contains(target) ||
              (topWord.isNotEmpty && (target.contains(topWord) || topWord.contains(target))));
      if (!mounted) return;
      setState(() {
        _practiceMatched = hit;
        _practiceFeedback = hit
            ? '跟练通过！检测到「$target」（匹配度 $confPct%），可切换下一个词继续练习'
            : '当前识别为「${topWord.isEmpty ? '未定型' : topWord}」（目标：「$target」），请对照上方 0.75x 慢放再试一次';
      });
      if (hit) {
        HapticsService.confirmSpeak();
      }
    } catch (_) {}
  }

  void _onDhTimeUpdate(double currentSec) {
    if (!mounted || !_fullSentenceMode || _dhSegments.isEmpty) return;
    for (final seg in _dhSegments) {
      final start = (seg['start_sec'] as num?)?.toDouble() ?? 0.0;
      final end = (seg['end_sec'] as num?)?.toDouble() ?? 0.0;
      final idx = (seg['index'] as num?)?.toInt() ?? 0;
      if (currentSec >= start && currentSec <= end + 0.05) {
        if (idx >= 0 && idx < _steps.length && idx != _selectedStep) {
          setState(() => _selectedStep = idx);
        }
        break;
      }
    }
  }

  Future<void> _breakdownText() async {
    final text = _textCtrl.text.trim();
    if (text.isEmpty) return;
    setState(() {
      _loading = true;
      _loadingHint = '正在拆解标准手势...';
    });
    try {
      final res = await _api.postJson('/api/learn/text-breakdown', {'text': text});
      final list = (res['steps'] as List).cast<Map<String, dynamic>>();
      setState(() {
        _steps = list;
        _selectedStep = 0;
        _practiceMatched = false;
      });
      if (list.isNotEmpty) {
        await _dispatchPlayback();
      }
    } catch (_) {
    } finally {
      if (mounted) {
        setState(() {
          _loading = false;
          _loadingHint = '';
        });
      }
    }
  }

  Future<void> _dispatchPlayback() async {
    if (_steps.isEmpty) return;
    final targetSeq = _fullSentenceMode ? _steps : [_steps[_selectedStep]];
    try {
      final res = await _api.postJson('/api/digital-human/queue', {
        'gloss_sequence': targetSeq,
      });
      final rawQueue = (res['queue'] as List?)?.whereType<Map>().map((e) {
            final m = Map<String, dynamic>.from(e);
            final u = m['url']?.toString() ?? '';
            if (u.isNotEmpty && !u.startsWith('http') && !u.startsWith('dh_static/')) {
              m['url'] = '${ApiWsClient.baseUrl}$u';
            }
            return m;
          }).toList() ??
          const <Map<String, dynamic>>[];
      if (mounted && rawQueue.isNotEmpty) {
        setState(() {
          _dhSegments = const [];
          _activeDhVideoUrl = null;
          _activeClipQueue = rawQueue;
          _replayToken += 1;
        });
      }
    } catch (_) {}
  }

  void _setPlaybackMode(bool playFull) {
    setState(() {
      _fullSentenceMode = playFull;
      _speed = playFull ? 1.0 : 0.75;
      if (playFull) _selectedStep = 0;
    });
    _dispatchPlayback();
  }

  void _selectStep(int idx) {
    if (idx < 0 || idx >= _steps.length) return;
    setState(() {
      _fullSentenceMode = false;
      _selectedStep = idx;
      _practiceMatched = false;
      _practiceFeedback = '请模仿「${_steps[idx]['gloss']}」的手形与轨迹，停顿即自动评分';
    });
    _dispatchPlayback();
  }

  Future<void> _pickAndAnalyzeVideo(ImageSource source) async {
    final file = await _picker.pickVideo(
      source: source,
      maxDuration: const Duration(seconds: 15),
    );
    if (file == null) return;
    setState(() {
      _loading = true;
      _loadingHint = '正在上传并逐帧分析手语轨迹，约需 4~8 秒...';
      _uploadError = null;
    });
    try {
      final bytes = await file.readAsBytes();
      final res = await _api.uploadMultipartFile(
        path: '/api/learn/upload-video-analyze',
        fieldName: 'video',
        fileBytes: bytes,
        fileName: file.name.isEmpty ? 'sign_video.mp4' : file.name,
        timeout: const Duration(seconds: 50),
      );
      final segs = (res['segments'] as List? ?? const [])
          .whereType<Map>()
          .map((e) => Map<String, dynamic>.from(e))
          .toList();
      if (!mounted) return;
      setState(() {
        _videoAnalysis = res;
        _videoSegments = segs;
        _selectedVideoSeg = 0;
        _videoRefQueue = const [];
      });
      if (segs.isNotEmpty) {
        final firstGloss = segs.first['gloss']?.toString() ?? '';
        await _loadVideoRefDemo(firstGloss);
      }
    } on ApiException catch (e) {
      if (mounted) setState(() => _uploadError = e.message);
    } catch (_) {
      if (mounted) {
        setState(() => _uploadError = '视频分析耗时较长或格式受限，请上传 15 秒内清晰的 MP4/MOV 手语短视频重试。');
      }
    } finally {
      if (mounted) {
        setState(() {
          _loading = false;
          _loadingHint = '';
        });
      }
    }
  }

  Future<void> _speakVideoSentence() async {
    final sentence = _videoAnalysis?['recognized_sentence']?.toString().trim() ?? '';
    if (sentence.isEmpty || _speakingVideoResult) return;
    setState(() => _speakingVideoResult = true);
    HapticsService.confirmSpeak();
    try {
      await _audio.speakWithEchoShield(
        text: sentence,
        apiBaseUrl: ApiWsClient.baseUrl,
      );
    } finally {
      if (mounted) setState(() => _speakingVideoResult = false);
    }
  }

  Future<void> _pickAndDiagnoseImage(ImageSource source) async {
    final file = await _picker.pickImage(
      source: source,
      maxWidth: 1280,
      imageQuality: 88,
    );
    if (file == null) return;
    setState(() {
      _loading = true;
      _loadingHint = '正在提取手部骨骼并评估五指姿态...';
      _uploadError = null;
    });
    try {
      final bytes = await file.readAsBytes();
      final fields = _selectedImageTarget != '自动识别'
          ? {'target_gloss': _selectedImageTarget}
          : null;
      final res = await _api.uploadMultipartFile(
        path: '/api/learn/upload-image-diagnose',
        fieldName: 'image',
        fileBytes: bytes,
        fileName: file.name.isEmpty ? 'hand_pose.jpg' : file.name,
        fields: fields,
        timeout: const Duration(seconds: 28),
      );
      if (!mounted) return;
      final annotated = _decodeDataUriImage(res['annotated_image_b64']);
      final demoGloss = res['target_gloss']?.toString() ?? res['detected_gloss']?.toString() ?? '';
      setState(() {
        _imageDiagnosis = res;
        _imageAnnotatedBytes = annotated;
        _imageRefQueue = const [];
      });
      if (demoGloss.isNotEmpty) {
        await _loadImageRefDemo(demoGloss);
      }
    } on ApiException catch (e) {
      if (mounted) setState(() => _uploadError = e.message);
    } catch (_) {
      if (mounted) {
        setState(() => _uploadError = '手势照片诊断失败，请上传光线明亮且包含完整五指的 JPG/PNG 照片。');
      }
    } finally {
      if (mounted) {
        setState(() {
          _loading = false;
          _loadingHint = '';
        });
      }
    }
  }

  @override
  void dispose() {
    _camSub?.cancel();
    _textCtrl.dispose();
    super.dispose();
  }

  String get _idleVideoUrl => ApiWsClient.isStandaloneCloud
      ? 'dh_static/idle.mp4'
      : '${ApiWsClient.baseUrl}/api/digital-human/idle.mp4';

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('学习')),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(AppSpacing.lg, AppSpacing.xs, AppSpacing.lg, AppSpacing.sm),
            child: Container(
              padding: const EdgeInsets.all(4),
              decoration: BoxDecoration(
                color: AppColors.surfaceSubtle,
                borderRadius: BorderRadius.circular(AppRadius.control),
              ),
              child: Row(
                children: ['文字转手势', '视频逐势', '图片诊断'].asMap().entries.map((e) {
                  final active = e.key == _modeIndex;
                  return Expanded(
                    child: InkWell(
                      onTap: () => setState(() {
                        _modeIndex = e.key;
                        _uploadError = null;
                      }),
                      borderRadius: BorderRadius.circular(8),
                      child: Container(
                        padding: const EdgeInsets.symmetric(vertical: 9),
                        decoration: BoxDecoration(
                          color: active ? AppColors.surface : Colors.transparent,
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: Text(
                          e.value,
                          maxLines: 1,
                          textAlign: TextAlign.center,
                          style: TextStyle(
                            fontSize: 13,
                            fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                            color: active ? AppColors.inkPrimary : AppColors.inkSecondary,
                          ),
                        ),
                      ),
                    ),
                  );
                }).toList(),
              ),
            ),
          ),
          Expanded(
            child: ListView(
              padding: const EdgeInsets.fromLTRB(AppSpacing.lg, AppSpacing.xs, AppSpacing.lg, AppSpacing.lg),
              children: [
                if (_modeIndex == 0) _buildTextBreakdownView(),
                if (_modeIndex == 1) _buildVideoAnalyzeView(),
                if (_modeIndex == 2) _buildImageDiagnoseView(),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTextBreakdownView() {
    final cur = _steps.isNotEmpty ? _steps[_selectedStep] : null;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Expanded(
              child: TextField(
                controller: _textCtrl,
                decoration: const InputDecoration(hintText: '输入任意中文普通话句子拆解标准手势'),
                onSubmitted: (_) => _breakdownText(),
              ),
            ),
            const SizedBox(width: AppSpacing.sm),
            SizedBox(
              width: 82,
              child: FilledButton(
                style: FilledButton.styleFrom(padding: const EdgeInsets.symmetric(horizontal: 10)),
                onPressed: _loading ? null : _breakdownText,
                child: const Text('拆解', maxLines: 1),
              ),
            ),
          ],
        ),
        const SizedBox(height: AppSpacing.sm),
        Row(
          children: [
            Expanded(
              child: OutlinedButton(
                onPressed: () => _setPlaybackMode(false),
                style: OutlinedButton.styleFrom(
                  backgroundColor: !_fullSentenceMode ? AppColors.accentSoft : AppColors.surface,
                  side: BorderSide(color: !_fullSentenceMode ? AppColors.accent : AppColors.borderStrong),
                  foregroundColor: !_fullSentenceMode ? AppColors.accentInk : AppColors.inkPrimary,
                  minimumSize: const Size.fromHeight(38),
                ),
                child: const Text('逐字单步演示', maxLines: 1, style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: OutlinedButton(
                onPressed: () => _setPlaybackMode(true),
                style: OutlinedButton.styleFrom(
                  backgroundColor: _fullSentenceMode ? AppColors.accent : AppColors.surface,
                  side: BorderSide(color: _fullSentenceMode ? AppColors.accent : AppColors.borderStrong),
                  foregroundColor: _fullSentenceMode ? Colors.white : AppColors.inkPrimary,
                  minimumSize: const Size.fromHeight(38),
                ),
                child: const Text('全句连贯演示', maxLines: 1, style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
              ),
            ),
          ],
        ),
        const SizedBox(height: AppSpacing.sm),
        if (_steps.isNotEmpty)
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: List.generate(_steps.length, (i) {
                final active = i == _selectedStep;
                final gloss = _steps[i]['gloss'].toString();
                return Padding(
                  padding: const EdgeInsets.only(right: 8),
                  child: ChoiceChip(
                    label: Text('${i + 1}. $gloss'),
                    selected: active,
                    showCheckmark: false,
                    selectedColor: AppColors.accent,
                    labelStyle: TextStyle(
                      color: active ? Colors.white : AppColors.inkPrimary,
                      fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                    ),
                    onSelected: (_) => _selectStep(i),
                  ),
                );
              }),
            ),
          ),
        const SizedBox(height: AppSpacing.sm),
        SizedBox(
          height: 290,
          child: Container(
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
                  idleUrl: _idleVideoUrl,
                  activeVideoUrl: _activeDhVideoUrl,
                  clipQueue: _activeClipQueue.isNotEmpty ? _activeClipQueue : null,
                  playbackRate: _speed,
                  loop: true,
                  replayToken: _replayToken,
                  onTimeUpdate: _onDhTimeUpdate,
                  onClipIndexChanged: (idx) {
                    if (mounted && _fullSentenceMode && idx >= 0 && idx < _steps.length && idx != _selectedStep) {
                      setState(() => _selectedStep = idx);
                    }
                  },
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
                    child: const Text(
                      'AI 手语主播 · 林清',
                      maxLines: 1,
                      style: TextStyle(fontSize: 11, fontWeight: FontWeight.w500, color: AppColors.inkSecondary),
                    ),
                  ),
                ),
                Positioned(
                  top: 10,
                  right: 10,
                  child: OutlinedButton(
                    onPressed: () {
                      setState(() => _speed = _speed == 1.0 ? 0.75 : (_speed == 0.75 ? 0.5 : 1.0));
                    },
                    style: OutlinedButton.styleFrom(
                      backgroundColor: AppColors.surface,
                      minimumSize: const Size(74, 32),
                      padding: const EdgeInsets.symmetric(horizontal: 10),
                    ),
                    child: Text(_speed == 1.0 ? '原速' : '${_speed}x 慢放', maxLines: 1, style: const TextStyle(fontSize: 12)),
                  ),
                ),
                if (cur != null)
                  Positioned(
                    bottom: 10,
                    left: 10,
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                      decoration: BoxDecoration(
                        color: AppColors.surface.withValues(alpha: 0.94),
                        borderRadius: BorderRadius.circular(AppRadius.pill),
                        border: Border.all(color: AppColors.border),
                      ),
                      child: Text(
                        _fullSentenceMode ? '全句连贯：${cur['gloss']}' : '正在演示：${cur['gloss']}',
                        style: const TextStyle(
                          fontSize: 12,
                          fontWeight: FontWeight.w600,
                          color: AppColors.accentInk,
                        ),
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
        if (cur != null) ...[
          const SizedBox(height: AppSpacing.md),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.md),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Text(
                        '第 ${_selectedStep + 1}/${_steps.length} 势 · 「${cur['gloss']}」',
                        style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
                      ),
                      Row(
                        children: [
                          TextButton(
                            onPressed: _selectedStep > 0 ? () => _selectStep(_selectedStep - 1) : null,
                            child: const Text('上一个', style: TextStyle(fontSize: 12)),
                          ),
                          TextButton(
                            onPressed: _selectedStep + 1 < _steps.length ? () => _selectStep(_selectedStep + 1) : null,
                            child: const Text('下一个', style: TextStyle(fontSize: 12)),
                          ),
                        ],
                      ),
                    ],
                  ),
                  const SizedBox(height: 4),
                  Text('手形：${cur['handshape']}', style: const TextStyle(fontSize: 13, height: 1.5)),
                  Text('位置：${cur['location']}', style: const TextStyle(fontSize: 13, height: 1.5)),
                  Text('轨迹：${cur['motion']}', style: const TextStyle(fontSize: 13, height: 1.5)),
                  const SizedBox(height: AppSpacing.sm),
                  OutlinedButton(
                    onPressed: () => setState(() => _cameraPracticeOpen = !_cameraPracticeOpen),
                    child: Text(_cameraPracticeOpen ? '收起摄像头实时跟练' : '开启摄像头实时跟练', maxLines: 1),
                  ),
                ],
              ),
            ),
          ),
          if (_cameraPracticeOpen) ...[
            const SizedBox(height: AppSpacing.sm),
            Container(
              padding: const EdgeInsets.all(AppSpacing.md),
              decoration: BoxDecoration(
                color: _practiceMatched ? AppColors.accentSoft : AppColors.surface,
                borderRadius: BorderRadius.circular(AppRadius.card),
                border: Border.all(color: _practiceMatched ? AppColors.accent : AppColors.border),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    _practiceFeedback,
                    style: TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w500,
                      color: _practiceMatched ? AppColors.accentInk : AppColors.inkPrimary,
                    ),
                  ),
                  const SizedBox(height: AppSpacing.sm),
                  SizedBox(
                    height: 210,
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(AppRadius.control),
                      child: kIsWeb
                          ? buildWebEmbedFrame(
                              url: 'mediapipe/camera_hand_tracker.html?mode=learn',
                              allowCamera: true,
                            )
                          : Container(
                              color: AppColors.surfaceSubtle,
                              alignment: Alignment.center,
                              child: const Text('请在支持摄像头的浏览器中开启实时跟练'),
                            ),
                    ),
                  ),
                ],
              ),
            ),
          ],
        ],
      ],
    );
  }

  Widget _buildLoadingCard() {
    return Container(
      margin: const EdgeInsets.only(top: AppSpacing.sm),
      padding: const EdgeInsets.symmetric(horizontal: AppSpacing.md, vertical: 14),
      decoration: BoxDecoration(
        color: AppColors.accentSoft,
        borderRadius: BorderRadius.circular(AppRadius.control),
        border: Border.all(color: AppColors.accent.withValues(alpha: 0.35)),
      ),
      child: Row(
        children: [
          const SizedBox(
            width: 18,
            height: 18,
            child: CircularProgressIndicator(strokeWidth: 2.2, color: AppColors.accent),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              _loadingHint.isEmpty ? '正在分析中...' : _loadingHint,
              style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w500, color: AppColors.accentInk),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildErrorBanner() {
    if (_uploadError == null) return const SizedBox.shrink();
    return Container(
      margin: const EdgeInsets.only(top: AppSpacing.sm),
      padding: const EdgeInsets.all(AppSpacing.md),
      decoration: BoxDecoration(
        color: AppColors.dangerSoft,
        borderRadius: BorderRadius.circular(AppRadius.control),
      ),
      child: Text(_uploadError!, style: const TextStyle(fontSize: 13, color: AppColors.danger, height: 1.45)),
    );
  }

  Widget _buildLinQingMiniCompare({
    required String gloss,
    required List<Map<String, dynamic>> queue,
    required int replayToken,
    required double speed,
    required VoidCallback onCycleSpeed,
  }) {
    return Container(
      height: 220,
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
            idleUrl: _idleVideoUrl,
            clipQueue: queue.isNotEmpty ? queue : null,
            playbackRate: speed,
            loop: true,
            replayToken: replayToken,
          ),
          Positioned(
            top: 8,
            left: 8,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
              decoration: BoxDecoration(
                color: AppColors.surface.withValues(alpha: 0.94),
                borderRadius: BorderRadius.circular(AppRadius.pill),
                border: Border.all(color: AppColors.border),
              ),
              child: Text(
                '林清标准对照 · 「$gloss」',
                style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600, color: AppColors.accentInk),
              ),
            ),
          ),
          Positioned(
            top: 8,
            right: 8,
            child: OutlinedButton(
              onPressed: onCycleSpeed,
              style: OutlinedButton.styleFrom(
                backgroundColor: AppColors.surface,
                minimumSize: const Size(68, 30),
                padding: const EdgeInsets.symmetric(horizontal: 9),
              ),
              child: Text(speed == 1.0 ? '原速' : '${speed}x 慢放', style: const TextStyle(fontSize: 11)),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildVideoAnalyzeView() {
    final cur = _videoSegments.isNotEmpty && _selectedVideoSeg < _videoSegments.length
        ? _videoSegments[_selectedVideoSeg]
        : null;
    final sentence = _videoAnalysis?['recognized_sentence']?.toString() ?? '';
    final coverage = (_videoAnalysis?['hand_coverage_pct'] as num?)?.toInt() ?? 0;
    final smoothness = (_videoAnalysis?['smoothness_score'] as num?)?.toInt() ?? 0;
    final overallTip = _videoAnalysis?['overall_feedback']?.toString() ?? '';
    final curKeyframe = cur != null ? _decodeDataUriImage(cur['keyframe_b64']) : null;
    final curTop3 = (cur?['top_predictions'] as List? ?? const [])
        .whereType<Map>()
        .map((e) => Map<String, dynamic>.from(e))
        .toList();

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: _loading ? null : () => _pickAndAnalyzeVideo(ImageSource.camera),
                icon: const Icon(Icons.videocam_outlined, size: 18),
                label: const Text('拍摄手语视频', maxLines: 1),
              ),
            ),
            const SizedBox(width: AppSpacing.sm),
            Expanded(
              child: OutlinedButton.icon(
                onPressed: _loading ? null : () => _pickAndAnalyzeVideo(ImageSource.gallery),
                icon: const Icon(Icons.video_library_outlined, size: 18),
                label: const Text('相册上传视频', maxLines: 1),
              ),
            ),
          ],
        ),
        if (_loading) _buildLoadingCard(),
        _buildErrorBanner(),
        const SizedBox(height: AppSpacing.md),
        if (_videoSegments.isEmpty)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(22),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: const [
                  Text('视频逐势智能拆解与对照', style: TextStyle(fontSize: 15, fontWeight: FontWeight.w600)),
                  SizedBox(height: 8),
                  Text(
                    '拍摄或上传一段 15 秒内的手语短视频，系统会自动切分每个手势动作、标注手部骨骼关键帧，并联动林清慢放示范帮你逐势纠偏。',
                    style: TextStyle(color: AppColors.inkSecondary, height: 1.55, fontSize: 13),
                  ),
                ],
              ),
            ),
          )
        else ...[
          // 1. 整句识别总览卡片 + 一键 AI 语音朗读
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.md),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      const Text(
                        '识别整句',
                        style: TextStyle(fontSize: 12, fontWeight: FontWeight.w500, color: AppColors.inkSecondary),
                      ),
                      const Spacer(),
                      if (sentence.isNotEmpty)
                        OutlinedButton.icon(
                          onPressed: _speakingVideoResult ? null : _speakVideoSentence,
                          style: OutlinedButton.styleFrom(
                            minimumSize: const Size(0, 32),
                            padding: const EdgeInsets.symmetric(horizontal: 10),
                          ),
                          icon: Icon(
                            _speakingVideoResult ? Icons.volume_up : Icons.volume_up_outlined,
                            size: 16,
                          ),
                          label: Text(_speakingVideoResult ? '朗读中...' : 'AI 语音朗读', style: const TextStyle(fontSize: 12)),
                        ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    sentence.isNotEmpty ? sentence : '手形停留较短，请查看下方逐势详情',
                    style: const TextStyle(fontSize: 20, fontWeight: FontWeight.w700, color: AppColors.inkPrimary),
                  ),
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    children: [
                      _buildMetricPill('共 ${_videoSegments.length} 势'),
                      _buildMetricPill('手部清晰入镜 $coverage%'),
                      _buildMetricPill('连贯度 $smoothness 分'),
                    ],
                  ),
                  if (overallTip.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    Text(overallTip, style: const TextStyle(fontSize: 12.5, color: AppColors.inkSecondary, height: 1.45)),
                  ],
                ],
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.sm),
          // 2. 时间轴逐势切换胶囊
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: List.generate(_videoSegments.length, (i) {
                final seg = _videoSegments[i];
                final active = i == _selectedVideoSeg;
                return Padding(
                  padding: const EdgeInsets.only(right: 8),
                  child: ChoiceChip(
                    label: Text('${seg['start_sec']}s · ${seg['gloss']}'),
                    selected: active,
                    showCheckmark: false,
                    selectedColor: AppColors.accent,
                    labelStyle: TextStyle(
                      color: active ? Colors.white : AppColors.inkPrimary,
                      fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                    ),
                    onSelected: (_) {
                      setState(() => _selectedVideoSeg = i);
                      _loadVideoRefDemo(seg['gloss']?.toString() ?? '');
                    },
                  ),
                );
              }),
            ),
          ),
          if (cur != null) ...[
            const SizedBox(height: AppSpacing.sm),
            // 3. 当前势段关键帧骨骼图 + 候选词纠偏 + 评价
            Card(
              child: Padding(
                padding: const EdgeInsets.all(AppSpacing.md),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        if (curKeyframe != null) ...[
                          ClipRRect(
                            borderRadius: BorderRadius.circular(AppRadius.control),
                            child: Image.memory(
                              curKeyframe,
                              width: 112,
                              height: 112,
                              fit: BoxFit.cover,
                            ),
                          ),
                          const SizedBox(width: 12),
                        ],
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                '第 ${cur['segment_index']} 势 · 「${cur['gloss']}」',
                                style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                              ),
                              const SizedBox(height: 4),
                              Text(
                                '时段 ${cur['start_sec']}s - ${cur['end_sec']}s · 匹配度 ${(((cur['confidence'] as num?)?.toDouble() ?? 0.0) * 100).round()}%',
                                style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary),
                              ),
                              const SizedBox(height: 8),
                              Text(
                                cur['feedback']?.toString() ?? '',
                                style: const TextStyle(fontSize: 13, height: 1.5),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                    if (curTop3.length > 1) ...[
                      const SizedBox(height: 10),
                      const Text(
                        '相近手语候选（点击可看林清对照）：',
                        style: TextStyle(fontSize: 12, color: AppColors.inkSecondary),
                      ),
                      const SizedBox(height: 6),
                      Wrap(
                        spacing: 8,
                        runSpacing: 6,
                        children: curTop3.map((cand) {
                          final w = cand['word']?.toString() ?? '';
                          final pct = (((cand['confidence'] as num?)?.toDouble() ?? 0.0) * 100).round();
                          final selectedRef = w == _videoRefGloss;
                          return ActionChip(
                            label: Text('$w $pct%'),
                            backgroundColor: selectedRef ? AppColors.accentSoft : AppColors.surfaceSubtle,
                            side: BorderSide(color: selectedRef ? AppColors.accent : AppColors.border),
                            labelStyle: TextStyle(
                              fontSize: 12,
                              color: selectedRef ? AppColors.accentInk : AppColors.inkPrimary,
                              fontWeight: selectedRef ? FontWeight.w600 : FontWeight.w400,
                            ),
                            onPressed: () => _loadVideoRefDemo(w),
                          );
                        }).toList(),
                      ),
                    ],
                  ],
                ),
              ),
            ),
            if (_videoRefGloss.isNotEmpty && _videoRefGloss != '未定型') ...[
              const SizedBox(height: AppSpacing.sm),
              _buildLinQingMiniCompare(
                gloss: _videoRefGloss,
                queue: _videoRefQueue,
                replayToken: _videoRefToken,
                speed: _videoRefSpeed,
                onCycleSpeed: () {
                  setState(() {
                    _videoRefSpeed = _videoRefSpeed == 0.75 ? 0.5 : (_videoRefSpeed == 0.5 ? 1.0 : 0.75);
                  });
                },
              ),
            ],
          ],
        ],
      ],
    );
  }

  Widget _buildMetricPill(String text) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: AppColors.surfaceSubtle,
        borderRadius: BorderRadius.circular(AppRadius.pill),
        border: Border.all(color: AppColors.border),
      ),
      child: Text(text, style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary, fontWeight: FontWeight.w500)),
    );
  }

  Widget _buildImageDiagnoseView() {
    final diag = _imageDiagnosis;
    final score = (diag?['score'] as num?)?.toInt() ?? 0;
    final grade = diag?['grade']?.toString() ?? '';
    final fingers = (diag?['finger_details'] as List? ?? const [])
        .whereType<Map>()
        .map((e) => Map<String, dynamic>.from(e))
        .toList();
    final targetGloss = diag?['target_gloss']?.toString() ?? '';
    final detectedGloss = diag?['detected_gloss']?.toString() ?? '';
    final devFinger = diag?['deviation_finger']?.toString() ?? '无明显偏差';
    final devDeg = (diag?['deviation_degrees'] as num?)?.toInt() ?? 0;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // 1. 目标词条快捷选择器
        const Text(
          '选择要核验的目标手势（或保持自动识别）',
          style: TextStyle(fontSize: 12.5, color: AppColors.inkSecondary, fontWeight: FontWeight.w500),
        ),
        const SizedBox(height: 6),
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Row(
            children: _quickImageTargets.map((w) {
              final active = w == _selectedImageTarget;
              return Padding(
                padding: const EdgeInsets.only(right: 8),
                child: ChoiceChip(
                  label: Text(w),
                  selected: active,
                  showCheckmark: false,
                  selectedColor: AppColors.accent,
                  labelStyle: TextStyle(
                    fontSize: 12.5,
                    color: active ? Colors.white : AppColors.inkPrimary,
                    fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                  ),
                  onSelected: (_) => setState(() => _selectedImageTarget = w),
                ),
              );
            }).toList(),
          ),
        ),
        const SizedBox(height: AppSpacing.sm),
        // 2. 拍照 + 相册双入口
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: _loading ? null : () => _pickAndDiagnoseImage(ImageSource.camera),
                icon: const Icon(Icons.photo_camera_outlined, size: 18),
                label: const Text('拍照诊断', maxLines: 1),
              ),
            ),
            const SizedBox(width: AppSpacing.sm),
            Expanded(
              child: OutlinedButton.icon(
                onPressed: _loading ? null : () => _pickAndDiagnoseImage(ImageSource.gallery),
                icon: const Icon(Icons.photo_library_outlined, size: 18),
                label: const Text('相册选图', maxLines: 1),
              ),
            ),
          ],
        ),
        if (_loading) _buildLoadingCard(),
        _buildErrorBanner(),
        const SizedBox(height: AppSpacing.md),
        if (diag == null)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(22),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: const [
                  Text('单图手势骨骼逐指诊断', style: TextStyle(fontSize: 15, fontWeight: FontWeight.w600)),
                  SizedBox(height: 8),
                  Text(
                    '拍摄或上传单张手势照片，系统会在照片上标注完整手部骨骼与偏差警示环，逐一评估五根手指的伸展/收拢是否到位，并联动林清慢放对照纠正。',
                    style: TextStyle(color: AppColors.inkSecondary, height: 1.55, fontSize: 13),
                  ),
                ],
              ),
            ),
          )
        else ...[
          // 3. 骨骼标注可视化大图 + 综合得分角标
          if (_imageAnnotatedBytes != null) ...[
            Container(
              height: 260,
              decoration: BoxDecoration(
                color: const Color(0xFFF5F5F0),
                borderRadius: BorderRadius.circular(AppRadius.card),
                border: Border.all(color: AppColors.border),
              ),
              clipBehavior: Clip.antiAlias,
              child: Stack(
                fit: StackFit.expand,
                children: [
                  Image.memory(_imageAnnotatedBytes!, fit: BoxFit.contain),
                  Positioned(
                    top: 10,
                    left: 10,
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 5),
                      decoration: BoxDecoration(
                        color: (score >= 80 ? AppColors.accent : const Color(0xFFB45309)).withValues(alpha: 0.94),
                        borderRadius: BorderRadius.circular(AppRadius.pill),
                      ),
                      child: Text(
                        '$score 分 · $grade',
                        style: const TextStyle(fontSize: 12.5, fontWeight: FontWeight.w700, color: Colors.white),
                      ),
                    ),
                  ),
                  Positioned(
                    top: 10,
                    right: 10,
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                      decoration: BoxDecoration(
                        color: AppColors.surface.withValues(alpha: 0.94),
                        borderRadius: BorderRadius.circular(AppRadius.pill),
                        border: Border.all(color: AppColors.border),
                      ),
                      child: Text(
                        '识别：「$detectedGloss」',
                        style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: AppColors.inkPrimary),
                      ),
                    ),
                  ),
                  Positioned(
                    bottom: 8,
                    left: 10,
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 3),
                      decoration: BoxDecoration(
                        color: AppColors.surface.withValues(alpha: 0.90),
                        borderRadius: BorderRadius.circular(AppRadius.pill),
                      ),
                      child: const Text(
                        '松绿=达标骨骼 · 琥珀圈=需调手指',
                        style: TextStyle(fontSize: 11, color: AppColors.inkSecondary),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: AppSpacing.sm),
          ],
          // 4. 五指全中文评估 + 纠偏要领卡片
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.md),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          '目标手势：「$targetGloss」',
                          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                        ),
                      ),
                      Text(
                        devDeg > 0 ? '重点调整：$devFinger（约 $devDeg°）' : '姿态标准 · 无明显偏差',
                        style: TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w600,
                          color: devDeg > 0 ? const Color(0xFFB45309) : AppColors.accentInk,
                        ),
                      ),
                    ],
                  ),
                  if (fingers.isNotEmpty) ...[
                    const SizedBox(height: 10),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: fingers.map((f) {
                        final ok = f['status']?.toString() == 'pass';
                        return Container(
                          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                          decoration: BoxDecoration(
                            color: ok ? AppColors.accentSoft : const Color(0xFFFEF3C7),
                            borderRadius: BorderRadius.circular(AppRadius.control),
                            border: Border.all(
                              color: ok ? AppColors.accent.withValues(alpha: 0.4) : const Color(0xFFD97706),
                            ),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(
                                ok ? Icons.check_circle_outline : Icons.tune,
                                size: 15,
                                color: ok ? AppColors.accentInk : const Color(0xFFB45309),
                              ),
                              const SizedBox(width: 5),
                              Text(
                                '${f['name']} · ${f['note']}',
                                style: TextStyle(
                                  fontSize: 12,
                                  fontWeight: FontWeight.w500,
                                  color: ok ? AppColors.accentInk : const Color(0xFF92400E),
                                ),
                              ),
                            ],
                          ),
                        );
                      }).toList(),
                    ),
                  ],
                  const SizedBox(height: 12),
                  Text(
                    '标准手形：${diag['standard_handshape']}',
                    style: const TextStyle(fontSize: 13, color: AppColors.inkSecondary, height: 1.5),
                  ),
                  const SizedBox(height: 6),
                  Text(
                    '纠正建议：${diag['correction_tip']}',
                    style: const TextStyle(fontSize: 13.5, color: AppColors.accentInk, fontWeight: FontWeight.w600, height: 1.5),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton.icon(
                    onPressed: _loading ? null : () => _pickAndDiagnoseImage(ImageSource.camera),
                    icon: const Icon(Icons.refresh, size: 16),
                    label: const Text('对照调整后，再拍一次复测', maxLines: 1),
                  ),
                ],
              ),
            ),
          ),
          // 5. 同屏内嵌林清标准手势对照（走 RAM Blob 秒播，兼容安卓夸克自签 HTTPS）
          if (targetGloss.isNotEmpty) ...[
            const SizedBox(height: AppSpacing.sm),
            _buildLinQingMiniCompare(
              gloss: targetGloss,
              queue: _imageRefQueue,
              replayToken: _imageRefToken,
              speed: _imageRefSpeed,
              onCycleSpeed: () {
                setState(() {
                  _imageRefSpeed = _imageRefSpeed == 0.75 ? 0.5 : (_imageRefSpeed == 0.5 ? 1.0 : 0.75);
                });
              },
            ),
          ],
        ],
      ],
    );
  }
}
