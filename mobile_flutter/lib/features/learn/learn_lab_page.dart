import 'dart:async';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../../bridge/digital_human_view_stub.dart'
    if (dart.library.js_interop) '../../bridge/digital_human_view_web.dart';
import '../../bridge/unity_bridge_service.dart';
import '../../bridge/web_embed_frame_stub.dart'
    if (dart.library.js_interop) '../../bridge/web_embed_frame_web.dart';
import '../../services/api_ws_client.dart';
import '../../services/haptics_service.dart';
import '../../theme/app_theme.dart';

/// 学习实验室（深藏青 AI 主播林清 + 真实摄像头 328 词双手跟练 + 真实视频/图片骨骼提取诊断）：
/// 1) 文字转手势：逐字单步 / 全句连贯慢放示范 + 可展开前置摄像头实时跟练比对；
/// 2) 上传手势视频：真实上传至后端 RTMPose + 328 词双手 Conformer 逐势切分识别；
/// 3) 上传单张手势照片：真实提取 21 点指关节角度偏差并输出纠错建议。
class LearnLabPage extends StatefulWidget {
  const LearnLabPage({super.key});

  @override
  State<LearnLabPage> createState() => _LearnLabPageState();
}

class _LearnLabPageState extends State<LearnLabPage> {
  final ApiWsClient _api = ApiWsClient();
  final TextEditingController _textCtrl = TextEditingController(text: '你好，请问商店在哪里？');
  final ImagePicker _picker = ImagePicker();
  StreamSubscription? _camSub;

  int _modeIndex = 0; // 0: 文字转手势 | 1: 视频逐势 | 2: 图片诊断
  bool _loading = false;
  double _speed = 0.75;
  bool _fullSentenceMode = false;
  bool _cameraPracticeOpen = false;
  String _practiceFeedback = '开启摄像头后对着镜头模仿当前手语动作，系统实时核验是否标准';
  bool _practiceMatched = false;

  List<Map<String, dynamic>> _steps = [];
  List<Map<String, dynamic>> _dhSegments = [];
  List<Map<String, dynamic>> _activeClipQueue = [];
  String? _activeDhVideoUrl;
  int _replayToken = 0;
  int _selectedStep = 0;

  List<Map<String, dynamic>> _videoSegments = [];
  int _selectedVideoSeg = 0;
  Map<String, dynamic>? _imageDiagnosis;
  String? _uploadError;

  @override
  void initState() {
    super.initState();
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
    setState(() => _loading = true);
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
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _dispatchPlayback() async {
    if (_steps.isEmpty) return;
    final targetSeq = _fullSentenceMode ? _steps : [_steps[_selectedStep]];
    try {
      // 全句连贯演示使用 fluent=true（切除词间垂腰停顿、26fps 一镜到底）；逐字单步演示使用 fluent=false（完整起收手 16fps 慢看）
      final res = await _api.postJson('/api/digital-human/synthesize', {
        'gloss_sequence': targetSeq,
        'fluent': _fullSentenceMode,
      });
      final rawQueue = (res['queue'] as List?)
              ?.whereType<Map>()
              .map((e) => Map<String, dynamic>.from(e))
              .toList() ??
          const <Map<String, dynamic>>[];
      if (ApiWsClient.isStandaloneCloud && rawQueue.isNotEmpty) {
        if (mounted) {
          setState(() {
            _activeClipQueue = rawQueue;
            _activeDhVideoUrl = null;
            _replayToken += 1;
          });
        }
        return;
      }
      final vUrl = res['video_url']?.toString() ?? '';
      final segs = (res['segments'] as List?)?.cast<Map<String, dynamic>>() ?? [];
      if (mounted && vUrl.isNotEmpty) {
        setState(() {
          _dhSegments = segs;
          _activeClipQueue = const [];
          _activeDhVideoUrl = vUrl.startsWith('dh_static/') ? vUrl : '${ApiWsClient.baseUrl}$vUrl';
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

  Future<void> _pickAndAnalyzeVideo() async {
    final file = await _picker.pickVideo(source: ImageSource.gallery);
    if (file == null) return;
    setState(() {
      _loading = true;
      _uploadError = null;
    });
    try {
      final bytes = await file.readAsBytes();
      final res = await _api.uploadMultipartFile(
        path: '/api/learn/upload-video-analyze',
        fieldName: 'video',
        fileBytes: bytes,
        fileName: file.name.isEmpty ? 'sign_video.mp4' : file.name,
      );
      setState(() {
        _videoSegments = (res['segments'] as List).cast<Map<String, dynamic>>();
        _selectedVideoSeg = 0;
      });
    } on ApiException catch (e) {
      setState(() => _uploadError = e.message);
    } catch (_) {
      setState(() => _uploadError = '视频分析服务暂时不可用，请确认后端已启动并上传清晰的 MP4 手语短视频。');
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _pickAndDiagnoseImage() async {
    final file = await _picker.pickImage(source: ImageSource.gallery);
    if (file == null) return;
    setState(() {
      _loading = true;
      _uploadError = null;
    });
    try {
      final bytes = await file.readAsBytes();
      final target = _steps.isNotEmpty ? _steps[_selectedStep]['gloss'].toString() : '';
      final res = await _api.uploadMultipartFile(
        path: '/api/learn/upload-image-diagnose',
        fieldName: 'image',
        fileBytes: bytes,
        fileName: file.name.isEmpty ? 'hand_pose.jpg' : file.name,
        fields: target.isNotEmpty ? {'target_gloss': target} : null,
      );
      setState(() => _imageDiagnosis = res);
    } on ApiException catch (e) {
      setState(() => _uploadError = e.message);
    } catch (_) {
      setState(() => _uploadError = '手势照片诊断失败，请上传清晰且包含完整五指的 JPG/PNG 照片。');
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  void dispose() {
    _camSub?.cancel();
    _textCtrl.dispose();
    super.dispose();
  }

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
                  idleUrl: ApiWsClient.isStandaloneCloud
                      ? 'dh_static/idle.mp4'
                      : '${ApiWsClient.baseUrl}/api/digital-human/idle.mp4',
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

  Widget _buildVideoAnalyzeView() {
    final cur = _videoSegments.isNotEmpty ? _videoSegments[_selectedVideoSeg] : null;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        FilledButton(
          onPressed: _loading ? null : _pickAndAnalyzeVideo,
          child: Text(_loading ? '328 词双手骨骼提取与切分中...' : '上传手势视频并逐势分析', maxLines: 1),
        ),
        if (_uploadError != null) ...[
          const SizedBox(height: AppSpacing.sm),
          Container(
            padding: const EdgeInsets.all(AppSpacing.md),
            decoration: BoxDecoration(
              color: AppColors.dangerSoft,
              borderRadius: BorderRadius.circular(AppRadius.control),
            ),
            child: Text(_uploadError!, style: const TextStyle(fontSize: 13, color: AppColors.danger)),
          ),
        ],
        const SizedBox(height: AppSpacing.md),
        if (_videoSegments.isEmpty)
          const Card(
            child: Padding(
              padding: EdgeInsets.all(24),
              child: Text(
                '上传一段真实手语短视频，后端将用 RTMPose 提取双手 42 关节点并由 328 词 Conformer 模型切分识别，逐段输出置信度与改进建议。',
                style: TextStyle(color: AppColors.inkSecondary, height: 1.5),
              ),
            ),
          )
        else ...[
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: List.generate(_videoSegments.length, (i) {
              final seg = _videoSegments[i];
              final active = i == _selectedVideoSeg;
              return ChoiceChip(
                label: Text('${seg['start_sec']}s ${seg['gloss']}'),
                selected: active,
                onSelected: (_) => setState(() => _selectedVideoSeg = i),
              );
            }),
          ),
          if (cur != null) ...[
            const SizedBox(height: AppSpacing.md),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(AppSpacing.lg),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '${cur['gloss']}（${cur['start_sec']}s - ${cur['end_sec']}s）',
                      style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 6),
                    Text(cur['feedback'].toString(), style: const TextStyle(fontSize: 14, height: 1.5)),
                  ],
                ),
              ),
            ),
          ],
        ],
      ],
    );
  }

  Widget _buildImageDiagnoseView() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        FilledButton(
          onPressed: _loading ? null : _pickAndDiagnoseImage,
          child: Text(_loading ? 'RTMPose 21 点指关节分析中...' : '上传手势照片进行骨骼诊断', maxLines: 1),
        ),
        if (_uploadError != null) ...[
          const SizedBox(height: AppSpacing.sm),
          Container(
            padding: const EdgeInsets.all(AppSpacing.md),
            decoration: BoxDecoration(
              color: AppColors.dangerSoft,
              borderRadius: BorderRadius.circular(AppRadius.control),
            ),
            child: Text(_uploadError!, style: const TextStyle(fontSize: 13, color: AppColors.danger)),
          ),
        ],
        const SizedBox(height: AppSpacing.md),
        if (_imageDiagnosis == null)
          const Card(
            child: Padding(
              padding: EdgeInsets.all(24),
              child: Text(
                '拍摄或上传单张手势照片，后端将真实提取 21 个手部关节点，定位偏差最明显的手指并给出一步纠正要领。',
                style: TextStyle(color: AppColors.inkSecondary, height: 1.5),
              ),
            ),
          )
        else
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.lg),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '识别结果：${_imageDiagnosis!['detected_gloss']}',
                    style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                  ),
                  const SizedBox(height: AppSpacing.sm),
                  Text('重点关注手指：${_imageDiagnosis!['deviation_finger']}（约 ${_imageDiagnosis!['deviation_degrees']}° 偏差）'),
                  const SizedBox(height: 4),
                  Text('标准手形：${_imageDiagnosis!['standard_handshape']}'),
                  const SizedBox(height: 4),
                  Text(
                    '纠正建议：${_imageDiagnosis!['correction_tip']}',
                    style: const TextStyle(color: AppColors.accentInk, fontWeight: FontWeight.w500),
                  ),
                ],
              ),
            ),
          ),
      ],
    );
  }
}
