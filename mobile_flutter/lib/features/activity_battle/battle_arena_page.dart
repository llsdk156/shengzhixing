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
import 'battle_result_page.dart';

/// 活动二实战页（V3 纯手势驱动 + 原创 AI 教练分步教学 + 实时程序化 3D 特效）：
/// - 100% 禁止文字输入与点击按钮直接放技能！全程必须通过前置摄像头真实比划手势触发 3D 战斗特效；
/// - 不会比划时，随时开启「AI 教练分步教学」：由原创 2D AI 手语女主播 0.6x 慢放逐招示范 + 实时 21 点五指逐指状态灯引导，姿势达标后自动施法；
/// - 中央舞台仅使用二次元动漫 VRM 角色（林清 vs 顾言）立于云镜暮金天台，特效根据识别到的手语语义实时程序化生成。
class BattleArenaPage extends StatefulWidget {
  final Map<String, dynamic> initialRoom;

  const BattleArenaPage({super.key, required this.initialRoom});

  @override
  State<BattleArenaPage> createState() => _BattleArenaPageState();
}

class _BattleArenaPageState extends State<BattleArenaPage> {
  final ApiWsClient _api = ApiWsClient();
  StreamSubscription? _gestureSub;
  Timer? _nudgeTimer;

  late Map<String, dynamic> _room;
  bool _casting = false;
  bool _showCoachNudge = false;
  String _lastSkillSummary = '请面向前置摄像头比出任意手势，保持 0.7 秒实时生成对应 3D 特效（不会比划可点下方手势让 AI 教练分步教）';
  final List<String> _battleLog = [];

  // 预设手语招式列表（后端 /api/activity/battle/preset-moves 动态同步，带本地兜底）
  List<Map<String, dynamic>> _moves = [
    {
      'id': 'fire',
      'sign_word': '火',
      'coach_gloss': '太阳',
      'pose_title': '五指张掌',
      'skill_name': '烈焰破防',
      'steps': [
        '第一步：将右手抬至胸前镜头中央，掌心朝向镜头',
        '第二步：将大拇指到小指五根手指全部舒展张开',
        '第三步：稳定保持 0.7 秒，自动释放炽焰火球！',
      ],
    },
    {
      'id': 'shield',
      'sign_word': '保护',
      'coach_gloss': '安全',
      'pose_title': '下压护掌',
      'skill_name': '玄玉守护盾',
      'steps': [
        '第一步：举手至胸前，让五指舒展并拢',
        '第二步：手腕微倾，指尖朝下摆出护盾下压姿势',
        '第三步：保持 0.7 秒展开玄玉天罡穹顶护盾！',
      ],
    },
    {
      'id': 'lightning',
      'sign_word': '雷',
      'coach_gloss': '星星',
      'pose_title': '单指剑指',
      'skill_name': '紫霄神雷',
      'steps': [
        '第一步：右手举至镜头视野内',
        '第二步：仅竖直伸出「食指」，其余四指握拢',
        '第三步：稳定保持 0.7 秒，召下紫霄神雷！',
      ],
    },
    {
      'id': 'heal',
      'sign_word': '水',
      'coach_gloss': '下雨',
      'pose_title': '三指甘露',
      'skill_name': '碧波甘露',
      'steps': [
        '第一步：右手掌心朝前举至镜头中央',
        '第二步：伸直「食指、中指、无名指」，收拢大拇指与小指',
        '第三步：保持 0.7 秒召唤碧波清泉回复生命！',
      ],
    },
    {
      'id': 'ice',
      'sign_word': '冰',
      'coach_gloss': '雪',
      'pose_title': '双指凝霜',
      'skill_name': '寒霜冰封',
      'steps': [
        '第一步：右手举至胸前正对镜头',
        '第二步：仅伸直「食指」与「中指」（V 字手势），收紧其余三指',
        '第三步：保持 0.7 秒升起寒霜冰柱削弱对手！',
      ],
    },
    {
      'id': 'charge',
      'sign_word': '风',
      'coach_gloss': '风',
      'pose_title': '握拳蓄风',
      'skill_name': '青岚疾风斩',
      'steps': [
        '第一步：举起右手进入镜头中央',
        '第二步：五指自然收拢握紧成拳',
        '第三步：稳住 0.7 秒掀起青岚旋风并下回合增伤 1.7 倍！',
      ],
    },
    {
      'id': 'love_bloom',
      'sign_word': '爱',
      'coach_gloss': '爱',
      'pose_title': '我爱你手势',
      'skill_name': '繁花暖心愈',
      'steps': [
        '第一步：右手掌心面向镜头抬起',
        '第二步：同时伸直「大拇指、食指、小指」，弯收中指和无名指',
        '第三步：保持 0.7 秒召唤爱心繁花光环！',
      ],
    },
    {
      'id': 'purify',
      'sign_word': '晴',
      'coach_gloss': '帮助',
      'pose_title': '竖大拇指',
      'skill_name': '明晴净化',
      'steps': [
        '第一步：握拳举至镜头中央',
        '第二步：仅向上竖直伸出「大拇指」，保持另外四指收拢',
        '第三步：保持 0.7 秒释放晴朗净化并回血！',
      ],
    },
    {
      'id': 'counter',
      'sign_word': '稳',
      'coach_gloss': '月亮',
      'pose_title': 'OK 月印',
      'skill_name': '沉稳星月反制',
      'steps': [
        '第一步：右手面向镜头，大拇指与食指指尖捏成圆环',
        '第二步：伸直中指、无名指与小指',
        '第三步：保持 0.7 秒打出攻防兼备月印反制！',
      ],
    },
    {
      'id': 'signal_wave',
      'sign_word': '手机',
      'coach_gloss': '手机',
      'pose_title': '六/电话手势',
      'skill_name': '讯号震荡波',
      'steps': [
        '第一步：右手抬至镜头中央',
        '第二步：仅伸展「大拇指」与「小指」，其余三指收拢',
        '第三步：保持 0.7 秒释放地面震荡冲击波！',
      ],
    },
  ];

  // AI 分步教练状态
  bool _coachOpen = false;
  String _coachMoveId = 'fire';
  List<Map<String, dynamic>> _coachClipQueue = const [];
  String? _coachVideoUrl;
  int _coachReplayToken = 0;
  bool _coachChecking = false;
  int _coachMatchStreak = 0;
  Map<String, dynamic>? _coachEval;

  @override
  void initState() {
    super.initState();
    _room = Map<String, dynamic>.from(widget.initialRoom);
    UnityBridgeService.instance.switchMode(Unity3DMode.battleArena);
    _loadPresetMoves();
    _resetNudgeTimer();
    _gestureSub = UnityBridgeService.instance.events.listen((msg) {
      if (!mounted) return;
      final type = msg['type']?.toString();
      if (type == 'CAMERA_COACH_FRAME' && _coachOpen && !_casting) {
        final lmRaw = msg['landmarks'];
        if (lmRaw is List && lmRaw.length >= 21) {
          _evaluateCoachFrame(lmRaw);
        }
      } else if (type == 'CAMERA_GESTURE_BATTLE' && !_coachOpen && !_casting) {
        final lmRaw = msg['landmarks'];
        if (lmRaw is List && lmRaw.length >= 21) {
          _castFromCameraLandmarks(lmRaw);
        }
      }
    });
  }

  void _resetNudgeTimer() {
    _nudgeTimer?.cancel();
    _nudgeTimer = Timer(const Duration(seconds: 5), () {
      if (mounted && !_coachOpen && _battleLog.isEmpty) {
        setState(() => _showCoachNudge = true);
      }
    });
  }

  Future<void> _loadPresetMoves() async {
    try {
      final res = await _api.getJson('/api/activity/battle/preset-moves');
      final list = (res['moves'] as List?)?.cast<Map<String, dynamic>>();
      if (mounted && list != null && list.isNotEmpty) {
        setState(() => _moves = list);
      }
    } catch (_) {}
  }

  Map<String, dynamic> get _activeCoachMove {
    return _moves.firstWhere(
      (m) => m['id'] == _coachMoveId,
      orElse: () => _moves.first,
    );
  }

  Future<void> _openAiCoach(String moveId) async {
    setState(() {
      _coachOpen = true;
      _showCoachNudge = false;
      _coachMoveId = moveId;
      _coachMatchStreak = 0;
      _coachEval = null;
    });
    final move = _activeCoachMove;
    final gloss = (move['coach_gloss'] ?? move['sign_word'] ?? '你好').toString();
    try {
      final res = await _api.postJson('/api/digital-human/synthesize', {'text': gloss});
      final rawQueue = (res['queue'] as List?)
              ?.whereType<Map>()
              .map((e) => Map<String, dynamic>.from(e))
              .toList() ??
          const <Map<String, dynamic>>[];
      if (ApiWsClient.isStandaloneCloud && rawQueue.isNotEmpty) {
        if (mounted) {
          setState(() {
            _coachClipQueue = rawQueue;
            _coachVideoUrl = null;
            _coachReplayToken += 1;
          });
        }
        return;
      }
      final vUrl = res['video_url']?.toString() ?? '';
      if (mounted && vUrl.isNotEmpty) {
        setState(() {
          _coachClipQueue = const [];
          _coachVideoUrl = vUrl.startsWith('dh_static/') ? vUrl : '${ApiWsClient.baseUrl}$vUrl';
          _coachReplayToken += 1;
        });
      }
    } catch (_) {}
  }

  void _closeAiCoach() {
    setState(() {
      _coachOpen = false;
      _coachMatchStreak = 0;
    });
  }

  Future<void> _evaluateCoachFrame(List<dynamic> lmRaw) async {
    if (_coachChecking || _casting) return;
    _coachChecking = true;
    try {
      final landmarks = lmRaw
          .map((pt) => (pt as List).map((v) => (v as num).toDouble()).toList())
          .toList();
      final res = await _api.postJson('/api/activity/battle/coach-check', {
        'target_move_id': _coachMoveId,
        'landmarks': landmarks,
      });
      if (!mounted || !_coachOpen) return;
      final matched = res['matched'] == true;
      setState(() {
        _coachEval = res;
        _coachMatchStreak = matched ? (_coachMatchStreak + 1) : 0;
      });
      if (matched && _coachMatchStreak >= 2) {
        _coachMatchStreak = 0;
        setState(() => _coachOpen = false);
        await _castFromCameraLandmarks(lmRaw);
      }
    } catch (_) {
    } finally {
      _coachChecking = false;
    }
  }

  Future<void> _castPresetInCloudMode(String moveId) async {
    if (_casting) return;
    setState(() {
      _casting = true;
      _coachOpen = false;
      _showCoachNudge = false;
    });
    try {
      final p1 = _room['player1'] as Map<String, dynamic>;
      final res = await _api.postJson('/api/activity/battle/turn', {
        'room_id': _room['room_id'],
        'actor_user_id': p1['user_id'],
        'preset_move_id': moveId,
      });
      await _playTurnResolution(res, p1);
    } finally {
      if (mounted) setState(() => _casting = false);
    }
  }

  Future<void> _castFromCameraLandmarks(List<dynamic> lmRaw) async {
    if (_casting) return;
    setState(() {
      _casting = true;
      _showCoachNudge = false;
    });
    try {
      final p1 = _room['player1'] as Map<String, dynamic>;
      final landmarks = lmRaw
          .map((pt) => (pt as List).map((v) => (v as num).toDouble()).toList())
          .toList();
      final res = await _api.postJson('/api/activity/battle/turn-gesture', {
        'room_id': _room['room_id'],
        'actor_user_id': p1['user_id'],
        'landmarks': landmarks,
      });
      await _playTurnResolution(res, p1);
    } finally {
      if (mounted) setState(() => _casting = false);
    }
  }

  Future<void> _playTurnResolution(Map<String, dynamic> res, Map<String, dynamic> p1) async {
    final events = (res['turn_events'] as List).cast<Map<String, dynamic>>();
    for (int idx = 0; idx < events.length; idx++) {
      final ev = events[idx];
      if (idx > 0) {
        await Future.delayed(const Duration(milliseconds: 1050));
      }
      final isPlayer = ev['actor_id'] == p1['user_id'];
      final recipeRaw = ev['vfx_recipe'];
      UnityBridgeService.instance.castBattleSkill(
        isPlayerActor: isPlayer,
        skillName: ev['skill_name'].toString(),
        vfx: ev['vfx'].toString(),
        damageDealt: ev['damage_dealt'] as int,
        shieldGained: ev['shield_gained'] as int,
        healed: ev['healed'] as int,
        hapticIntensity: ev['haptic_intensity'].toString(),
        vfxRecipe: recipeRaw is Map<String, dynamic> ? recipeRaw : null,
      );
      await HapticsService.battleImpact(ev['haptic_intensity'].toString());
    }

    final updated = res['room'] as Map<String, dynamic>;
    setState(() {
      _room = updated;
      if (events.isNotEmpty) {
        final e0 = events.first;
        final elemTag = (e0['vfx_recipe'] as Map?)?['element_tag']?.toString() ?? '实时特效';
        _lastSkillSummary = '手势「${e0['sign_word']}」→ [$elemTag] ${e0['skill_name']}（伤 ${e0['damage_dealt']} / 盾 +${e0['shield_gained']} / 疗 +${e0['healed']}）';
        for (final ev in events) {
          final actor = ev['actor_id'] == p1['user_id'] ? p1['name'] : ((updated['player2'] as Map?)?['name'] ?? '对手');
          _battleLog.insert(0, '$actor 手势「${ev['sign_word']} → ${ev['skill_name']}」 · 伤 ${ev['damage_dealt']} / 盾 +${ev['shield_gained']} / 疗 +${ev['healed']}');
        }
      }
    });

    if (updated['winner'] != null && mounted) {
      await Future.delayed(const Duration(milliseconds: 650));
      if (!mounted) return;
      Navigator.of(context).pushReplacement(
        MaterialPageRoute(builder: (_) => BattleResultPage(room: updated)),
      );
    }
  }

  @override
  void dispose() {
    _nudgeTimer?.cancel();
    _gestureSub?.cancel();
    super.dispose();
  }

  Widget _buildCoachOverlayCard() {
    final move = _activeCoachMove;
    final steps = (move['steps'] as List?)?.map((e) => e.toString()).toList() ?? const <String>[];
    final fingers = (_coachEval?['fingers'] as List?)?.cast<Map<String, dynamic>>() ??
        const [
          {'name': '大拇指', 'ok': false},
          {'name': '食指', 'ok': false},
          {'name': '中指', 'ok': false},
          {'name': '无名指', 'ok': false},
          {'name': '小指', 'ok': false},
        ];
    final matchPct = (_coachEval?['match_percent'] as num?)?.toInt() ?? 0;
    final tip = _coachEval?['next_tip']?.toString() ?? '跟着左侧原创 AI 教练慢动作摆好五指，对着左下镜头稳住 0.5 秒即刻出招';

    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(AppRadius.card),
        border: Border.all(color: AppColors.accent, width: 1.4),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              const Icon(Icons.school_outlined, size: 16, color: AppColors.accent),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  '原创 AI 教练分步教学 · 手语「${move['sign_word']}」→ ${move['skill_name']}',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w700, color: AppColors.accentInk),
                ),
              ),
              InkWell(
                onTap: _closeAiCoach,
                child: const Padding(
                  padding: EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                  child: Text('收起', style: TextStyle(fontSize: 12, color: AppColors.inkSecondary)),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          SizedBox(
            height: 132,
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // 左侧：原创深藏青 2D AI 手语主播慢放示范（零侵权、零跳变）
                Expanded(
                  flex: 4,
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(AppRadius.control),
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        buildDigitalHumanStage(
                          idleUrl: ApiWsClient.isStandaloneCloud
                              ? 'dh_static/idle.mp4'
                              : '${ApiWsClient.baseUrl}/api/digital-human/idle.mp4',
                          activeVideoUrl: _coachVideoUrl,
                          clipQueue: _coachClipQueue.isNotEmpty ? _coachClipQueue : null,
                          playbackRate: 0.65,
                          loop: true,
                          replayToken: _coachReplayToken,
                        ),
                        Positioned(
                          left: 6,
                          bottom: 6,
                          child: Container(
                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                            decoration: BoxDecoration(
                              color: Colors.black.withValues(alpha: 0.62),
                              borderRadius: BorderRadius.circular(99),
                            ),
                            child: Text(
                              '0.65x 慢放 · ${move['pose_title'] ?? ''}',
                              style: const TextStyle(fontSize: 10, color: Colors.white, fontWeight: FontWeight.w600),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                // 右侧：分步口诀 + 实时五指检测状态灯
                Expanded(
                  flex: 6,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Expanded(
                        child: ListView(
                          padding: EdgeInsets.zero,
                          children: steps
                              .map((s) => Padding(
                                    padding: const EdgeInsets.only(bottom: 3),
                                    child: Text(
                                      s,
                                      style: const TextStyle(fontSize: 11, color: AppColors.inkPrimary, height: 1.3),
                                    ),
                                  ))
                              .toList(),
                        ),
                      ),
                      const SizedBox(height: 4),
                      Wrap(
                        spacing: 4,
                        runSpacing: 4,
                        children: fingers.map((f) {
                          final ok = f['ok'] == true;
                          return Container(
                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                            decoration: BoxDecoration(
                              color: ok ? AppColors.accentSoft : AppColors.surfaceSubtle,
                              borderRadius: BorderRadius.circular(99),
                              border: Border.all(color: ok ? AppColors.accent : AppColors.border),
                            ),
                            child: Text(
                              '${f['name']}${ok ? ' ✓' : ' ○'}',
                              style: TextStyle(
                                fontSize: 10,
                                fontWeight: FontWeight.w600,
                                color: ok ? AppColors.accentInk : AppColors.inkSecondary,
                              ),
                            ),
                          );
                        }).toList(),
                      ),
                      const SizedBox(height: 4),
                      ClipRRect(
                        borderRadius: BorderRadius.circular(99),
                        child: LinearProgressIndicator(
                          value: (matchPct / 100.0).clamp(0.0, 1.0),
                          minHeight: 5,
                          backgroundColor: AppColors.surfaceSubtle,
                          valueColor: const AlwaysStoppedAnimation<Color>(AppColors.accent),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 6),
          Row(
            children: [
              Expanded(
                child: Text(
                  tip,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600, color: AppColors.accentInk),
                ),
              ),
              if (ApiWsClient.isStandaloneCloud) ...[
                const SizedBox(width: 8),
                FilledButton(
                  onPressed: _casting ? null : () => _castPresetInCloudMode(_coachMoveId),
                  style: FilledButton.styleFrom(
                    minimumSize: const Size(0, 28),
                    padding: const EdgeInsets.symmetric(horizontal: 10),
                  ),
                  child: const Text('演练出招', style: TextStyle(fontSize: 11)),
                ),
              ],
            ],
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final p1 = _room['player1'] as Map<String, dynamic>;
    final p2 = (_room['player2'] as Map<String, dynamic>?) ?? {'name': '等待对手', 'hp': 100, 'shield': 0};
    final int p1Hp = p1['hp'] as int;
    final int p2Hp = p2['hp'] as int;

    return Scaffold(
      appBar: AppBar(
        title: Text('第 ${_room['turn']} 回合 · 100 血纯手势对决'),
        actions: [
          TextButton.icon(
            onPressed: () => _coachOpen ? _closeAiCoach() : _openAiCoach(_coachMoveId),
            icon: Icon(_coachOpen ? Icons.close : Icons.school_outlined, size: 17),
            label: Text(_coachOpen ? '关闭教练' : 'AI 教练', style: const TextStyle(fontSize: 12)),
          ),
        ],
      ),
      body: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(AppSpacing.lg, AppSpacing.xs, AppSpacing.lg, AppSpacing.md),
          child: Column(
            children: [
              // 顶部 100 HP 双血条 HUD
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(AppSpacing.md),
                  child: Row(
                    children: [
                      Expanded(
                        child: _HpBar(
                          name: '${p1['name']} ${(p1['shield'] as int) > 0 ? '(盾+${p1['shield']})' : ''}',
                          hp: p1Hp,
                          color: AppColors.accent,
                        ),
                      ),
                      const SizedBox(width: AppSpacing.md),
                      Expanded(
                        child: _HpBar(
                          name: p2['name'].toString().replaceFirst('AI 守擂师 · ', 'AI·'),
                          hp: p2Hp,
                          color: AppColors.enemyHp,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: AppSpacing.sm),
              // 中央云镜暮金天台 3D 二次元动漫实时战斗舞台
              AspectRatio(
                aspectRatio: _coachOpen ? 16 / 8.5 : 16 / 10,
                child: UnityViewportFrame(
                  mode: Unity3DMode.battleArena,
                  statusLabel: '云镜暮金天台 · 实时语义 3D 手势战斗舞台',
                  topRightOverlay: _showCoachNudge && !_coachOpen
                      ? FilledButton.tonalIcon(
                          onPressed: () => _openAiCoach('fire'),
                          icon: const Icon(Icons.school_outlined, size: 15),
                          label: const Text('不会比划？AI 教练教', style: TextStyle(fontSize: 11)),
                          style: FilledButton.styleFrom(
                            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                            minimumSize: const Size(0, 30),
                          ),
                        )
                      : null,
                ),
              ),
              const SizedBox(height: AppSpacing.sm),
              // 可折叠的原创 AI 教练分步手势教学面板
              if (_coachOpen) _buildCoachOverlayCard(),
              // 底部严格纯手势实战控制台（零文字输入、零点击直放技能！）
              Expanded(
                child: Card(
                  child: Padding(
                    padding: const EdgeInsets.all(AppSpacing.md),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Text(
                          _lastSkillSummary,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                        ),
                        const SizedBox(height: 8),
                        Expanded(
                          child: Row(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              // 左侧 50%：真实 60fps 前置摄像头手势追踪与五指识别窗（唯一出招途径）
                              Expanded(
                                flex: 5,
                                child: ClipRRect(
                                  borderRadius: BorderRadius.circular(AppRadius.control),
                                  child: kIsWeb
                                      ? buildWebEmbedFrame(
                                          url: 'mediapipe/camera_hand_tracker.html?mode=battle',
                                          allowCamera: true,
                                        )
                                      : Container(
                                          color: AppColors.surfaceSubtle,
                                          alignment: Alignment.center,
                                          padding: const EdgeInsets.all(8),
                                          child: const Text(
                                            '纯摄像头手势出招区\n请举手比划手语释放实时特效',
                                            textAlign: TextAlign.center,
                                            style: TextStyle(fontSize: 11, color: AppColors.inkSecondary),
                                          ),
                                        ),
                                ),
                              ),
                              const SizedBox(width: 10),
                              // 右侧 50%：实时回合战报与纯手势规则提示
                              Expanded(
                                flex: 5,
                                child: Container(
                                  padding: const EdgeInsets.all(8),
                                  decoration: BoxDecoration(
                                    color: AppColors.surfaceSubtle,
                                    borderRadius: BorderRadius.circular(AppRadius.control),
                                  ),
                                  child: _battleLog.isEmpty
                                      ? Column(
                                          crossAxisAlignment: CrossAxisAlignment.start,
                                          children: [
                                            const Text(
                                              '100% 纯手势实战规则',
                                              style: TextStyle(fontSize: 11, fontWeight: FontWeight.w700, color: AppColors.accentInk),
                                            ),
                                            const SizedBox(height: 4),
                                            const Expanded(
                                              child: Text(
                                                '对着左侧镜头比划任意手语（火/保护/雷/水/冰/风/爱/晴/稳/手机等），保持 0.7 秒将实时生成对应 3D 特效！\n不会比划？点下方任意招式让 AI 教练一步步教。',
                                                style: TextStyle(fontSize: 11, color: AppColors.inkSecondary, height: 1.45),
                                              ),
                                            ),
                                          ],
                                        )
                                      : ListView.separated(
                                          itemCount: _battleLog.length,
                                          separatorBuilder: (_, __) => const SizedBox(height: 4),
                                          itemBuilder: (_, i) => Text(
                                            _battleLog[i],
                                            style: const TextStyle(fontSize: 11, color: AppColors.inkSecondary, height: 1.35),
                                          ),
                                        ),
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 8),
                        // 手势学习引导条：点击仅唤起「AI 教练分步教学」，严禁直接点按钮作弊出招！
                        SizedBox(
                          height: 36,
                          child: ListView.separated(
                            scrollDirection: Axis.horizontal,
                            itemCount: _moves.length,
                            separatorBuilder: (_, __) => const SizedBox(width: 6),
                            itemBuilder: (_, i) {
                              final g = _moves[i];
                              final active = _coachOpen && _coachMoveId == g['id'];
                              return OutlinedButton(
                                style: OutlinedButton.styleFrom(
                                  backgroundColor: active ? AppColors.accentSoft : AppColors.surface,
                                  side: BorderSide(color: active ? AppColors.accent : AppColors.borderStrong),
                                  padding: const EdgeInsets.symmetric(horizontal: 10),
                                  minimumSize: const Size(0, 34),
                                ),
                                onPressed: () => _openAiCoach(g['id'].toString()),
                                child: Text(
                                  '学·${g['sign_word']} (${g['pose_title'] ?? ''})',
                                  style: TextStyle(
                                    fontSize: 12,
                                    color: active ? AppColors.accentInk : AppColors.inkPrimary,
                                    fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                                  ),
                                ),
                              );
                            },
                          ),
                        ),
                      ],
                    ),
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

class _HpBar extends StatelessWidget {
  final String name;
  final int hp;
  final Color color;

  const _HpBar({required this.name, required this.hp, required this.color});

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Expanded(
              child: Text(name, maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
            ),
            Text('$hp/100', style: TextStyle(fontSize: 13, fontWeight: FontWeight.w700, color: color)),
          ],
        ),
        const SizedBox(height: 6),
        ClipRRect(
          borderRadius: BorderRadius.circular(99),
          child: LinearProgressIndicator(
            value: (hp / 100.0).clamp(0.0, 1.0),
            minHeight: 8,
            backgroundColor: AppColors.surfaceSubtle,
            valueColor: AlwaysStoppedAnimation<Color>(color),
          ),
        ),
      ],
    );
  }
}
