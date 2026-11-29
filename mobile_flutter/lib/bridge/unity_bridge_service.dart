import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';

import '../theme/app_theme.dart';
import 'realtime_3d_view_stub.dart'
    if (dart.library.js_interop) 'realtime_3d_view_web.dart';

/// 与 Unity `FlutterBridgeReceiver.cs` 及 Web 60fps 3D 引擎 1:1 对应的四模式 3D 渲染常量。
enum Unity3DMode {
  signStudio('SignStudioMode'),
  learnOrbit('LearnOrbitMode'),
  dialogueLive('DialogueLiveMode'),
  battleArena('BattleArenaMode');

  final String wireName;
  const Unity3DMode(this.wireName);
}

/// Flutter <-> 实时 3D 引擎（中国真人写实 PBR .glb / VRM / Unity 6 URP）强类型双向消息服务。
class UnityBridgeService {
  UnityBridgeService._();
  static final UnityBridgeService instance = UnityBridgeService._();

  final StreamController<Map<String, dynamic>> _inboundEvents =
      StreamController<Map<String, dynamic>>.broadcast();
  final StreamController<Map<String, dynamic>> _outboundCommands =
      StreamController<Map<String, dynamic>>.broadcast();

  Stream<Map<String, dynamic>> get events => _inboundEvents.stream;
  Stream<Map<String, dynamic>> get outboundCommands => _outboundCommands.stream;

  Unity3DMode _currentMode = Unity3DMode.signStudio;
  // 活动二 3D 对战默认采用高颜值二次元动漫 VRM 形象
  String _activeAvatarGlb = './models/linqing.vrm';
  String _lastGloss = '你好';
  double _playbackSpeed = 1.0;

  Unity3DMode get currentMode => _currentMode;
  String get activeAvatarGlb => _activeAvatarGlb;
  String get lastGloss => _lastGloss;
  double get playbackSpeed => _playbackSpeed;

  void switchMode(Unity3DMode mode) {
    _currentMode = mode;
    _sendCommand('SWITCH_MODE', mode.wireName);
  }

  void loadAvatarGlb({
    required String slot,
    required String glbUrl,
    String avatarType = 'human_cn_real',
  }) {
    if (slot == 'signer') _activeAvatarGlb = glbUrl;
    _sendCommand(
      'LOAD_AVATAR_GLB',
      jsonEncode({'slot': slot, 'glbUrl': glbUrl, 'avatarType': avatarType}),
    );
  }

  void playGlossSequence(
    List<Map<String, dynamic>> sequence, {
    bool? loop,
    Unity3DMode? targetMode,
  }) {
    if (sequence.isNotEmpty) {
      _lastGloss = sequence.map((e) => e['gloss']).join(' · ');
    }
    final payload = <String, dynamic>{'gloss_sequence': sequence};
    if (loop != null) payload['loop'] = loop;
    _sendCommand('PLAY_GLOSS_QUEUE', jsonEncode(payload), targetMode: targetMode);
  }

  void replayLast({Unity3DMode? targetMode}) {
    _sendCommand('REPLAY_LAST', '{}', targetMode: targetMode);
  }

  void setPlaybackSpeed(double speed, {Unity3DMode? targetMode}) {
    _playbackSpeed = speed;
    _sendCommand('SET_PLAYBACK_SPEED', speed.toStringAsFixed(2), targetMode: targetMode);
  }

  void orbitCamera(double deltaDegrees) {
    _sendCommand('ORBIT_CAMERA', deltaDegrees.toStringAsFixed(1));
  }

  void castBattleSkill({
    required bool isPlayerActor,
    required String skillName,
    required String vfx,
    required int damageDealt,
    required int shieldGained,
    required int healed,
    required String hapticIntensity,
    Map<String, dynamic>? vfxRecipe,
  }) {
    _sendCommand(
      'BATTLE_CAST_SKILL',
      jsonEncode({
        'isPlayerActor': isPlayerActor,
        'skillName': skillName,
        'vfx': vfx,
        'damageDealt': damageDealt,
        'shieldGained': shieldGained,
        'healed': healed,
        'hapticIntensity': hapticIntensity,
        if (vfxRecipe != null) 'vfxRecipe': vfxRecipe,
      }),
      targetMode: Unity3DMode.battleArena,
    );
  }

  void onUnityMessage(String rawJson) {
    try {
      final map = jsonDecode(rawJson) as Map<String, dynamic>;
      _inboundEvents.add(map);
    } catch (_) {}
  }

  void _sendCommand(String action, String payload, {Unity3DMode? targetMode}) {
    final packet = <String, dynamic>{
      'action': action,
      'payload': payload,
      if (targetMode != null) 'targetMode': targetMode.wireName,
    };
    _outboundCommands.add(packet);
    debugPrint('[Flutter -> 3D Engine] ${jsonEncode(packet)}');
  }
}

/// 嵌入式 60fps 实时 3D 骨骼与特效视口容器。
class UnityViewportFrame extends StatelessWidget {
  final Unity3DMode mode;
  final String statusLabel;
  final String? activeGloss;
  final GestureDragUpdateCallback? onHorizontalDragUpdate;
  final Widget? topRightOverlay;
  final Widget? bottomOverlay;

  const UnityViewportFrame({
    super.key,
    required this.mode,
    required this.statusLabel,
    this.activeGloss,
    this.onHorizontalDragUpdate,
    this.topRightOverlay,
    this.bottomOverlay,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      decoration: BoxDecoration(
        color: const Color(0xFFFAF9F6),
        borderRadius: BorderRadius.circular(AppRadius.card),
        border: Border.all(color: AppColors.border),
      ),
      clipBehavior: Clip.antiAlias,
      child: Stack(
        fit: StackFit.expand,
        children: [
          buildRealtime3DViewport(
            mode: mode,
            statusLabel: statusLabel,
            activeGloss: activeGloss,
          ),
          if (activeGloss != null &&
              activeGloss!.isNotEmpty &&
              bottomOverlay == null)
            Positioned(
              left: 10,
              bottom: 10,
              child: IgnorePointer(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                  decoration: BoxDecoration(
                    color: AppColors.surface.withValues(alpha: 0.92),
                    borderRadius: BorderRadius.circular(AppRadius.pill),
                    border: Border.all(color: AppColors.border),
                  ),
                  child: Text(
                    '正在演示：$activeGloss',
                    style: const TextStyle(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: AppColors.accentInk,
                    ),
                  ),
                ),
              ),
            ),
          if (topRightOverlay != null)
            Positioned(top: 10, right: 10, child: topRightOverlay!),
          if (bottomOverlay != null)
            Positioned(left: 10, right: 10, bottom: 10, child: bottomOverlay!),
        ],
      ),
    );
  }
}
