import 'package:flutter/material.dart';

import 'unity_bridge_service.dart';
import '../theme/app_theme.dart';

/// 原生端（Android / iOS）3D 视口实现：
/// 打包接入 Unity 6 URP `unityLibrary` / `UnityFramework` 后直接切换为 `EmbedUnity`。
Widget buildRealtime3DViewport({
  required Unity3DMode mode,
  required String statusLabel,
  String? activeGloss,
}) {
  final asset = switch (mode) {
    Unity3DMode.battleArena => 'assets/renders/unity_urp_battle.png',
    Unity3DMode.learnOrbit => 'assets/renders/unity_urp_learn_orbit.png',
    Unity3DMode.dialogueLive => 'assets/renders/unity_urp_learn_orbit.png',
    Unity3DMode.signStudio => 'assets/renders/unity_urp_studio.png',
  };
  return Image.asset(
    asset,
    fit: BoxFit.cover,
    width: double.infinity,
    height: double.infinity,
    errorBuilder: (_, __, ___) => Center(
      child: Text(
        statusLabel,
        textAlign: TextAlign.center,
        style: const TextStyle(fontSize: 13, color: AppColors.inkSecondary),
      ),
    ),
  );
}
