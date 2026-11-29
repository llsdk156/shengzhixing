import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// 非 Web 端 2D 真人手语数字人轻量占位实现。
Widget buildDigitalHumanStage({
  required String idleUrl,
  String? activeVideoUrl,
  List<Map<String, dynamic>>? clipQueue,
  double playbackRate = 1.0,
  bool loop = false,
  int replayToken = 0,
  void Function(double currentSec)? onTimeUpdate,
  void Function(int glossIndex)? onClipIndexChanged,
  VoidCallback? onPlaybackDone,
}) {
  return Container(
    color: const Color(0xFFF5F5F0),
    alignment: Alignment.center,
    child: const Text(
      '2D 真人手语数字人就绪',
      style: TextStyle(color: AppColors.inkSecondary, fontSize: 13),
    ),
  );
}
