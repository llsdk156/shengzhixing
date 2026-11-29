import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// 非 Web 平台（Android / iOS）占位提示，原生端可直连 streamUrl 播放。
Widget buildNativeVideoPlayer({
  required String streamUrl,
  required String posterUrl,
  double playbackRate = 1.0,
}) {
  return Container(
    color: const Color(0xFF111317),
    alignment: Alignment.center,
    padding: const EdgeInsets.all(14),
    child: const Text(
      '请点击下方「前往原出处」或使用 Web 端内置原生播放器直接观看真人视频',
      textAlign: TextAlign.center,
      style: TextStyle(color: AppColors.canvas, fontSize: 12),
    ),
  );
}
