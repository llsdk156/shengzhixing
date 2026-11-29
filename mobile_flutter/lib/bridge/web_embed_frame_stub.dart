import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// 非 Web 平台（Android / iOS）的轻量内嵌占位实现。
void setWebIframesInteractive(bool interactive) {}
void postMessageToWebIframes(Map<String, dynamic> message) {}

Widget buildWebEmbedFrame({
  required String url,
  String fallbackText = '原生端请在真机启用摄像头或内嵌播放器',
  bool allowCamera = false,
}) {
  return Container(
    color: AppColors.surfaceSubtle,
    alignment: Alignment.center,
    padding: const EdgeInsets.all(10),
    child: Text(
      fallbackText,
      textAlign: TextAlign.center,
      style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary, height: 1.4),
    ),
  );
}
