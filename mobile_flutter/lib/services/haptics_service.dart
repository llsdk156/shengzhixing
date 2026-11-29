import 'package:flutter/services.dart';

/// 听障人群专属触觉震动服务：用清晰可辨的线性马达震动替代提示音与战斗打击音效。
abstract final class HapticsService {
  static Future<void> confirmSpeak() => HapticFeedback.mediumImpact();
  static Future<void> newHearingCaption() => HapticFeedback.selectionClick();
  static Future<void> moderationBlocked() => HapticFeedback.heavyImpact();

  static Future<void> battleImpact(String intensity) async {
    switch (intensity) {
      case 'heavy':
        await HapticFeedback.heavyImpact();
        await Future.delayed(const Duration(milliseconds: 70));
        await HapticFeedback.mediumImpact();
        break;
      case 'medium':
        await HapticFeedback.mediumImpact();
        break;
      default:
        await HapticFeedback.lightImpact();
    }
  }
}
