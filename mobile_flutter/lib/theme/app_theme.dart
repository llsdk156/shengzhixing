import 'package:flutter/material.dart';

/// 严格遵守 `.agent/skills/anti-ai-design/SKILL.md`（融合 quiet-ai-ui / Hallmark v2 / taste-skill）：
/// 暖白纸感画布 + 单一沉稳松绿主色 + 高对比炭墨字 + 零冗余装饰图标 + WCAG AA 4.5:1 对比度。
abstract final class AppColors {
  static const Color canvas = Color(0xFFF7F6F2);
  static const Color surface = Color(0xFFFFFFFF);
  static const Color surfaceSubtle = Color(0xFFF1EFE9);
  static const Color border = Color(0xFFE6E3DB);
  static const Color borderStrong = Color(0xFFD2CEC3);

  static const Color inkPrimary = Color(0xFF18181B);
  static const Color inkSecondary = Color(0xFF5E5C57);
  static const Color inkMuted = Color(0xFF7B7870);

  // 全局唯一主强调色（严禁混用紫蓝霓虹渐变）
  static const Color accent = Color(0xFF1F6E5C);
  static const Color accentSoft = Color(0xFFE3F0EC);
  static const Color accentInk = Color(0xFF155345);

  // 语义状态色
  static const Color warning = Color(0xFFB46914);
  static const Color warningSoft = Color(0xFFFBF4E6);
  static const Color danger = Color(0xFFB4342C);
  static const Color dangerSoft = Color(0xFFFDF1F0);
  static const Color enemyHp = Color(0xFFB45344);
}

abstract final class AppRadius {
  static const double control = 10;
  static const double card = 14;
  static const double pill = 999;
}

abstract final class AppSpacing {
  static const double xs = 4;
  static const double sm = 8;
  static const double md = 12;
  static const double lg = 16;
  static const double xl = 24;
}

ThemeData buildShengZhiXingTheme() {
  const fallbackFonts = <String>[
    'PingFang SC',
    'MiSans',
    'Microsoft YaHei',
    'Noto Sans CJK SC',
    'sans-serif',
  ];
  final base = ThemeData(
    useMaterial3: true,
    brightness: Brightness.light,
    fontFamily: 'NotoSansSC',
    fontFamilyFallback: fallbackFonts,
  );
  return base.copyWith(
    scaffoldBackgroundColor: AppColors.canvas,
    colorScheme: const ColorScheme.light(
      primary: AppColors.accent,
      onPrimary: Colors.white,
      secondary: AppColors.accentSoft,
      onSecondary: AppColors.accentInk,
      surface: AppColors.surface,
      onSurface: AppColors.inkPrimary,
      error: AppColors.danger,
      onError: Colors.white,
      outline: AppColors.border,
    ),
    appBarTheme: const AppBarTheme(
      backgroundColor: AppColors.canvas,
      foregroundColor: AppColors.inkPrimary,
      elevation: 0,
      scrolledUnderElevation: 0,
      centerTitle: true,
      titleTextStyle: TextStyle(
        fontFamily: 'NotoSansSC',
        color: AppColors.inkPrimary,
        fontSize: 16,
        fontWeight: FontWeight.w600,
        letterSpacing: -0.2,
      ),
    ),
    dividerTheme: const DividerThemeData(
      color: AppColors.border,
      thickness: 1,
      space: 1,
    ),
    cardTheme: CardThemeData(
      color: AppColors.surface,
      elevation: 0,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(AppRadius.card),
        side: const BorderSide(color: AppColors.border),
      ),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        backgroundColor: AppColors.accent,
        foregroundColor: Colors.white,
        minimumSize: const Size.fromHeight(48),
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(AppRadius.control),
        ),
        textStyle: const TextStyle(
          fontSize: 15,
          fontWeight: FontWeight.w600,
        ),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        foregroundColor: AppColors.inkPrimary,
        side: const BorderSide(color: AppColors.borderStrong),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(AppRadius.control),
        ),
        textStyle: const TextStyle(
          fontSize: 13,
          fontWeight: FontWeight.w500,
        ),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: AppColors.surfaceSubtle,
      contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(AppRadius.control),
        borderSide: const BorderSide(color: AppColors.border),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(AppRadius.control),
        borderSide: const BorderSide(color: AppColors.border),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(AppRadius.control),
        borderSide: const BorderSide(color: AppColors.accent, width: 1.5),
      ),
      hintStyle: const TextStyle(color: AppColors.inkMuted, fontSize: 14),
    ),
  );
}
