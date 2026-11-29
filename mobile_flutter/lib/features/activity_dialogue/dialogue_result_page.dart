import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../services/api_ws_client.dart';
import '../../services/haptics_service.dart';
import '../../theme/app_theme.dart';

/// 活动一结算页：4 维能力雷达图 + 逐轮点评 + 专属电子奖状签发 + 一键发朋友圈。
class DialogueResultPage extends StatefulWidget {
  final Map<String, dynamic> result;

  const DialogueResultPage({super.key, required this.result});

  @override
  State<DialogueResultPage> createState() => _DialogueResultPageState();
}

class _DialogueResultPageState extends State<DialogueResultPage> {
  final ApiWsClient _api = ApiWsClient();
  bool _sharing = false;

  Future<void> _shareToMoments() async {
    setState(() => _sharing = true);
    try {
      final r = widget.result;
      await _api.postJson('/api/moments', {
        'author_id': r['user_id'] ?? 'demo_user',
        'author_name': r['nickname'] ?? '林清',
        'content':
            '完成了「${r['scenario']}」AI 全程手语对话挑战，综合得分 ${r['total_score']} 分，获颁「${r['award_title']}」电子奖状（编号 ${r['certificate_serial']}）。',
        'media_type': 'certificate',
      });
      await HapticsService.confirmSpeak();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('电子奖状已成功发布至朋友圈')),
      );
      Navigator.of(context).pop();
    } finally {
      if (mounted) setState(() => _sharing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final r = widget.result;
    final radar = r['radar'] as Map<String, dynamic>;
    final reviews = (r['rounds_review'] as List).cast<Map<String, dynamic>>();

    return Scaffold(
      appBar: AppBar(title: const Text('挑战评价与颁证')),
      body: ListView(
        padding: const EdgeInsets.all(AppSpacing.lg),
        children: [
          // 总分 + 4 维能力雷达图
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.lg),
              child: Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text('综合得分', style: TextStyle(fontSize: 13, color: AppColors.inkSecondary)),
                        const SizedBox(height: 4),
                        Text(
                          '${r['total_score']}',
                          style: const TextStyle(fontSize: 40, fontWeight: FontWeight.w700, color: AppColors.accent),
                        ),
                        const SizedBox(height: 6),
                        Text(
                          r['award_title'].toString(),
                          style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: AppColors.accentInk),
                        ),
                      ],
                    ),
                  ),
                  SizedBox(
                    width: 148,
                    height: 148,
                    child: CustomPaint(
                      painter: _FourAxisRadarPainter(
                        values: [
                          (radar['handshape'] as num).toDouble() / 100.0,
                          (radar['fluency'] as num).toDouble() / 100.0,
                          (radar['semantics'] as num).toDouble() / 100.0,
                          (radar['coherence'] as num).toDouble() / 100.0,
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          // 专属电子奖状
          Container(
            padding: const EdgeInsets.all(20),
            decoration: BoxDecoration(
              color: const Color(0xFFF9F6EE),
              borderRadius: BorderRadius.circular(AppRadius.card),
              border: Border.all(color: const Color(0xFFC8AE78), width: 1.5),
            ),
            child: Column(
              children: [
                const Text('声之形 · AI 纯手语实战认证', style: TextStyle(fontSize: 12, color: AppColors.inkSecondary)),
                const SizedBox(height: 8),
                Text(r['award_title'].toString(), style: const TextStyle(fontSize: 20, fontWeight: FontWeight.w700)),
                const SizedBox(height: 10),
                Text(
                  '授予 ${r['nickname']}  ·  综合评分 ${r['total_score']} 分',
                  style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600, color: AppColors.accentInk),
                ),
                const SizedBox(height: 8),
                Text(
                  '证书编号：${r['certificate_serial']}  ·  ${r['issued_date']}',
                  style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary),
                ),
              ],
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          FilledButton(
            onPressed: _sharing ? null : _shareToMoments,
            child: Text(_sharing ? '正在发布...' : '一键发布奖状到朋友圈'),
          ),
          const SizedBox(height: AppSpacing.lg),
          // AI 总结与逐轮复盘
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.lg),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('AI 综合评价', style: TextStyle(fontSize: 15, fontWeight: FontWeight.w600)),
                  const SizedBox(height: 6),
                  Text(r['summary_feedback'].toString(), style: const TextStyle(fontSize: 14, height: 1.5)),
                  const Divider(height: 24),
                  ...reviews.map(
                    (rv) => Padding(
                      padding: const EdgeInsets.only(bottom: 10),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text('第 ${rv['round']} 轮：${rv['user_sentence']}', style: const TextStyle(fontWeight: FontWeight.w600)),
                          const SizedBox(height: 2),
                          Text(rv['feedback'].toString(), style: const TextStyle(fontSize: 13, color: AppColors.inkSecondary)),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _FourAxisRadarPainter extends CustomPainter {
  final List<double> values;
  _FourAxisRadarPainter({required this.values});

  @override
  void paint(Canvas canvas, Size size) {
    final center = Offset(size.width / 2, size.height / 2);
    final radius = size.width * 0.42;
    final gridPaint = Paint()
      ..color = AppColors.borderStrong
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;

    for (final scale in [0.5, 1.0]) {
      final path = Path();
      for (int i = 0; i < 4; i++) {
        final angle = -math.pi / 2 + i * math.pi / 2;
        final pt = Offset(center.dx + math.cos(angle) * radius * scale, center.dy + math.sin(angle) * radius * scale);
        if (i == 0) {
          path.moveTo(pt.dx, pt.dy);
        } else {
          path.lineTo(pt.dx, pt.dy);
        }
      }
      path.close();
      canvas.drawPath(path, gridPaint);
    }

    final dataPath = Path();
    for (int i = 0; i < 4; i++) {
      final angle = -math.pi / 2 + i * math.pi / 2;
      final v = values[i].clamp(0.1, 1.0);
      final pt = Offset(center.dx + math.cos(angle) * radius * v, center.dy + math.sin(angle) * radius * v);
      if (i == 0) {
        dataPath.moveTo(pt.dx, pt.dy);
      } else {
        dataPath.lineTo(pt.dx, pt.dy);
      }
    }
    dataPath.close();

    canvas.drawPath(
      dataPath,
      Paint()..color = AppColors.accent.withValues(alpha: 0.22),
    );
    canvas.drawPath(
      dataPath,
      Paint()
        ..color = AppColors.accent
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2,
    );
  }

  @override
  bool shouldRepaint(covariant _FourAxisRadarPainter oldDelegate) => oldDelegate.values != values;
}
