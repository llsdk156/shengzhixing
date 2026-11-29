import 'package:flutter/material.dart';

import '../../services/api_ws_client.dart';
import '../../theme/app_theme.dart';

/// 活动二胜负结算与本局巩固手语复盘页。
class BattleResultPage extends StatefulWidget {
  final Map<String, dynamic> room;

  const BattleResultPage({super.key, required this.room});

  @override
  State<BattleResultPage> createState() => _BattleResultPageState();
}

class _BattleResultPageState extends State<BattleResultPage> {
  final ApiWsClient _api = ApiWsClient();
  bool _shared = false;

  Future<void> _shareReport() async {
    final p1 = widget.room['player1'] as Map<String, dynamic>;
    final p2 = widget.room['player2'] as Map<String, dynamic>;
    final signs = (widget.room['practiced_signs'] as List).join('、');
    final win = widget.room['winner'] == 'player1';

    await _api.postJson('/api/moments', {
      'author_id': p1['user_id'] ?? 'demo_user',
      'author_name': p1['name'] ?? '林清',
      'content': '在 100 血 3D 手势回合对战中${win ? '战胜了' : '切磋了'} ${p2['name']}（第 ${widget.room['turn']} 回合），实战巩固手语：$signs。',
      'media_type': 'none',
    });
    if (!mounted) return;
    setState(() => _shared = true);
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('对战战报已分享至朋友圈')),
    );
  }

  @override
  Widget build(BuildContext context) {
    final win = widget.room['winner'] == 'player1';
    final p1 = widget.room['player1'] as Map<String, dynamic>;
    final p2 = widget.room['player2'] as Map<String, dynamic>;
    final signs = (widget.room['practiced_signs'] as List).map((e) => e.toString()).toList();

    return Scaffold(
      appBar: AppBar(title: const Text('对局结算与手语复盘')),
      body: Padding(
        padding: const EdgeInsets.all(AppSpacing.lg),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Card(
              child: Padding(
                padding: const EdgeInsets.all(24),
                child: Column(
                  children: [
                    Text(
                      win ? '手势对决胜利' : '惜败对手，再接再厉',
                      style: TextStyle(
                        fontSize: 24,
                        fontWeight: FontWeight.w700,
                        color: win ? AppColors.accent : AppColors.enemyHp,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      '共 ${widget.room['turn']} 回合 · 我方剩余 ${p1['hp']} HP · 对手剩余 ${p2['hp']} HP',
                      style: const TextStyle(color: AppColors.inkSecondary),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: AppSpacing.md),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(AppSpacing.lg),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text('本局实战巩固的手语词卡', style: TextStyle(fontSize: 15, fontWeight: FontWeight.w600)),
                    const SizedBox(height: AppSpacing.sm),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: (signs.isEmpty ? ['火', '保护'] : signs)
                          .map((s) => Chip(label: Text(s), backgroundColor: AppColors.accentSoft))
                          .toList(),
                    ),
                  ],
                ),
              ),
            ),
            const Spacer(),
            FilledButton(
              onPressed: _shared ? null : _shareReport,
              child: Text(_shared ? '已分享至朋友圈' : '分享战报发朋友圈'),
            ),
            const SizedBox(height: AppSpacing.sm),
            OutlinedButton(
              onPressed: () => Navigator.of(context).pop(),
              style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(46)),
              child: const Text('返回对战大厅'),
            ),
          ],
        ),
      ),
    );
  }
}
