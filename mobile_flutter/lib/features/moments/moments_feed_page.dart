import 'package:flutter/material.dart';

import '../../services/api_ws_client.dart';
import '../../theme/app_theme.dart';
import '../activity_battle/battle_lobby_page.dart';
import '../activity_dialogue/dialogue_live_page.dart';
import 'moment_composer_page.dart';

/// 朋友圈与双活动入口主页：
/// 顶部展示活动一（AI 直播纯手语对话颁证）与活动二（100 血 3D 手势回合对战），
/// 下方为全量审核通过的社区动态流，支持点赞、举报与拉黑治理。
class MomentsFeedPage extends StatefulWidget {
  const MomentsFeedPage({super.key});

  @override
  State<MomentsFeedPage> createState() => _MomentsFeedPageState();
}

class _MomentsFeedPageState extends State<MomentsFeedPage> {
  final ApiWsClient _api = ApiWsClient();
  List<Map<String, dynamic>> _posts = [];
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _loadFeed();
  }

  Future<void> _loadFeed() async {
    try {
      final res = await _api.getJson('/api/moments?viewer_id=demo_user');
      setState(() => _posts = (res['posts'] as List).cast<Map<String, dynamic>>());
    } catch (_) {
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _like(int id) async {
    try {
      await _api.postJson('/api/moments/$id/like', {});
      await _loadFeed();
    } catch (_) {}
  }

  Future<void> _report(int id) async {
    try {
      await _api.postJson('/api/moments/$id/report', {});
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('已收到举报，动态已进入内容安全复核队列')),
        );
      }
    } catch (_) {}
  }

  Future<void> _block(String authorId, String authorName) async {
    try {
      await _api.postJson('/api/moments/block', {'user_id': 'demo_user', 'blocked_user_id': authorId});
      await _loadFeed();
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('已拉黑 $authorName，不再展示其动态')),
        );
      }
    } catch (_) {}
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('圈子'),
        actions: [
          TextButton(
            onPressed: () async {
              final created = await Navigator.of(context).push<bool>(
                MaterialPageRoute(builder: (_) => const MomentComposerPage()),
              );
              if (created == true) _loadFeed();
            },
            child: const Text('发布', style: TextStyle(color: AppColors.accent, fontWeight: FontWeight.w600)),
          ),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: _loadFeed,
        child: ListView(
          padding: const EdgeInsets.all(AppSpacing.lg),
          children: [
            // 双活动克制入口
            Row(
              children: [
                Expanded(
                  child: _ActivityCard(
                    tag: '活动一',
                    title: 'AI 视频手势对话',
                    subtitle: '纯手语实战评分领奖状',
                    onTap: () async {
                      await Navigator.of(context).push(
                        MaterialPageRoute(builder: (_) => const DialogueLivePage()),
                      );
                      _loadFeed();
                    },
                  ),
                ),
                const SizedBox(width: AppSpacing.md),
                Expanded(
                  child: _ActivityCard(
                    tag: '活动二',
                    title: '手势回合对战',
                    subtitle: '100 血 3D 实时竞技',
                    onTap: () async {
                      await Navigator.of(context).push(
                        MaterialPageRoute(builder: (_) => const BattleLobbyPage()),
                      );
                      _loadFeed();
                    },
                  ),
                ),
              ],
            ),
            const SizedBox(height: AppSpacing.lg),
            if (_loading)
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 32),
                child: Center(child: Text('加载社区动态中...', style: TextStyle(color: AppColors.inkSecondary))),
              )
            else if (_posts.isEmpty)
              const Card(
                child: Padding(
                  padding: EdgeInsets.all(24),
                  child: Text('暂时没有动态，点击右上角发布你的第一条手语分享。', style: TextStyle(color: AppColors.inkSecondary)),
                ),
              )
            else
              ..._posts.map((p) {
                final reviewing = p['moderation_status'] == 'reviewing_private';
                return Padding(
                  padding: const EdgeInsets.only(bottom: AppSpacing.md),
                  child: Card(
                    child: Padding(
                      padding: const EdgeInsets.all(AppSpacing.lg),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            children: [
                              Text(p['author_name'].toString(), style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600)),
                              Row(
                                children: [
                                  if (reviewing)
                                    Container(
                                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                                      margin: const EdgeInsets.only(right: 8),
                                      decoration: BoxDecoration(
                                        color: AppColors.warningSoft,
                                        borderRadius: BorderRadius.circular(AppRadius.pill),
                                      ),
                                      child: const Text('安全审核中(仅自己可见)', style: TextStyle(fontSize: 12, color: AppColors.warning)),
                                    ),
                                  PopupMenuButton<String>(
                                    onSelected: (v) {
                                      if (v == 'report') _report(p['id'] as int);
                                      if (v == 'block') _block(p['author_id'].toString(), p['author_name'].toString());
                                    },
                                    itemBuilder: (_) => const [
                                      PopupMenuItem(value: 'report', child: Text('举报违规内容')),
                                      PopupMenuItem(value: 'block', child: Text('拉黑此用户')),
                                    ],
                                    child: const Text('更多', style: TextStyle(fontSize: 13, color: AppColors.inkSecondary)),
                                  ),
                                ],
                              ),
                            ],
                          ),
                          const SizedBox(height: AppSpacing.sm),
                          Text(p['content'].toString(), style: const TextStyle(fontSize: 14, height: 1.5)),
                          if (p['media_type'] == 'certificate') ...[
                            const SizedBox(height: AppSpacing.md),
                            Container(
                              width: double.infinity,
                              padding: const EdgeInsets.all(14),
                              decoration: BoxDecoration(
                                color: const Color(0xFFF9F6EE),
                                borderRadius: BorderRadius.circular(AppRadius.control),
                                border: Border.all(color: const Color(0xFFCBB17A)),
                              ),
                              child: const Text(
                                '声之形 · AI 纯手语实战电子奖状（官方认证）',
                                textAlign: TextAlign.center,
                                style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                              ),
                            ),
                          ],
                          const SizedBox(height: AppSpacing.md),
                          const Divider(),
                          const SizedBox(height: AppSpacing.sm),
                          Row(
                            children: [
                              InkWell(
                                onTap: () => _like(p['id'] as int),
                                child: Text(
                                  '赞 (${p['likes_count']})',
                                  style: const TextStyle(fontSize: 13, color: AppColors.inkSecondary),
                                ),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ),
                );
              }),
          ],
        ),
      ),
    );
  }
}

class _ActivityCard extends StatelessWidget {
  final String tag;
  final String title;
  final String subtitle;
  final VoidCallback onTap;

  const _ActivityCard({
    required this.tag,
    required this.title,
    required this.subtitle,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(AppRadius.card),
      child: Card(
        child: Padding(
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(tag, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: AppColors.accent)),
              const SizedBox(height: 6),
              Text(title, style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600)),
              const SizedBox(height: 4),
              Text(subtitle, style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary)),
            ],
          ),
        ),
      ),
    );
  }
}
