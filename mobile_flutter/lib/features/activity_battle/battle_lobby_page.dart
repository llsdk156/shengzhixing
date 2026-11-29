import 'package:flutter/material.dart';

import '../../bridge/unity_bridge_service.dart';
import '../../services/api_ws_client.dart';
import '../../theme/app_theme.dart';
import '../avatar/avatar_customizer_sheet.dart';
import 'battle_arena_page.dart';

/// 活动二对战大厅：自定义 3D 战斗形象 + PVE 人机 / PVP 在线匹配 / 6 位好友房码约战。
class BattleLobbyPage extends StatefulWidget {
  const BattleLobbyPage({super.key});

  @override
  State<BattleLobbyPage> createState() => _BattleLobbyPageState();
}

class _BattleLobbyPageState extends State<BattleLobbyPage> {
  final ApiWsClient _api = ApiWsClient();
  final TextEditingController _joinCodeCtrl = TextEditingController();
  String _difficulty = '进阶切磋';
  bool _busy = false;
  String? _statusMsg;

  Future<void> _startMatch(String mode) async {
    setState(() {
      _busy = true;
      _statusMsg = null;
    });
    try {
      final res = await _api.postJson('/api/activity/battle/create', {
        'user_id': 'demo_user',
        'name': '林清',
        'avatar_glb_url': UnityBridgeService.instance.activeAvatarGlb,
        'mode': mode,
        'difficulty': _difficulty,
      });

      if (mode == 'friend') {
        final room = res['room'] as Map<String, dynamic>;
        setState(() => _statusMsg = '已创建好友房间，6 位房间码：${room['room_code']}（等待好友输入加入）');
        return;
      }
      if (mode == 'pvp' && res['matched'] != true) {
        setState(() => _statusMsg = res['message']?.toString() ?? '已进入全服匹配队列，等待对手加入...');
        return;
      }

      if (!mounted) return;
      Navigator.of(context).push(
        MaterialPageRoute(
          builder: (_) => BattleArenaPage(initialRoom: res['room'] as Map<String, dynamic>),
        ),
      );
    } on ApiException catch (e) {
      setState(() => _statusMsg = e.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _joinFriendRoom() async {
    final code = _joinCodeCtrl.text.trim();
    if (code.length != 6) {
      setState(() => _statusMsg = '请输入完整的 6 位数字房间码');
      return;
    }
    setState(() {
      _busy = true;
      _statusMsg = null;
    });
    try {
      final res = await _api.postJson('/api/activity/battle/join', {
        'room_code': code,
        'user_id': 'friend_user',
        'name': '受邀好友',
        'avatar_glb_url': UnityBridgeService.instance.activeAvatarGlb,
      });
      if (!mounted) return;
      Navigator.of(context).push(
        MaterialPageRoute(
          builder: (_) => BattleArenaPage(initialRoom: res['room'] as Map<String, dynamic>),
        ),
      );
    } on ApiException catch (e) {
      setState(() => _statusMsg = e.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  void dispose() {
    _joinCodeCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('手势回合对战')),
      body: ListView(
        padding: const EdgeInsets.all(AppSpacing.lg),
        children: [
          // 自定义 3D 出战形象
          Card(
            child: ListTile(
              title: const Text('3D 动漫出战形象', style: TextStyle(fontWeight: FontWeight.w600)),
              subtitle: const Text('选择高颜值二次元 VRM 角色参与 100 血纯手势对决'),
              trailing: OutlinedButton(
                onPressed: () => showAvatarCustomizerSheet(context, defaultMode: 'creative_3d'),
                child: const Text('更换形象'),
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          // PVE
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.lg),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('人机对战（PVE）', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
                  const SizedBox(height: 4),
                  const Text('AI 对手回合同步比划手语出招，边打边学攻防手势', style: TextStyle(fontSize: 13, color: AppColors.inkSecondary)),
                  const SizedBox(height: AppSpacing.md),
                  Wrap(
                    spacing: 8,
                    children: ['新手练习', '进阶切磋', '大师对决'].map((d) {
                      return ChoiceChip(
                        label: Text(d),
                        selected: _difficulty == d,
                        onSelected: (_) => setState(() => _difficulty = d),
                      );
                    }).toList(),
                  ),
                  const SizedBox(height: AppSpacing.md),
                  FilledButton(
                    onPressed: _busy ? null : () => _startMatch('pve'),
                    child: const Text('开始人机 3D 对战'),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          // PVP
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.lg),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('全服在线匹配（PVP）', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
                  const SizedBox(height: 4),
                  const Text('实时匹配其他在线手语玩家，100 血公平回合竞技', style: TextStyle(fontSize: 13, color: AppColors.inkSecondary)),
                  const SizedBox(height: AppSpacing.md),
                  OutlinedButton(
                    onPressed: _busy ? null : () => _startMatch('pvp'),
                    style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(44)),
                    child: const Text('加入在线匹配队列'),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          // 好友约战
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.lg),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('好友约战（6 位房间码）', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
                  const SizedBox(height: AppSpacing.md),
                  OutlinedButton(
                    onPressed: _busy ? null : () => _startMatch('friend'),
                    style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(44)),
                    child: const Text('创建好友房间并生成 6 位房码'),
                  ),
                  const SizedBox(height: AppSpacing.md),
                  Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: _joinCodeCtrl,
                          maxLength: 6,
                          keyboardType: TextInputType.number,
                          decoration: const InputDecoration(
                            counterText: '',
                            hintText: '输入好友 6 位房间码',
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      SizedBox(
                        width: 84,
                        child: FilledButton(
                          style: FilledButton.styleFrom(
                            padding: const EdgeInsets.symmetric(horizontal: 10),
                          ),
                          onPressed: _busy ? null : _joinFriendRoom,
                          child: const Text('加入', maxLines: 1),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
          if (_statusMsg != null) ...[
            const SizedBox(height: AppSpacing.md),
            Container(
              padding: const EdgeInsets.all(AppSpacing.md),
              decoration: BoxDecoration(
                color: AppColors.accentSoft,
                borderRadius: BorderRadius.circular(AppRadius.control),
              ),
              child: Text(_statusMsg!, style: const TextStyle(color: AppColors.accentInk, fontSize: 13)),
            ),
          ],
        ],
      ),
    );
  }
}
