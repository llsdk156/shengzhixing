import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../../bridge/unity_bridge_service.dart';
import '../../bridge/web_embed_frame_stub.dart'
    if (dart.library.js_interop) '../../bridge/web_embed_frame_web.dart';
import '../../services/api_ws_client.dart';
import '../../services/haptics_service.dart';
import '../../theme/app_theme.dart';

/// 全局照片自定义 3D 人物形象管理底部弹窗：
/// 支持上传正面照（Avaturn 真人写实 .glb，绑定 30 指骨 + 52 ARKit 表情）或创意图（活动二混元 3D 战斗形象）。
Future<void> showAvatarCustomizerSheet(
  BuildContext context, {
  String defaultMode = 'human_avaturn',
  void Function(Map<String, dynamic> avatar)? onAvatarReady,
}) async {
  setWebIframesInteractive(false);
  try {
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: AppColors.canvas,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (ctx) => _AvatarCustomizerBody(
        defaultMode: defaultMode,
        onAvatarReady: onAvatarReady,
      ),
    );
  } finally {
    setWebIframesInteractive(true);
  }
}

class _AvatarCustomizerBody extends StatefulWidget {
  final String defaultMode;
  final void Function(Map<String, dynamic> avatar)? onAvatarReady;

  const _AvatarCustomizerBody({
    required this.defaultMode,
    this.onAvatarReady,
  });

  @override
  State<_AvatarCustomizerBody> createState() => _AvatarCustomizerBodyState();
}

class _AvatarCustomizerBodyState extends State<_AvatarCustomizerBody> {
  final ApiWsClient _api = ApiWsClient();
  final ImagePicker _picker = ImagePicker();
  final TextEditingController _nameCtrl = TextEditingController(text: '我的专属形象');

  late String _mode;
  bool _uploading = false;
  String? _errorMsg;
  String? _successMsg;

  @override
  void initState() {
    super.initState();
    _mode = widget.defaultMode;
  }

  @override
  void dispose() {
    _nameCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickAndUpload(ImageSource source) async {
    final picked = await _picker.pickImage(source: source, maxWidth: 1280, imageQuality: 88);
    if (picked == null) return;

    setState(() {
      _uploading = true;
      _errorMsg = null;
      _successMsg = null;
    });

    try {
      final photoBytes = await picked.readAsBytes();
      final res = await _api.uploadPhotoAvatar(
        photoBytes: photoBytes,
        fileName: picked.name.isNotEmpty ? picked.name : 'avatar.jpg',
        userId: 'demo_user',
        displayName: _nameCtrl.text.trim().isEmpty ? '我的专属形象' : _nameCtrl.text.trim(),
        mode: _mode,
      );
      final glbUrl = res['glb_url']?.toString() ?? '/assets/avatars/preset_linmo_avaturn.glb';
      UnityBridgeService.instance.loadAvatarGlb(
        slot: _mode == 'creative_3d' ? 'battle_player' : 'signer',
        glbUrl: glbUrl,
        avatarType: _mode,
      );
      await HapticsService.confirmSpeak();
      setState(() {
        _successMsg = '照片已通过安全审核，3D 写实骨骼形象已同步至全应用。';
      });
      widget.onAvatarReady?.call(res);
    } on ApiException catch (e) {
      await HapticsService.moderationBlocked();
      setState(() => _errorMsg = e.message);
    } catch (_) {
      setState(() => _errorMsg = '上传失败，请确认后端服务已启动并检查网络连接。');
    } finally {
      if (mounted) setState(() => _uploading = false);
    }
  }

  void _selectPreset(String name, String glbUrl) {
    UnityBridgeService.instance.loadAvatarGlb(slot: 'signer', glbUrl: glbUrl, avatarType: 'preset');
    UnityBridgeService.instance.loadAvatarGlb(slot: 'battle_player', glbUrl: glbUrl, avatarType: 'preset');
    HapticsService.newHearingCaption();
    setState(() => _successMsg = '已切换写实 3D 底座：$name');
  }

  @override
  Widget build(BuildContext context) {
    return SafeArea(
      child: Padding(
        padding: EdgeInsets.fromLTRB(
          AppSpacing.lg,
          AppSpacing.lg,
          AppSpacing.lg,
          MediaQuery.of(context).viewInsets.bottom + AppSpacing.lg,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                const Text(
                  '自定义 3D 人物形象',
                  style: TextStyle(fontSize: 17, fontWeight: FontWeight.w600),
                ),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('完成'),
                ),
              ],
            ),
            const Text(
              '上传照片将先经安全审核，再绑定至 30 节独立手指骨骼标准底座，确保手语精准不变形。',
              style: TextStyle(fontSize: 13, color: AppColors.inkSecondary, height: 1.4),
            ),
            const SizedBox(height: AppSpacing.md),
            Row(
              children: [
                Expanded(
                  child: _ModeOption(
                    label: '真人写实手语形象',
                    subtitle: 'Avaturn 3D · 全应用通用',
                    selected: _mode == 'human_avaturn',
                    onTap: () => setState(() => _mode = 'human_avaturn'),
                  ),
                ),
                const SizedBox(width: AppSpacing.sm),
                Expanded(
                  child: _ModeOption(
                    label: '任意创意战斗形象',
                    subtitle: '混元 3D · 活动二专属',
                    selected: _mode == 'creative_3d',
                    onTap: () => setState(() => _mode = 'creative_3d'),
                  ),
                ),
              ],
            ),
            const SizedBox(height: AppSpacing.md),
            TextField(
              controller: _nameCtrl,
              decoration: const InputDecoration(labelText: '形象名称'),
            ),
            const SizedBox(height: AppSpacing.md),
            if (_errorMsg != null) ...[
              Container(
                padding: const EdgeInsets.all(AppSpacing.md),
                decoration: BoxDecoration(
                  color: AppColors.dangerSoft,
                  borderRadius: BorderRadius.circular(AppRadius.control),
                  border: Border.all(color: AppColors.danger.withValues(alpha: 0.35)),
                ),
                child: Text(_errorMsg!, style: const TextStyle(color: AppColors.danger, fontSize: 13)),
              ),
              const SizedBox(height: AppSpacing.md),
            ],
            if (_successMsg != null) ...[
              Container(
                padding: const EdgeInsets.all(AppSpacing.md),
                decoration: BoxDecoration(
                  color: AppColors.accentSoft,
                  borderRadius: BorderRadius.circular(AppRadius.control),
                ),
                child: Text(_successMsg!, style: const TextStyle(color: AppColors.accentInk, fontSize: 13)),
              ),
              const SizedBox(height: AppSpacing.md),
            ],
            Row(
              children: [
                Expanded(
                  child: FilledButton(
                    onPressed: _uploading ? null : () => _pickAndUpload(ImageSource.gallery),
                    child: Text(_uploading ? '安全审核与建模中...' : '从相册选择照片'),
                  ),
                ),
                const SizedBox(width: AppSpacing.sm),
                OutlinedButton(
                  onPressed: _uploading ? null : () => _pickAndUpload(ImageSource.camera),
                  style: OutlinedButton.styleFrom(minimumSize: const Size(92, 48)),
                  child: const Text('拍照'),
                ),
              ],
            ),
            const SizedBox(height: AppSpacing.lg),
            const Text('活动二游戏 · 3D 二次元动漫对战形象', style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: AppColors.inkPrimary)),
            const SizedBox(height: 4),
            const Text(
              '沟通、学习与活动一纯手语对话已全面采用「100% 原创 2D AI 真人手语主播（林清）」；以下动漫 VRM 形象仅用于活动二 3D 手势切磋游戏。',
              style: TextStyle(fontSize: 11, color: AppColors.inkSecondary, height: 1.4),
            ),
            const SizedBox(height: AppSpacing.sm),
            Row(
              children: [
                Expanded(
                  child: FilledButton.tonal(
                    style: FilledButton.styleFrom(padding: const EdgeInsets.symmetric(horizontal: 6)),
                    onPressed: () => _selectPreset('林清（新国风动漫）', './models/linqing.vrm'),
                    child: const Text('林清 · 动漫', maxLines: 1),
                  ),
                ),
                const SizedBox(width: 6),
                Expanded(
                  child: OutlinedButton(
                    style: OutlinedButton.styleFrom(padding: const EdgeInsets.symmetric(horizontal: 6)),
                    onPressed: () => _selectPreset('苏晴（黑发都市）', './models/suqing.vrm'),
                    child: const Text('苏晴 · 黑发', maxLines: 1),
                  ),
                ),
                const SizedBox(width: 6),
                Expanded(
                  child: OutlinedButton(
                    style: OutlinedButton.styleFrom(padding: const EdgeInsets.symmetric(horizontal: 6)),
                    onPressed: () => _selectPreset('顾言（二次元青年）', './models/guyan.vrm'),
                    child: const Text('顾言 · 动漫', maxLines: 1),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _ModeOption extends StatelessWidget {
  final String label;
  final String subtitle;
  final bool selected;
  final VoidCallback onTap;

  const _ModeOption({
    required this.label,
    required this.subtitle,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(AppRadius.control),
      child: Container(
        padding: const EdgeInsets.all(10),
        decoration: BoxDecoration(
          color: selected ? AppColors.accentSoft : AppColors.surface,
          borderRadius: BorderRadius.circular(AppRadius.control),
          border: Border.all(color: selected ? AppColors.accent : AppColors.border),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              label,
              style: TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.w600,
                color: selected ? AppColors.accentInk : AppColors.inkPrimary,
              ),
            ),
            const SizedBox(height: 2),
            Text(subtitle, style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary)),
          ],
        ),
      ),
    );
  }
}
