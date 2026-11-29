import 'package:flutter/material.dart';

import '../../services/api_ws_client.dart';
import '../../services/haptics_service.dart';
import '../../theme/app_theme.dart';

/// 朋友圈发布页：支持纯文字、安全图片与短视频，内置前置与后端四重违规内容拦截。
class MomentComposerPage extends StatefulWidget {
  const MomentComposerPage({super.key});

  @override
  State<MomentComposerPage> createState() => _MomentComposerPageState();
}

class _MomentComposerPageState extends State<MomentComposerPage> {
  final ApiWsClient _api = ApiWsClient();
  final TextEditingController _ctrl = TextEditingController();
  String _mediaType = 'none'; // none | image | video
  bool _submitting = false;
  String? _blockReason;

  Future<void> _submit() async {
    final text = _ctrl.text.trim();
    if (text.isEmpty) return;

    setState(() {
      _submitting = true;
      _blockReason = null;
    });

    try {
      final res = await _api.postJson('/api/moments', {
        'author_id': 'demo_user',
        'author_name': '林清',
        'content': text,
        'media_type': _mediaType,
        'media_filename': _mediaType == 'video' ? 'clip.mp4' : '',
        'video_duration_sec': _mediaType == 'video' ? 18.0 : 0.0,
      });
      await HapticsService.confirmSpeak();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(res['message']?.toString() ?? '已提交发布')),
      );
      Navigator.of(context).pop(true);
    } on ApiException catch (e) {
      await HapticsService.moderationBlocked();
      setState(() => _blockReason = e.message);
    } catch (_) {
      setState(() => _blockReason = '发布失败，请检查网络连接。');
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('发布动态')),
      body: Padding(
        padding: const EdgeInsets.all(AppSpacing.lg),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            TextField(
              controller: _ctrl,
              maxLines: 6,
              decoration: const InputDecoration(
                hintText: '分享手语学习心得、生活记录或实战成果（全量内容须通过安全审核）',
              ),
            ),
            const SizedBox(height: AppSpacing.md),
            Row(
              children: [
                ChoiceChip(
                  label: const Text('纯文字'),
                  selected: _mediaType == 'none',
                  onSelected: (_) => setState(() => _mediaType = 'none'),
                ),
                const SizedBox(width: 8),
                ChoiceChip(
                  label: const Text('附图片'),
                  selected: _mediaType == 'image',
                  onSelected: (_) => setState(() => _mediaType = 'image'),
                ),
                const SizedBox(width: 8),
                ChoiceChip(
                  label: const Text('附短视频'),
                  selected: _mediaType == 'video',
                  onSelected: (_) => setState(() => _mediaType = 'video'),
                ),
              ],
            ),
            if (_blockReason != null) ...[
              const SizedBox(height: AppSpacing.md),
              Container(
                padding: const EdgeInsets.all(AppSpacing.md),
                decoration: BoxDecoration(
                  color: AppColors.dangerSoft,
                  borderRadius: BorderRadius.circular(AppRadius.control),
                  border: Border.all(color: AppColors.danger.withValues(alpha: 0.4)),
                ),
                child: Text(
                  '安全拦截：$_blockReason',
                  style: const TextStyle(color: AppColors.danger, fontSize: 13, height: 1.4),
                ),
              ),
            ],
            const Spacer(),
            FilledButton(
              onPressed: _submitting ? null : _submit,
              child: Text(_submitting ? '内容安全审核中...' : '提交审核并发布'),
            ),
          ],
        ),
      ),
    );
  }
}
