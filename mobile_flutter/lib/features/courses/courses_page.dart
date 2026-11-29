import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../bridge/native_video_player_stub.dart'
    if (dart.library.js_interop) '../../bridge/native_video_player_web.dart';
import '../../bridge/web_embed_frame_stub.dart'
    if (dart.library.js_interop) '../../bridge/web_embed_frame_web.dart';
import '../../services/api_ws_client.dart';
import '../../theme/app_theme.dart';

/// 权威真人实拍教学馆：
/// - 36 节经核验的真实人类讲师出镜高清《国家通用手语》教学视频（复旦大学倪兰、葛玉红、张钟、聋校姬老师、北大手语等）；
/// - 严丝合缝划分为 5 大真实分类（基础入门 / 出行与就医 / 生活与社交 / 理论与职场 / 实战与手语歌），带各分类精确课数；
/// - 默认软件内原生 HTML5 高清直播现实真人视频（支持任意拖拽、0.5x~1.25x 慢放、原生全屏、真人封面），并支持切换 B 站官方内嵌播放器；
/// - 每节视频正下方永久展示权威出处机构、版权声明、原址链接与「前往原出处」直达按钮。
class CoursesPage extends StatefulWidget {
  const CoursesPage({super.key});

  @override
  State<CoursesPage> createState() => _CoursesPageState();
}

class _CoursesPageState extends State<CoursesPage> {
  final ApiWsClient _api = ApiWsClient();

  List<Map<String, dynamic>> _episodes = [];
  List<Map<String, dynamic>> _categories = [
    {'name': '全部', 'count': 0},
    {'name': '基础入门', 'count': 0},
    {'name': '出行与就医', 'count': 0},
    {'name': '生活与社交', 'count': 0},
    {'name': '理论与职场', 'count': 0},
    {'name': '实战与手语歌', 'count': 0},
  ];
  int _selectedEpisodeId = -1;
  String _activeCategory = '全部';
  bool _loading = true;

  // 云端部署/HTTPS 环境默认走 B 站官方高速 HTTPS 直看（免占 1Mbps 服务器带宽，且彻底兼容安卓夸克/小米浏览器）；
  // 本地局域网开发默认走后端原生流（支持 0.5x~1.25x 慢放），两侧随时一键互切。
  static bool get _defaultUseBiliIframe {
    if (ApiWsClient.isStandaloneCloud) return true;
    final b = ApiWsClient.baseUrl.toLowerCase();
    final isLocal = b.contains('127.0.0.1') || b.contains('localhost');
    return !isLocal;
  }

  bool _useBiliIframe = _defaultUseBiliIframe;
  double _playbackRate = 1.0;

  static const List<double> _speedOptions = [0.5, 0.75, 1.0, 1.25];

  @override
  void initState() {
    super.initState();
    _loadCourses();
  }

  Future<void> _loadCourses() async {
    try {
      final res = await _api.getJson('/api/courses');
      final list = (res['episodes'] as List).cast<Map<String, dynamic>>();
      final cats = (res['categories'] as List?)?.cast<Map<String, dynamic>>();
      setState(() {
        _episodes = list;
        if (cats != null && cats.isNotEmpty) {
          _categories = cats;
        }
        if (_selectedEpisodeId < 0 && list.isNotEmpty) {
          _selectedEpisodeId = list.first['id'] as int;
        }
      });
    } catch (_) {
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  List<Map<String, dynamic>> get _filteredEpisodes {
    if (_activeCategory == '全部') return _episodes;
    return _episodes.where((e) {
      final cat = e['category']?.toString().trim() ?? '';
      if (cat.isNotEmpty) return cat == _activeCategory;
      return (e['series_name']?.toString() ?? '').contains(_activeCategory);
    }).toList();
  }

  Map<String, dynamic>? get _currentEpisode {
    for (final ep in _episodes) {
      if (ep['id'] == _selectedEpisodeId) return ep;
    }
    final filtered = _filteredEpisodes;
    if (filtered.isNotEmpty) return filtered.first;
    return _episodes.isNotEmpty ? _episodes.first : null;
  }

  void _selectCategory(String category) {
    setState(() {
      _activeCategory = category;
      final list = _filteredEpisodes;
      if (list.isNotEmpty && !list.any((e) => e['id'] == _selectedEpisodeId)) {
        _selectedEpisodeId = list.first['id'] as int;
      }
    });
  }

  Future<void> _toggleDone(int id) async {
    try {
      await _api.postJson('/api/courses/$id/toggle-complete', {});
      await _loadCourses();
    } catch (_) {}
  }

  Future<void> _openSourceUrl(String url) async {
    final uri = Uri.tryParse(url);
    if (uri == null) return;
    await launchUrl(uri, mode: LaunchMode.externalApplication);
  }

  String _resolveBackendUrl(String pathOrUrl) {
    if (pathOrUrl.startsWith('http://') || pathOrUrl.startsWith('https://')) {
      return pathOrUrl;
    }
    return '${ApiWsClient.baseUrl}$pathOrUrl';
  }

  @override
  Widget build(BuildContext context) {
    final cur = _currentEpisode;
    final filtered = _filteredEpisodes;
    final doneCount = _episodes.where((e) => e['completed'] == true).length;

    return Scaffold(
      appBar: AppBar(title: const Text('教学')),
      body: _loading
          ? const Center(child: Text('加载 36 节真人实拍手语课中...', style: TextStyle(color: AppColors.inkSecondary)))
          : _episodes.isEmpty
              ? Center(
                  child: OutlinedButton(
                    onPressed: _loadCourses,
                    child: const Text('连接后端加载真人教学课'),
                  ),
                )
              : ListView(
                  padding: const EdgeInsets.all(AppSpacing.lg),
                  children: [
                    // 系列总览与学习进度
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(AppSpacing.md),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  const Text(
                                    '《国家通用手语》真人实拍视频课',
                                    style: TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
                                  ),
                                  const SizedBox(height: 4),
                                  Text(
                                    '共 ${_episodes.length} 节真人讲师实拍课 · 5 大场景精准分类 · 软件内直接观看',
                                    style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary),
                                  ),
                                ],
                              ),
                            ),
                            const SizedBox(width: 8),
                            Container(
                              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                              decoration: BoxDecoration(
                                color: AppColors.accentSoft,
                                borderRadius: BorderRadius.circular(AppRadius.pill),
                              ),
                              child: Text(
                                '$doneCount / ${_episodes.length} 课',
                                style: const TextStyle(
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                  color: AppColors.accentInk,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: AppSpacing.md),

                    // 5 大精准分类筛选条（放在播放器正上方，切换分类立即筛选并联动选课）
                    SingleChildScrollView(
                      scrollDirection: Axis.horizontal,
                      child: Row(
                        children: _categories.map((item) {
                          final name = item['name']?.toString() ?? '全部';
                          final count = item['count'] ?? 0;
                          final active = _activeCategory == name;
                          return Padding(
                            padding: const EdgeInsets.only(right: 8),
                            child: ChoiceChip(
                              label: Text('$name ($count)'),
                              selected: active,
                              showCheckmark: false,
                              selectedColor: AppColors.accent,
                              backgroundColor: AppColors.surface,
                              side: BorderSide(color: active ? AppColors.accent : AppColors.border),
                              labelStyle: TextStyle(
                                fontSize: 12,
                                color: active ? Colors.white : AppColors.inkPrimary,
                                fontWeight: active ? FontWeight.w600 : FontWeight.w500,
                              ),
                              onSelected: (_) => _selectCategory(name),
                            ),
                          );
                        }).toList(),
                      ),
                    ),

                    if (cur != null) ...[
                      const SizedBox(height: AppSpacing.md),
                      Card(
                        clipBehavior: Clip.antiAlias,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            // 顶部课名 + 分类标签 + 播放通道切换
                            Padding(
                              padding: const EdgeInsets.fromLTRB(12, 10, 12, 8),
                              child: Row(
                                children: [
                                  Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                                    decoration: BoxDecoration(
                                      color: AppColors.accentSoft,
                                      borderRadius: BorderRadius.circular(6),
                                    ),
                                    child: Text(
                                      cur['category']?.toString() ?? '基础入门',
                                      style: const TextStyle(
                                        fontSize: 11,
                                        fontWeight: FontWeight.w600,
                                        color: AppColors.accentInk,
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 8),
                                  Expanded(
                                    child: Text(
                                      '第 ${cur['episode_num']} 课 · ${cur['title']}',
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w600),
                                    ),
                                  ),
                                  const SizedBox(width: 8),
                                  if (!ApiWsClient.isStandaloneCloud)
                                    InkWell(
                                      onTap: () => setState(() => _useBiliIframe = !_useBiliIframe),
                                      borderRadius: BorderRadius.circular(AppRadius.pill),
                                      child: Container(
                                        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                                        decoration: BoxDecoration(
                                          color: _useBiliIframe ? AppColors.accent : AppColors.surfaceSubtle,
                                          borderRadius: BorderRadius.circular(AppRadius.pill),
                                          border: Border.all(color: AppColors.border),
                                        ),
                                        child: Text(
                                          _useBiliIframe ? '切原生流' : '切B站高速',
                                          style: TextStyle(
                                            fontSize: 11,
                                            fontWeight: FontWeight.w600,
                                            color: _useBiliIframe ? Colors.white : AppColors.inkSecondary,
                                          ),
                                        ),
                                      ),
                                    ),
                                ],
                              ),
                            ),

                            // 16:9 现实真人高清教学视频播放器（默认原生直播 MP4，零黑屏、可拖进度、可全屏）
                            AspectRatio(
                              aspectRatio: 16 / 9,
                              child: _useBiliIframe && kIsWeb
                                  ? buildWebEmbedFrame(
                                      url: cur['embed_url'].toString(),
                                      allowCamera: false,
                                    )
                                  : buildNativeVideoPlayer(
                                      streamUrl: _resolveBackendUrl(
                                        cur['stream_url']?.toString() ?? '/api/courses/${cur['id']}/video-stream',
                                      ),
                                      posterUrl: _resolveBackendUrl(
                                        cur['poster_url']?.toString() ?? '/api/courses/${cur['id']}/poster',
                                      ),
                                      playbackRate: _playbackRate,
                                    ),
                            ),

                            // 慢放倍速控制条（学手语看清手形必备）+ 本节重点手语
                            Container(
                              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                              decoration: const BoxDecoration(
                                color: AppColors.surface,
                                border: Border(bottom: BorderSide(color: AppColors.border)),
                              ),
                              child: Row(
                                children: [
                                  Expanded(
                                    child: Text(
                                      '本节练习：${cur['focus_gloss']}',
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w500),
                                    ),
                                  ),
                                  if (!_useBiliIframe) ...[
                                    const SizedBox(width: 8),
                                    const Text('倍速：', style: TextStyle(fontSize: 11, color: AppColors.inkSecondary)),
                                    ..._speedOptions.map((sp) {
                                      final isSel = (_playbackRate - sp).abs() < 0.01;
                                      return Padding(
                                        padding: const EdgeInsets.only(left: 4),
                                        child: InkWell(
                                          onTap: () => setState(() => _playbackRate = sp),
                                          borderRadius: BorderRadius.circular(6),
                                          child: Container(
                                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                            decoration: BoxDecoration(
                                              color: isSel ? AppColors.accent : AppColors.surfaceSubtle,
                                              borderRadius: BorderRadius.circular(6),
                                            ),
                                            child: Text(
                                              '${sp}x',
                                              style: TextStyle(
                                                fontSize: 11,
                                                fontWeight: FontWeight.w600,
                                                color: isSel ? Colors.white : AppColors.inkSecondary,
                                              ),
                                            ),
                                          ),
                                        ),
                                      );
                                    }),
                                  ],
                                ],
                              ),
                            ),

                            // 视频正下方永久固定出处机构 + 版权声明 + 原址直达按钮
                            Container(
                              color: AppColors.surfaceSubtle,
                              padding: const EdgeInsets.all(AppSpacing.md),
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    '视频出处：${cur['source_institution']}',
                                    style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                                  ),
                                  const SizedBox(height: 3),
                                  Text(
                                    cur['copyright_notice'].toString(),
                                    style: const TextStyle(fontSize: 11, color: AppColors.inkSecondary, height: 1.4),
                                  ),
                                  const SizedBox(height: 6),
                                  Row(
                                    children: [
                                      Expanded(
                                        child: Text(
                                          '原址：${cur['source_url']}',
                                          maxLines: 1,
                                          overflow: TextOverflow.ellipsis,
                                          style: const TextStyle(fontSize: 11, color: AppColors.inkSecondary),
                                        ),
                                      ),
                                      const SizedBox(width: 8),
                                      OutlinedButton(
                                        onPressed: () => _openSourceUrl(cur['source_url'].toString()),
                                        style: OutlinedButton.styleFrom(
                                          minimumSize: const Size(86, 32),
                                          padding: const EdgeInsets.symmetric(horizontal: 10),
                                        ),
                                        child: const Text('前往原出处', style: TextStyle(fontSize: 12)),
                                      ),
                                    ],
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],

                    const SizedBox(height: AppSpacing.md),
                    // 当前分类目录标题
                    Padding(
                      padding: const EdgeInsets.only(left: 2, bottom: 6),
                      child: Text(
                        _activeCategory == '全部'
                            ? '全部真人视频课（共 ${filtered.length} 节）'
                            : '「$_activeCategory」专题真人课（共 ${filtered.length} 节）',
                        style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: AppColors.inkPrimary),
                      ),
                    ),

                    // 课程列表
                    Card(
                      child: Column(
                        children: List.generate(filtered.length, (i) {
                          final ep = filtered[i];
                          final active = ep['id'] == _selectedEpisodeId;
                          final done = ep['completed'] == true;
                          return Column(
                            children: [
                              if (i > 0) const Divider(),
                              ListTile(
                                tileColor: active ? AppColors.accentSoft : Colors.transparent,
                                onTap: () => setState(() => _selectedEpisodeId = ep['id'] as int),
                                title: Text(
                                  '${ep['episode_num']}  ${ep['title']}',
                                  style: TextStyle(
                                    fontSize: 13,
                                    fontWeight: active ? FontWeight.w600 : FontWeight.w500,
                                    color: active ? AppColors.accentInk : AppColors.inkPrimary,
                                  ),
                                ),
                                subtitle: Padding(
                                  padding: const EdgeInsets.only(top: 3),
                                  child: Row(
                                    children: [
                                      Container(
                                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 1),
                                        decoration: BoxDecoration(
                                          color: active ? Colors.white.withValues(alpha: 0.7) : AppColors.surfaceSubtle,
                                          borderRadius: BorderRadius.circular(4),
                                        ),
                                        child: Text(
                                          ep['category']?.toString() ?? '',
                                          style: const TextStyle(fontSize: 10, color: AppColors.inkSecondary),
                                        ),
                                      ),
                                      const SizedBox(width: 6),
                                      Expanded(
                                        child: Text(
                                          '${ep['duration']} · ${ep['instructor']}',
                                          maxLines: 1,
                                          overflow: TextOverflow.ellipsis,
                                          style: const TextStyle(fontSize: 12, color: AppColors.inkSecondary),
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                                trailing: TextButton(
                                  onPressed: () => _toggleDone(ep['id'] as int),
                                  child: Text(done ? '已学完' : '打卡', style: const TextStyle(fontSize: 12)),
                                ),
                              ),
                            ],
                          );
                        }),
                      ),
                    ),
                  ],
                ),
    );
  }
}
