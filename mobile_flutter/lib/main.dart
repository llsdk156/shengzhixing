import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'features/courses/courses_page.dart';
import 'features/learn/learn_lab_page.dart';
import 'features/live_comm/live_comm_page.dart';
import 'features/moments/moments_feed_page.dart';
import 'theme/app_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const ProviderScope(child: ShengZhiXingApp()));
}

class ShengZhiXingApp extends StatelessWidget {
  const ShengZhiXingApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: '声之形',
      debugShowCheckedModeBanner: false,
      theme: buildShengZhiXingTheme(),
      builder: (context, child) {
        return LayoutBuilder(
          builder: (context, constraints) {
            if (constraints.maxWidth <= 480) {
              return child ?? const SizedBox.shrink();
            }
            // 宽屏桌面浏览器下优雅居中为标准手机比例壳体，手机真机全屏满铺
            return ColoredBox(
              color: const Color(0xFFE7E4DC),
              child: Center(
                child: Container(
                  width: 412,
                  height: constraints.maxHeight.clamp(680.0, 890.0),
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(28),
                    border: Border.all(color: AppColors.borderStrong, width: 1.5),
                    boxShadow: [
                      BoxShadow(
                        color: Colors.black.withValues(alpha: 0.08),
                        blurRadius: 28,
                        offset: const Offset(0, 10),
                      ),
                    ],
                  ),
                  clipBehavior: Clip.antiAlias,
                  child: child,
                ),
              ),
            );
          },
        );
      },
      home: const MainShell(),
    );
  }
}

class MainShell extends StatefulWidget {
  const MainShell({super.key});

  @override
  State<MainShell> createState() => _MainShellState();
}

class _MainShellState extends State<MainShell> {
  int _index = 0;
  final Set<int> _mountedTabs = {0};

  static const _tabs = ['沟通', '学习', '教学', '圈子'];

  Widget _buildTabPage(int idx) {
    switch (idx) {
      case 0:
        return const LiveCommPage();
      case 1:
        return const LearnLabPage();
      case 2:
        return const CoursesPage();
      case 3:
      default:
        return const MomentsFeedPage();
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: IndexedStack(
        index: _index,
        children: List.generate(
          _tabs.length,
          (i) => _mountedTabs.contains(i) ? _buildTabPage(i) : const SizedBox.shrink(),
        ),
      ),
      bottomNavigationBar: Container(
        decoration: const BoxDecoration(
          color: AppColors.surface,
          border: Border(top: BorderSide(color: AppColors.border)),
        ),
        child: SafeArea(
          top: false,
          child: Row(
            children: List.generate(_tabs.length, (i) {
              final active = i == _index;
              return Expanded(
                child: InkWell(
                  onTap: () => setState(() {
                    _mountedTabs.add(i);
                    _index = i;
                  }),
                  child: Container(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    decoration: BoxDecoration(
                      border: Border(
                        top: BorderSide(
                          color: active ? AppColors.accent : Colors.transparent,
                          width: 2,
                        ),
                      ),
                    ),
                    child: Text(
                      _tabs[i],
                      textAlign: TextAlign.center,
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: active ? FontWeight.w600 : FontWeight.w500,
                        color: active ? AppColors.accent : AppColors.inkSecondary,
                      ),
                    ),
                  ),
                ),
              );
            }),
          ),
        ),
      ),
    );
  }
}
