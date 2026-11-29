import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shengzhixing/main.dart';

void main() {
  testWidgets('声之形主界面 4 栏无障碍导航渲染与切换无异常', (WidgetTester tester) async {
    await tester.pumpWidget(const ProviderScope(child: ShengZhiXingApp()));
    await tester.pump();

    expect(find.text('沟通'), findsWidgets);
    expect(find.text('学习'), findsOneWidget);
    expect(find.text('教学'), findsOneWidget);
    expect(find.text('圈子'), findsOneWidget);

    await tester.tap(find.text('学习'));
    await tester.pump();
    expect(find.text('文字转手势'), findsOneWidget);

    await tester.tap(find.text('圈子'));
    await tester.pump();
    expect(find.text('AI 视频手势对话'), findsOneWidget);
    expect(find.text('手势回合对战'), findsOneWidget);
  });
}
