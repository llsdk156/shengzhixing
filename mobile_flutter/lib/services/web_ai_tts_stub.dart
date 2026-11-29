/// 非 Web 端 AI 神经语音播报占位接口（移动端由本地回退处理）。
Future<bool> playWebAiTts({
  required String apiBaseUrl,
  required String text,
  String voice = 'zh-CN-XiaoxiaoNeural',
}) async =>
    false;

void stopWebAiTts() {}
