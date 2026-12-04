import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';

import 'standalone_cloud_engine.dart';

/// 与 FastAPI 后端通信的统一 HTTP / WebSocket 客户端。
/// 支持 Android/iOS 真机（`--dart-define=API_HOST=http://局域网IP:8000`）、Web 实机联调，
/// 以及在 Qoder Sites 等纯静态 HTTPS 公网托管环境自动切换为纯前端独立云端引擎（零外部后端依赖）。
class ApiWsClient {
  static const String _envHost = String.fromEnvironment('API_HOST', defaultValue: '');

  static bool get isStandaloneCloud {
    if (_envHost.isNotEmpty) return false;
    if (!kIsWeb) return false;
    if (Uri.base.queryParameters['standalone'] == '1') return true;
    final host = Uri.base.host.toLowerCase();
    // 仅在纯静态托管平台（无 Python 后端）启用离线独立引擎；公网 ECS IP / 自有域名一律直连真实 FastAPI 后端！
    if (host.endsWith('.qoder.site') ||
        host.endsWith('.qoder.zone') ||
        host.endsWith('.qoder.website') ||
        host.endsWith('.github.io') ||
        host.endsWith('.netlify.app') ||
        host.endsWith('.vercel.app')) {
      return true;
    }
    return false;
  }

  static String get baseUrl {
    if (_envHost.isNotEmpty) return _envHost;
    if (isStandaloneCloud) return '';
    if (kIsWeb) {
      // 本地开发静服 (:8080) 直连本地 FastAPI (:8000)；线上 Nginx 同源反代 (:8088 / :8443 / :80 / :443) 直接走同源 origin（零跨域、自动兼容 HTTPS/WSS）！
      if (Uri.base.port == 8080) {
        final host = Uri.base.host.isNotEmpty ? Uri.base.host : '127.0.0.1';
        return 'http://$host:8000';
      }
      return Uri.base.origin;
    }
    return 'http://127.0.0.1:8000';
  }

  static String get wsBaseUrl {
    final base = baseUrl;
    if (base.startsWith('https://')) {
      return base.replaceFirst('https://', 'wss://');
    }
    return base.replaceFirst('http://', 'ws://');
  }

  final http.Client _http = http.Client();

  Future<Map<String, dynamic>> postJson(
    String path,
    Map<String, dynamic> body, {
    Duration timeout = const Duration(seconds: 15),
  }) async {
    if (isStandaloneCloud) {
      return StandaloneCloudEngine.instance.handlePost(path, body);
    }
    try {
      final resp = await _http
          .post(
            Uri.parse('$baseUrl$path'),
            headers: {'Content-Type': 'application/json; charset=utf-8'},
            body: jsonEncode(body),
          )
          .timeout(timeout);
      final decoded = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
      if (resp.statusCode >= 400) {
        throw ApiException(resp.statusCode, _extractDetail(decoded));
      }
      return decoded;
    } on ApiException {
      rethrow;
    } catch (_) {
      if (kIsWeb) {
        return StandaloneCloudEngine.instance.handlePost(path, body);
      }
      rethrow;
    }
  }

  Future<Map<String, dynamic>> getJson(
    String path, {
    Duration timeout = const Duration(seconds: 15),
  }) async {
    if (isStandaloneCloud) {
      return StandaloneCloudEngine.instance.handleGet(path);
    }
    try {
      final resp = await _http.get(Uri.parse('$baseUrl$path')).timeout(timeout);
      final decoded = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
      if (resp.statusCode >= 400) {
        throw ApiException(resp.statusCode, _extractDetail(decoded));
      }
      return decoded;
    } on ApiException {
      rethrow;
    } catch (_) {
      if (kIsWeb) {
        return StandaloneCloudEngine.instance.handleGet(path);
      }
      rethrow;
    }
  }

  Future<Map<String, dynamic>> uploadPhotoAvatar({
    required Uint8List photoBytes,
    required String fileName,
    required String userId,
    required String displayName,
    String mode = 'human_avaturn',
  }) async {
    if (isStandaloneCloud) {
      return StandaloneCloudEngine.instance.handlePost('/api/avatars/upload', {
        'user_id': userId,
        'display_name': displayName,
        'mode': mode,
      });
    }
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/api/avatars/upload'))
      ..fields['user_id'] = userId
      ..fields['display_name'] = displayName
      ..fields['mode'] = mode
      ..files.add(http.MultipartFile.fromBytes('photo', photoBytes, filename: fileName));

    final streamed = await req.send();
    final bytes = await streamed.stream.toBytes();
    final decoded = jsonDecode(utf8.decode(bytes)) as Map<String, dynamic>;
    if (streamed.statusCode >= 400) {
      throw ApiException(streamed.statusCode, _extractDetail(decoded));
    }
    return decoded;
  }

  Future<Map<String, dynamic>> uploadMultipartFile({
    required String path,
    required String fieldName,
    required Uint8List fileBytes,
    required String fileName,
    Map<String, String>? fields,
    Duration timeout = const Duration(seconds: 45),
  }) async {
    if (isStandaloneCloud) {
      return StandaloneCloudEngine.instance.handlePost(path, fields ?? const {});
    }
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl$path'));
    if (fields != null) {
      req.fields.addAll(fields);
    }
    req.files.add(http.MultipartFile.fromBytes(fieldName, fileBytes, filename: fileName));

    final streamed = await req.send().timeout(timeout);
    final bytes = await streamed.stream.toBytes().timeout(timeout);
    final decoded = jsonDecode(utf8.decode(bytes)) as Map<String, dynamic>;
    if (streamed.statusCode >= 400) {
      throw ApiException(streamed.statusCode, _extractDetail(decoded));
    }
    return decoded;
  }

  WebSocketChannel? connectLiveDuplex() {
    if (isStandaloneCloud) return null;
    return WebSocketChannel.connect(Uri.parse('$wsBaseUrl/ws/live-duplex'));
  }

  WebSocketChannel? connectBattleRoom(String roomId) {
    if (isStandaloneCloud) return null;
    return WebSocketChannel.connect(Uri.parse('$wsBaseUrl/ws/battle/$roomId'));
  }

  static String _extractDetail(Map<String, dynamic> decoded) {
    final detail = decoded['detail'];
    if (detail is String) return detail;
    if (detail is Map && detail['reason'] != null) return detail['reason'].toString();
    return '请求失败，请检查网络或服务状态';
  }
}

class ApiException implements Exception {
  final int statusCode;
  final String message;
  ApiException(this.statusCode, this.message);

  @override
  String toString() => message;
}
