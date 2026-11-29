"""声之形 · 阿里云 ECS 单进程双端口零干扰服务器（8088 HTTP + 8443 HTTPS）。
无需安装或修改系统 Nginx，绝不触碰同机 80 端口已有项目（例如原有 uvicorn 服务）：
- 同源同时承载 FastAPI (/api/*, /ws/*) + Flutter Web 静态前端 (/)
- 自动开启 GZip 压缩（适配 1Mbps 带宽）与精准缓存策略（.html/.js 禁止陈旧缓存，静态大资产 7 天缓存）
- 单进程共享模型内存，配合 systemd MemoryMax=1800M 严格保护 2核4G 服务器上的原有业务。
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import signal
import sys
import uvicorn
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles


APP_ROOT = pathlib.Path(os.environ.get("SZX_APP_ROOT", "/opt/shengzhixing")).resolve()
BACKEND_DIR = APP_ROOT / "backend"
WEB_DIR = APP_ROOT / "web"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.models.database import init_db  # noqa: E402

init_db()

# 适配 1Mbps 公网带宽：开启 GZip 压缩（3MB main.dart.js 压缩至 ~870KB）
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)


class _CacheControlASGI:
    """纯 ASGI 缓存头中间件：零响应体缓冲，完美兼容 MP4 Range 流媒体与 WebSocket。"""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.asgi_app(scope, receive, send)
            return

        path = (scope.get("path") or "").lower()
        cc_value: bytes | None = None
        if path == "/" or path.endswith((".html", ".js")):
            cc_value = b"no-store, no-cache, must-revalidate"
        elif path.endswith((".wasm", ".png", ".jpg", ".jpeg", ".svg", ".ttf", ".otf", ".woff2", ".vrm", ".glb", ".task")):
            cc_value = b"public, max-age=604800"

        if cc_value is None:
            await self.asgi_app(scope, receive, send)
            return

        async def send_with_cache(message):
            if message.get("type") == "http.response.start":
                headers = [
                    (k, v) for (k, v) in message.get("headers", [])
                    if k.lower() != b"cache-control"
                ]
                headers.append((b"cache-control", cc_value))
                message = {**message, "headers": headers}
            await send(message)

        await self.asgi_app(scope, receive, send_with_cache)


app.add_middleware(_CacheControlASGI)


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="szx_web_static")


class _NoSignalServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        return


async def _serve_dual() -> None:
    http_port = int(os.environ.get("SZX_HTTP_PORT", "8088"))
    https_port = int(os.environ.get("SZX_HTTPS_PORT", "8443"))
    ssl_cert = os.environ.get("SZX_SSL_CERT", "/etc/ssl/shengzhixing/server.crt")
    ssl_key = os.environ.get("SZX_SSL_KEY", "/etc/ssl/shengzhixing/server.key")
    host = os.environ.get("SZX_HOST", "0.0.0.0")

    servers: list[uvicorn.Server] = [
        _NoSignalServer(
            uvicorn.Config(
                app,
                host=host,
                port=http_port,
                log_level="warning",
                proxy_headers=True,
                forwarded_allow_ips="*",
            )
        )
    ]

    if os.path.isfile(ssl_cert) and os.path.isfile(ssl_key):
        servers.append(
            _NoSignalServer(
                uvicorn.Config(
                    app,
                    host=host,
                    port=https_port,
                    ssl_certfile=ssl_cert,
                    ssl_keyfile=ssl_key,
                    log_level="warning",
                    proxy_headers=True,
                    forwarded_allow_ips="*",
                )
            )
        )
        print(f"[ShengZhiXing-ECS] Serving HTTP :{http_port} + HTTPS :{https_port} (root={APP_ROOT})", flush=True)
    else:
        print(f"[ShengZhiXing-ECS] Serving HTTP :{http_port} only (SSL cert not found at {ssl_cert})", flush=True)

    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        for srv in servers:
            srv.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except (NotImplementedError, RuntimeError):
            pass

    await asyncio.gather(*(srv.serve() for srv in servers))


if __name__ == "__main__":
    asyncio.run(_serve_dual())
