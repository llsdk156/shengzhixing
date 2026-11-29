"""声之形 · 阿里云 ECS 单进程双端口零干扰服务器（8088 HTTP + 8443 HTTPS）。
无需安装或修改系统 Nginx，绝不触碰同机 80 端口已有项目（例如原有 uvicorn 服务）：
- 同源同时承载 FastAPI (/api/*, /ws/*) + Flutter Web 静态前端 (/)
- 优先直出预压缩 .br (Brotli) / .gz 静态大资产（零运行时 CPU 压缩损耗，1Mbps 带宽提速 3~5 倍！）
- 智能缓存策略：.html/.js 使用 no-cache (配合 ETag 零字节 304 秒开且永不陈旧)，.wasm/.ttf/.vrm/.task 7 天强缓存
- 单进程共享模型内存，配合 systemd MemoryMax=1800M 严格保护 2核4G 服务器上的原有业务。
"""

from __future__ import annotations

import asyncio
import mimetypes
import os
import pathlib
import signal
import sys
import uvicorn
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles


APP_ROOT = pathlib.Path(os.environ.get("SZX_APP_ROOT", "/opt/shengzhixing")).resolve()
BACKEND_DIR = APP_ROOT / "backend"
WEB_DIR = APP_ROOT / "web"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.models.database import init_db  # noqa: E402

init_db()

# 兜底实时 GZip（供动态 JSON 与未预压缩文件使用）
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)

_IMMUTABLE_EXTS = (
    ".wasm", ".ttf", ".otf", ".woff2", ".png", ".jpg", ".jpeg",
    ".svg", ".vrm", ".glb", ".task", ".mjs",
)


class _PrecompressedAndCacheASGI:
    """纯 ASGI 预压缩直出 + 精准缓存中间件：
    1. 若请求静态文件且磁盘存在同名 .br (客户端支持 br) 或 .gz (客户端支持 gzip)，直接返回预压缩文件（零缓冲、支持 304 ETag）
    2. .html / .js 设置 no-cache（每次发版自动失效，未变动时返回 0 字节 304 秒开！）
    3. .wasm / .ttf / .vrm / .task 等大资产设置 7 天强缓存，避免 1Mbps 重复下载
    """

    def __init__(self, asgi_app, web_root: pathlib.Path):
        self.asgi_app = asgi_app
        self.web_root = web_root.resolve()

    def _cache_header_for(self, path_lower: str) -> bytes | None:
        if path_lower == "/" or path_lower.endswith((".html", ".js")):
            return b"no-cache, must-revalidate"
        if path_lower.startswith((
            "/api/digital-human/poster.png",
            "/api/digital-human/idle.mp4",
            "/api/digital-human/fast/",
            "/api/digital-human/clip/",
        )):
            return b"public, max-age=604800"
        if path_lower.endswith(_IMMUTABLE_EXTS):
            return b"public, max-age=604800"
        return None

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.asgi_app(scope, receive, send)
            return

        method = (scope.get("method") or "GET").upper()
        raw_path = scope.get("path") or "/"
        path_lower = raw_path.lower()

        # 仅对非 /api /ws 的静态 GET/HEAD 请求尝试预压缩直出
        if (
            method in ("GET", "HEAD")
            and not path_lower.startswith(("/api/", "/ws/"))
            and self.web_root.is_dir()
        ):
            rel = raw_path.lstrip("/")
            if rel and ".." not in rel:
                orig = (self.web_root / rel).resolve()
                if str(orig).startswith(str(self.web_root)) and orig.is_file():
                    req_headers = {k.lower(): v for k, v in scope.get("headers", [])}
                    ae = req_headers.get(b"accept-encoding", b"").decode("latin1").lower()
                    enc = None
                    encoded_file: pathlib.Path | None = None
                    if "br" in ae:
                        cand = pathlib.Path(str(orig) + ".br")
                        if cand.is_file():
                            enc = "br"
                            encoded_file = cand
                    if encoded_file is None and "gzip" in ae:
                        cand = pathlib.Path(str(orig) + ".gz")
                        if cand.is_file():
                            enc = "gzip"
                            encoded_file = cand

                    if encoded_file is not None and enc is not None:
                        ctype, _ = mimetypes.guess_type(str(orig))
                        if orig.suffix.lower() == ".wasm":
                            ctype = "application/wasm"
                        elif orig.suffix.lower() == ".mjs":
                            ctype = "application/javascript"
                        elif orig.suffix.lower() == ".ttf":
                            ctype = "font/ttf"
                        st = encoded_file.stat()
                        etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}-{enc}"'
                        cc = self._cache_header_for(path_lower)
                        cc_str = cc.decode("ascii") if cc is not None else "no-cache"
                        if req_headers.get(b"if-none-match", b"").decode("latin1").strip() == etag:
                            resp_304 = Response(
                                status_code=304,
                                headers={
                                    "ETag": etag,
                                    "Vary": "Accept-Encoding",
                                    "Cache-Control": cc_str,
                                },
                            )
                            await resp_304(scope, receive, send)
                            return
                        headers = {
                            "Content-Encoding": enc,
                            "Vary": "Accept-Encoding",
                            "ETag": etag,
                            "Cache-Control": cc_str,
                        }
                        resp = FileResponse(
                            path=str(encoded_file),
                            media_type=ctype or "application/octet-stream",
                            headers=headers,
                        )
                        await resp(scope, receive, send)
                        return

        cc_value = self._cache_header_for(path_lower)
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


app.add_middleware(_PrecompressedAndCacheASGI, web_root=WEB_DIR)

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
