"""Real-human sign language course video stream & poster proxy (Bilibili public HTML5 MP4).

Resolves public progressive MP4 URLs for verified educational Bilibili videos
with buvid3 session warm-up, 30-minute TTL caching, and full HTTP 206 Range
streaming so Flutter Web/Mobile native <video> players can play, scrub, slow-mo,
and fullscreen real-life human teaching videos directly inside the app.
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict, Optional, Tuple

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/128.0.0.0 Safari/537.36"
)


class CourseVideoProxy:
    def __init__(self) -> None:
        # key: (bvid, cid) -> (mp4_url, expires_at)
        self._stream_cache: Dict[Tuple[str, str], Tuple[str, float]] = {}
        # key: bvid -> (poster_bytes, content_type, expires_at)
        self._poster_cache: Dict[str, Tuple[bytes, str, float]] = {}
        self._cookie_header: str = ""
        self._cookie_ts: float = 0.0
        self._lock = asyncio.Lock()

    def _base_headers(self, bvid: str) -> Dict[str, str]:
        headers = {
            "User-Agent": _UA,
            "Referer": f"https://www.bilibili.com/video/{bvid}",
            "Origin": "https://www.bilibili.com",
            "Accept": "*/*",
        }
        if self._cookie_header:
            headers["Cookie"] = self._cookie_header
        return headers

    async def _ensure_cookies(self) -> None:
        now = time.time()
        if self._cookie_header and now - self._cookie_ts < 1800:
            return
        async with self._lock:
            if self._cookie_header and time.time() - self._cookie_ts < 1800:
                return
            try:
                async with httpx.AsyncClient(
                    headers={"User-Agent": _UA},
                    timeout=10.0,
                    follow_redirects=True,
                ) as client:
                    resp = await client.get("https://www.bilibili.com/")
                    pairs = [f"{k}={v}" for k, v in resp.cookies.items()]
                    if pairs:
                        self._cookie_header = "; ".join(pairs)
                        self._cookie_ts = time.time()
            except Exception:
                # Best effort; API still often succeeds even without warm cookies.
                pass

    async def resolve_mp4_url(self, bvid: str, cid: str) -> str:
        cache_key = (bvid, cid)
        cached = self._stream_cache.get(cache_key)
        if cached and time.time() < cached[1]:
            return cached[0]

        await self._ensure_cookies()
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(
                    headers=self._base_headers(bvid),
                    timeout=12.0,
                    follow_redirects=True,
                ) as client:
                    use_cid = cid
                    if not use_cid:
                        vr = await client.get(
                            "https://api.bilibili.com/x/web-interface/view",
                            params={"bvid": bvid},
                        )
                        vd = vr.json()
                        use_cid = str((vd.get("data") or {}).get("cid") or "")
                    if not use_cid:
                        raise RuntimeError("Missing cid for video")

                    pr = await client.get(
                        "https://api.bilibili.com/x/player/playurl",
                        params={
                            "bvid": bvid,
                            "cid": use_cid,
                            "qn": 64,
                            "fnval": 1,
                            "platform": "html5",
                            "high_quality": 1,
                        },
                    )
                    pd = pr.json()
                    if pd.get("code") != 0:
                        raise RuntimeError(f"playurl error {pd.get('code')}: {pd.get('message')}")
                    durl = (pd.get("data") or {}).get("durl") or []
                    if not durl or not durl[0].get("url"):
                        raise RuntimeError("No progressive MP4 durl returned")
                    url = str(durl[0]["url"])
                    # Bilibili signed CDN URLs usually stay valid ~1-2h; cache for 25 min.
                    self._stream_cache[cache_key] = (url, time.time() + 1500)
                    return url
            except Exception as exc:
                last_err = exc
                self._cookie_ts = 0.0
                await asyncio.sleep(0.35 * (attempt + 1))
                await self._ensure_cookies()

        raise HTTPException(status_code=502, detail=f"真实视频流解析失败，请稍后重试（{last_err}）")

    async def stream_video(self, request: Request, bvid: str, cid: str) -> StreamingResponse:
        mp4_url = await self.resolve_mp4_url(bvid, cid)
        req_headers = self._base_headers(bvid)
        range_hdr = request.headers.get("range")
        if range_hdr:
            req_headers["Range"] = range_hdr

        client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=12.0), follow_redirects=True)
        try:
            upstream_cm = client.stream("GET", mp4_url, headers=req_headers)
            upstream = await upstream_cm.__aenter__()
            if upstream.status_code in (403, 410):
                # Signed URL expired; clear cache and retry once.
                await upstream_cm.__aexit__(None, None, None)
                self._stream_cache.pop((bvid, cid), None)
                mp4_url = await self.resolve_mp4_url(bvid, cid)
                upstream_cm = client.stream("GET", mp4_url, headers=req_headers)
                upstream = await upstream_cm.__aenter__()
        except Exception as exc:
            await client.aclose()
            raise HTTPException(status_code=502, detail=f"视频流连接失败：{exc}") from exc

        resp_headers: Dict[str, str] = {
            "Accept-Ranges": "bytes",
            "Cache-Control": "public, max-age=600",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges",
        }
        for key in ("content-length", "content-range"):
            val = upstream.headers.get(key)
            if val:
                resp_headers[key.title()] = val

        status_code = upstream.status_code if upstream.status_code in (200, 206) else 200
        media_type = upstream.headers.get("content-type", "video/mp4")

        async def _iter_chunks():
            try:
                async for chunk in upstream.aiter_bytes(chunk_size=65536):
                    yield chunk
            except (asyncio.CancelledError, httpx.HTTPError):
                return
            finally:
                try:
                    await upstream_cm.__aexit__(None, None, None)
                except Exception:
                    pass
                await client.aclose()

        return StreamingResponse(
            _iter_chunks(),
            status_code=status_code,
            media_type=media_type,
            headers=resp_headers,
        )

    async def fetch_poster(self, bvid: str) -> Response:
        cached = self._poster_cache.get(bvid)
        if cached and time.time() < cached[2]:
            return Response(
                content=cached[0],
                media_type=cached[1],
                headers={"Cache-Control": "public, max-age=3600", "Access-Control-Allow-Origin": "*"},
            )

        await self._ensure_cookies()
        try:
            async with httpx.AsyncClient(
                headers=self._base_headers(bvid),
                timeout=10.0,
                follow_redirects=True,
            ) as client:
                vr = await client.get(
                    "https://api.bilibili.com/x/web-interface/view",
                    params={"bvid": bvid},
                )
                pic = str(((vr.json().get("data") or {}).get("pic")) or "")
                if pic.startswith("http://"):
                    pic = "https://" + pic[len("http://") :]
                if not pic:
                    raise RuntimeError("No poster URL")
                ir = await client.get(pic)
                ct = ir.headers.get("content-type", "image/jpeg")
                self._poster_cache[bvid] = (ir.content, ct, time.time() + 3600)
                return Response(
                    content=ir.content,
                    media_type=ct,
                    headers={"Cache-Control": "public, max-age=3600", "Access-Control-Allow-Origin": "*"},
                )
        except Exception:
            # Return tiny transparent fallback SVG if upstream temporarily unavailable.
            svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">'
                '<rect width="640" height="360" fill="#18181B"/>'
                '<text x="50%" y="50%" fill="#A1A1AA" font-size="18" text-anchor="middle">'
                "正在加载真人教学视频画面...</text></svg>"
            )
            return Response(
                content=svg.encode("utf-8"),
                media_type="image/svg+xml",
                headers={"Access-Control-Allow-Origin": "*"},
            )


course_video_proxy = CourseVideoProxy()
