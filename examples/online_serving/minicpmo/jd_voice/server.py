# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Loopback-only browser client for a MiniCPM-o JD voice demo."""

import argparse
import asyncio
import logging
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from voice import MAX_AUDIO, MODEL, recognize

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
LOG = logging.getLogger("jd_voice")


@web.middleware
async def local_only(request, handler):
    if request.url.host not in {"127.0.0.1", "localhost", "::1"}:
        raise web.HTTPForbidden()
    if request.method == "POST":
        origin = urlsplit(request.headers.get("Origin", ""))
        if origin.scheme not in ("http", "https") or origin.netloc != request.host:
            raise web.HTTPForbidden()
    response = await handler(request)
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(self)",
            "Content-Security-Policy": (
                "default-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
                "img-src 'self' https://*.360buyimg.com data:; object-src 'none'; base-uri 'none'"
            ),
        }
    )
    return response


def create_app(model_port=18757):
    app = web.Application(middlewares=[local_only], client_max_size=MAX_AUDIO + 1)
    slots = asyncio.Semaphore(2)

    async def health(_request):
        ready = False
        try:
            async with ClientSession(timeout=ClientTimeout(total=3)) as client:
                async with client.get(f"http://127.0.0.1:{model_port}/health", allow_redirects=False) as reply:
                    ready = reply.status == 200
        except (TimeoutError, ClientError):
            pass
        return web.json_response({"ready": ready, "model": MODEL})

    async def command(request):
        if request.content_type != "application/octet-stream":
            raise web.HTTPUnsupportedMediaType()
        pcm = await request.read()
        if not 3200 <= len(pcm) <= MAX_AUDIO or len(pcm) % 2:
            raise web.HTTPBadRequest(text="需要 16 kHz 单声道 PCM16，长度 0.1 到 9 秒")
        if slots.locked():
            return web.json_response({"error": "模型正在处理其他请求，请稍后再试。"}, status=429)
        try:
            async with slots, ClientSession() as client:
                return web.json_response(await recognize(client, model_port, pcm))
        except (TimeoutError, ClientError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            LOG.warning("Voice command failed (%s)", type(exc).__name__)
            return web.json_response({"error": "语音服务暂时不可用，请稍后重试。"}, status=503)

    async def bridge(_request):
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for name in ("manifest.json", "search.js", "scroll.js"):
                archive.write(ROOT / "extension" / name, name)
        return web.Response(body=buffer.getvalue(), content_type="application/zip")

    async def index(_request):
        return web.FileResponse(WEB / "index.html")

    app.router.add_get("/api/status", health)
    app.router.add_post("/api/voice", command)
    app.router.add_get("/jd-voice-bridge.zip", bridge)
    app.router.add_get("/", index)
    app.router.add_static("/", WEB)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7867)
    parser.add_argument("--model-port", type=int, default=18757)
    args = parser.parse_args()
    web.run_app(create_app(args.model_port), host="127.0.0.1", port=args.port)
