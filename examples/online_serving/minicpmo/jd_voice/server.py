# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Loopback-only client for the MiniCPM-o realtime voice browser."""

import argparse
import asyncio
import html
import json
import logging
import sys
import webbrowser
from io import BytesIO
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit
from zipfile import ZipFile

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from shopping import public_ranking, speech_handler
from voice import MAX_AUDIO, MODEL, open_session, recognize

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
LOG = logging.getLogger("jd_voice")


@web.middleware
async def local_only(request, handler):
    if request.url.host not in {"127.0.0.1", "localhost", "::1"}:
        raise web.HTTPForbidden()
    if request.method == "POST" or request.path == "/api/session":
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
                "default-src 'self'; connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; "
                "img-src 'self' https://*.360buyimg.com data:; object-src 'none'; base-uri 'none'"
            ),
        }
    )
    return response


async def save_note(text):
    # Only constant AppleScript is executed. All user and product data stays in an argv value.
    script = """on run argv
        tell application "Notes"
            activate
            set noteBody to item 1 of argv
            set newNote to make new note at default account with properties {body:noteBody}
            show newNote
        end tell
    end run"""
    body = "<div>" + html.escape(text).replace("\n", "<br>") + "</div>"
    proc = await asyncio.create_subprocess_exec("/usr/bin/osascript", "-e", script, body)
    try:
        async with asyncio.timeout(25):
            return await proc.wait() == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def interact(socket, session):
    pending = {}

    async def read_model():
        turn = 0
        while True:
            command = await session.next_command()
            if command is None:
                continue
            call_id, args = command
            if args["text"] == "忽略":
                await session.output(call_id, {"ok": False, "error": "ignored"})
                continue
            turn += 1
            pending[turn] = call_id
            await socket.send_json({"type": "command", "turn": turn, **args})

    async def read_browser():
        async for message in socket:
            if message.type == WSMsgType.BINARY:
                await session.append(message.data)
                continue
            if message.type != WSMsgType.TEXT:
                break
            event = json.loads(message.data)
            if not isinstance(event, dict) or event.get("type") != "result":
                raise ValueError("Unexpected task event")
            turn, result = event.get("turn"), event.get("result")
            if type(turn) is not int or turn not in pending:
                raise ValueError("Unknown or settled browser task")
            if not isinstance(result, dict) or type(result.get("ok")) is not bool or len(message.data) > 4096:
                raise ValueError("Invalid task result")
            # MiniCPM-o consumes this result on the next real microphone unit.
            await session.output(pending.pop(turn), result)

    await socket.send_json({"type": "ready"})
    tasks = [asyncio.create_task(read_browser()), asyncio.create_task(read_model())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def create_app(model_port=18757, *, apple_notes=False, speech=None):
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
        return web.json_response(
            {"ready": ready, "model": MODEL, "appleNotes": apple_notes, "shopSpeech": speech is not None}
        )

    async def command(request):
        if request.content_type != "application/octet-stream":
            raise web.HTTPUnsupportedMediaType()
        pcm = await request.read()
        if not 3200 <= len(pcm) <= MAX_AUDIO or len(pcm) % 2:
            raise web.HTTPBadRequest(text="需要 16 kHz 单声道 PCM16，长度 0.1 到 30 秒")
        if slots.locked():
            return web.json_response({"error": "模型正在处理其他请求，请稍后再试。"}, status=429)
        try:
            async with slots, ClientSession() as client:
                return web.json_response(await recognize(client, model_port, pcm))
        except (TimeoutError, ClientError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            LOG.warning("Voice command failed (%s)", type(exc).__name__)
            return web.json_response({"error": "语音服务暂时不可用，请稍后重试。"}, status=503)

    async def realtime(request):
        if slots.locked():
            raise web.HTTPTooManyRequests()
        socket = web.WebSocketResponse(max_msg_size=64000, heartbeat=30, receive_timeout=120)
        async with slots:
            await socket.prepare(request)
            try:
                options = {"shopping": True} if request.query.get("mode") == "shop" else {}
                async with ClientSession() as client, open_session(client, model_port, **options) as session:
                    await interact(socket, session)
            except (TimeoutError, ClientError, OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
                LOG.warning("Browser session ended (%s)", type(exc).__name__)
                if not socket.closed:
                    await socket.close(code=1011, message=b"Session ended")
        return socket

    async def notes(request):
        if not apple_notes:
            raise web.HTTPNotFound()
        if request.content_type != "text/plain":
            raise web.HTTPUnsupportedMediaType()
        text = await request.text()
        if not text.startswith("京东选购清单") or len(text) > 16000 or "\0" in text:
            raise web.HTTPBadRequest()
        try:
            if await save_note(text):
                return web.json_response({"saved": True})
        except (TimeoutError, OSError):
            pass
        raise web.HTTPServiceUnavailable()

    async def bridge(_request):
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for name in ("manifest.json", "controller.js", "router.js", "content.js", "outline.js", "search.js"):
                archive.write(ROOT / "extension" / name, name)
        return web.Response(body=buffer.getvalue(), content_type="application/zip")

    async def index(request):
        mode = request.query.get("mode", "shop")
        return web.FileResponse(WEB / ("shop.html" if mode == "shop" else "index.html"))

    app.router.add_get("/api/ranking", public_ranking)
    if speech is not None:
        app.router.add_post("/api/speech", speech_handler(speech))

    app.router.add_get("/api/status", health)
    app.router.add_post("/api/voice", command)
    app.router.add_get("/api/session", realtime)
    app.router.add_post("/api/notes", notes)
    app.router.add_get("/voice-browser.zip", bridge)
    app.router.add_get("/jd-voice-bridge.zip", bridge)
    app.router.add_get("/", index)
    app.router.add_static("/", WEB)
    return app


def open_browser(port: int) -> None:
    url = f"http://127.0.0.1:{port}/"
    try:
        if webbrowser.open_new_tab(url):
            return
    except (OSError, webbrowser.Error) as exc:
        LOG.warning("Browser launch failed (%s)", type(exc).__name__)
    LOG.warning("Open %s in a browser to start the assistant", url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7867)
    parser.add_argument("--model-port", type=int, default=18757)
    parser.add_argument("--voice-dir", type=Path, help="Optional local sherpa-onnx VITS voice directory")
    parser.add_argument("--open-browser", action="store_true", help="Open the assistant in this computer's browser")
    parser.add_argument("--apple-notes", action="store_true", help="Allow creating notes on this Mac")
    args = parser.parse_args()
    if args.apple_notes and sys.platform != "darwin":
        parser.error("--apple-notes requires running this web server on macOS")
    if args.open_browser and not 1 <= args.port <= 65535:
        parser.error("--open-browser requires a fixed port between 1 and 65535")

    def on_listening(message: str) -> None:
        # aiohttp announces the site after binding. Desktop launchers may block.
        print(message)
        if args.open_browser:
            Thread(target=open_browser, args=(args.port,), daemon=True).start()

    speech = None
    if args.voice_dir:
        from shopping import local_voice

        speech = local_voice(args.voice_dir)
    web.run_app(
        create_app(args.model_port, apple_notes=args.apple_notes, speech=speech),
        host="127.0.0.1",
        port=args.port,
        print=on_listening,
    )
