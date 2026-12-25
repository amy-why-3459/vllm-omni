# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serve the game and forward only its same-origin Realtime socket to local vLLM."""

import argparse
import asyncio
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web

WEB = Path(__file__).resolve().parent / "web"


async def relay(source, target):
    async for message in source:
        if message.type != WSMsgType.TEXT:
            break
        await target.send_str(message.data)


def launch_state(state_file: Path | None) -> str:
    if state_file:
        try:
            state, pid = state_file.read_text().split()
            if state in {"queued", "loading"} and pid.isdecimal() and Path(f"/proc/{pid}").is_dir():
                return state
        except (OSError, ValueError):
            pass
    return "offline"


def create_app(model_port: int = 18755, state_file: Path | None = None) -> web.Application:
    async def model_status(request):
        try:
            async with ClientSession(timeout=ClientTimeout(total=2)) as client:
                async with client.get(f"http://127.0.0.1:{model_port}/health", allow_redirects=False) as response:
                    state = "ready" if response.status == 200 else "unavailable"
        except (ClientError, TimeoutError):
            state = launch_state(state_file)
        return web.json_response({"state": state}, headers={"Cache-Control": "no-store"})

    async def realtime(request):
        origin = urlsplit(request.headers.get("Origin", ""))
        if origin.scheme not in ("https", "http") or origin.netloc != request.host:
            raise web.HTTPForbidden(text="Same-origin WebSocket required")
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        url = f"ws://127.0.0.1:{model_port}/v1/realtime"
        params = {"duplex": "1", "autostart": "0", "model": request.query.get("model", "minicpmo-5.5")}
        try:
            async with ClientSession() as client, client.ws_connect(url, params=params, heartbeat=30) as upstream:
                tasks = [asyncio.create_task(relay(ws, upstream)), asyncio.create_task(relay(upstream, ws))]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (ClientError, TimeoutError):
            if not ws.closed:
                await ws.send_json({"type": "error", "error": {"message": "模型尚未就绪，请先启动本地推理服务。"}})
        finally:
            await ws.close()
        return ws

    async def index(request):
        return web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    app = web.Application()
    app.router.add_get("/api/model-status", model_status)
    app.router.add_get("/v1/realtime", realtime)
    app.router.add_get("/", index)
    app.router.add_static("/", WEB)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--model-port", type=int, default=18755)
    parser.add_argument("--model-state", type=Path, help="Local file with launch phase and process ID")
    args = parser.parse_args()
    web.run_app(create_app(args.model_port, args.model_state), host="127.0.0.1", port=args.port)
