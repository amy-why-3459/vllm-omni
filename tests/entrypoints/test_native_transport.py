# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.responses import StreamingResponse
from starlette.routing import Route, WebSocketRoute
from websockets.asyncio.client import connect

from vllm_omni.entrypoints.serve.transport import serve_http
from vllm_omni.entrypoints.serve.utils.native_dispatch import _Dispatch, install_native_dispatch
from vllm_omni.native_control import control

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
]


@pytest.mark.asyncio
async def test_prebound_listener_http_stream_websocket_and_shutdown():
    started = asyncio.Event()
    stopped = asyncio.Event()

    @asynccontextmanager
    async def lifespan(app):
        started.set()
        try:
            yield
        finally:
            stopped.set()

    app = FastAPI(lifespan=lifespan)
    app.state.engine_client = None

    @app.get("/stream/{item}")
    async def stream(item: str):
        async def chunks():
            yield f"data: {item}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    @app.websocket("/session")
    async def websocket(socket: WebSocket):
        await socket.accept(subprotocol="omni")
        await socket.send_bytes(await socket.receive_bytes())
        await socket.close(code=1000)

    install_native_dispatch(app.router)
    assert isinstance(app.router.middleware_stack, _Dispatch)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        serving = asyncio.create_task(serve_http(app, sock, host="127.0.0.1", port=port, access_log=False))
        try:
            await asyncio.wait_for(started.wait(), 10)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                assert type(app.state.server).__module__ == serve_http.__module__
                headers = {f"x-test-{n}": "1" for n in range(110)}
                assert (await client.get("/stream/answer", headers=headers)).status_code == 200
                response = await client.get("/stream/answer")
                assert response.status_code == 200
                assert response.text == "data: answer\n\ndata: [DONE]\n\n"
                assert (await client.post("/stream/answer")).status_code == 405
                assert (await client.get("/stream/answer/")).status_code == 307
                assert (await client.get("/missing")).status_code == 404
            async with connect(f"ws://127.0.0.1:{port}/session", subprotocols=["omni"]) as ws:
                assert ws.subprotocol == "omni"
                await ws.send(b"\x00\xff")
                assert await ws.recv() == b"\x00\xff"
        finally:
            if hasattr(app.state, "server"):
                app.state.server.should_exit = True
            await (await asyncio.wait_for(serving, 10))
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_deployment_route_dispatch_against_starlette(monkeypatch):
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    from vllm_omni.entrypoints import motubrain2
    from vllm_omni.entrypoints.openai import api_server
    from vllm_omni.entrypoints.serve import weight_transfer_api

    args = api_server.make_arg_parser(FlexibleArgumentParser()).parse_args([])
    app = api_server.build_openai_app(args, ("generate",))
    for path, methods in (
        ("/v1/chat/completions", {"POST"}),
        ("/v1/chat/completions/batch", {"POST"}),
        ("/v1/models", {"GET"}),
        ("/health", {"GET"}),
    ):
        api_server.remove_route_from_app(app, path, methods)
    for router in (api_server.router, motubrain2.router, weight_transfer_api.router, api_server.profiler_router):
        app.include_router(router)
    original = app.router.app
    install_native_dispatch(app.router)
    native = app.router.middleware_stack
    routes = list(app.router.routes)
    selected = []

    async def capture(scope, receive, send):
        selected.append((scope["route"], scope.get("path_params")))

    for route in routes:
        monkeypatch.setattr(route, "handle", capture)

    for route in routes:
        if not isinstance(route, (Route, WebSocketRoute)):
            continue
        websocket = isinstance(route, WebSocketRoute)
        params = {
            name: 42 if type(converter).__name__ in {"IntegerConvertor", "FloatConvertor"} else "sample"
            for name, converter in route.param_convertors.items()
        }
        path = str(route.url_path_for(route.name, **params))
        for method in route.methods if not websocket else ["GET"]:
            scope = {
                "type": "websocket" if websocket else "http",
                "method": method,
                "path": "/mounted" + path,
                "root_path": "/mounted",
                "headers": [],
            }
            selected.clear()
            await original(dict(scope), None, None)
            await native(dict(scope), None, None)
            assert len(selected) == 2 and selected[0] == selected[1], (method, path)


@pytest.mark.asyncio
async def test_audio_stream_waits_for_writes_and_prefixes_only_first_frame():
    writes = []
    blocked = asyncio.Event()
    release = asyncio.Event()

    async def chunks():
        yield b"one"
        assert release.is_set()
        yield b"two"

    async def start():
        writes.append("start")
        return b"header"

    class Socket:
        async def send_bytes(self, chunk):
            writes.append(chunk)
            blocked.set()
            await release.wait()

    frames = control.AudioStream()

    async def send():
        await frames.send(chunks(), Socket(), start)

    task = asyncio.create_task(send())
    try:
        await asyncio.wait_for(blocked.wait(), timeout=2)
        assert writes == ["start", b"headerone"]
    finally:
        release.set()
        await task
    assert writes == ["start", b"headerone", b"two"]
    assert frames.total_bytes == 12


@pytest.mark.asyncio
async def test_linux_tcp_requires_listener_header_support(monkeypatch):
    from granian import http

    monkeypatch.setattr(http, "HTTP1Settings", object)
    monkeypatch.setattr("vllm_omni.entrypoints.serve.transport.sys.platform", "linux")
    with socket.socket() as sock, pytest.raises(RuntimeError, match="Granian wheel"):
        await serve_http(FastAPI(), sock)
