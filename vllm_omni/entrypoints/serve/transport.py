# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HTTP and WebSocket listener for an initialized Omni API worker."""

import asyncio
import os
import signal
import socket
import sys

from vllm.entrypoints.launchers.launcher import serve_http as serve_uvicorn
from vllm.entrypoints.launchers.launcher import watchdog_loop
from vllm.entrypoints.launchers.utils.constants import (
    H11_MAX_HEADER_COUNT_DEFAULT,
    H11_MAX_INCOMPLETE_EVENT_SIZE_DEFAULT,
)
from vllm.logger import init_logger

from vllm_omni.native_control import control

logger = init_logger(__name__)


def _native_listener_supported(sock, options):
    if sys.platform != "linux" or sock is None or sock.family not in (socket.AF_INET, socket.AF_INET6):
        return False
    # These options belong to the upstream HTTP protocol implementations.
    # Preserve their configured behavior when a deployment selects them.
    if any(
        options.get(name)
        for name in (
            "ssl_keyfile",
            "ssl_certfile",
            "ssl_ca_certs",
            "enable_ssl_refresh",
        )
    ):
        return False
    if options.get("h11_max_header_count") not in (None, H11_MAX_HEADER_COUNT_DEFAULT):
        return False
    if options.get("h11_max_incomplete_event_size") not in (None, H11_MAX_INCOMPLETE_EVENT_SIZE_DEFAULT):
        return False
    known = {
        "host",
        "port",
        "log_level",
        "access_log",
        "timeout_keep_alive",
        "ssl_keyfile",
        "ssl_certfile",
        "ssl_ca_certs",
        "ssl_cert_reqs",
        "ssl_ciphers",
        "enable_ssl_refresh",
        "h11_max_incomplete_event_size",
        "h11_max_header_count",
    }
    return not (options.keys() - known) and options.get("timeout_keep_alive", 5) == 5


async def serve_http(app, sock, **options):
    if control is None or not _native_listener_supported(sock, options):
        if control is not None:
            logger.info("Using upstream HTTP transport for the configured socket or protocol options")
        return await serve_uvicorn(app, sock=sock, **options)
    from granian.constants import HTTPModes, Interfaces
    from granian.http import HTTP1Settings
    from granian.net import SocketHolder
    from granian.server.embed import Server
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    class Listener(Server):
        # The Omni parent already bound this socket. Hand Granian ownership
        # of a duplicate so port 0, reuseport, and parent cleanup keep their
        # original semantics. Granian's Linux SocketHolder takes ownership.
        def _init_shared_socket(self):
            self._shd = SocketHolder(os.dup(sock.fileno()), False, self.backlog)
            self._ssp = None

        @property
        def should_exit(self):
            return self.interrupt_signal

        @should_exit.setter
        def should_exit(self, value):
            if value:
                self.stop()

    addr = sock.getsockname()
    application = ProxyHeadersMiddleware(app, trusted_hosts=os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1"))
    listener = Listener(
        application,
        address=addr[0],
        port=addr[1],
        interface=Interfaces.ASGI,
        http=HTTPModes.http1,
        http1_settings=HTTP1Settings(max_buffer_size=H11_MAX_INCOMPLETE_EVENT_SIZE_DEFAULT),
        websockets=True,
        log_enabled=False,
        log_access=options.get("access_log", True),
    )
    app.state.server = listener
    logger.info("Serving HTTP and WebSocket on the Rust listener at %s", addr)
    engine = app.state.engine_client
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def drain():
        await stop.wait()
        try:
            if engine is not None:
                await asyncio.to_thread(engine.shutdown, timeout=engine.vllm_config.shutdown_timeout)
        finally:
            listener.stop()

    registered = []
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(signum, stop.set)
            registered.append(signum)
        server_task = asyncio.create_task(listener.serve())
        shutdown = asyncio.create_task(drain())
        watchdog = asyncio.create_task(watchdog_loop(listener, engine)) if engine is not None else None
        try:
            await asyncio.shield(server_task)
            if listener.interrupt_children:
                raise RuntimeError("Rust HTTP worker exited unexpectedly")
            if shutdown.done():
                await shutdown
        finally:
            listener.stop()
            try:
                await server_task
            finally:
                tasks = [shutdown] if watchdog is None else [shutdown, watchdog]
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for signum in registered:
            loop.remove_signal_handler(signum)

    # The upstream launcher returns an awaitable that the owner awaits
    # before stopping storage and the engine. Shutdown has completed here.
    return asyncio.sleep(0)
