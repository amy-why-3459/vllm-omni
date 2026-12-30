# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""In-process engine adapter for the Rust management and Motubrain routes."""

import asyncio
import json
import secrets
from contextlib import asynccontextmanager

from starlette.responses import JSONResponse
from vllm.v1.engine.exceptions import EngineDeadError


class _ModelRuntime:
    def __init__(self, engine, models, robot):
        self.engine = engine
        self.models = models
        self.robot = robot
        self.pending = set()
        self.closing = False

    async def dispatch(self, operation, *args):
        if self.closing:
            raise asyncio.CancelledError
        task = asyncio.current_task()
        self.pending.add(task)
        try:
            return await getattr(self, operation)(*args)
        finally:
            self.pending.discard(task)

    async def close(self):
        self.closing = True
        tasks = tuple(self.pending)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def health(self) -> bool | None:
        if self.engine is None:
            return None
        try:
            await self.engine.check_health()
        except EngineDeadError:
            return False
        return True

    async def models_json(self) -> bytes:
        if self.models is None:
            return b'{"object":"list","data":[]}'
        listing = (await self.models.show_available_models()).model_dump()
        return json.dumps(listing, ensure_ascii=False, allow_nan=False).encode("utf-8")

    async def infer(self, observation: bytes, session_id: str, reset: bool) -> bytes:
        from vllm_omni.entrypoints.motubrain2_codec import pack_message, unpack_message

        result = await self.robot.infer(unpack_message(observation), session_id=session_id, reset=reset)
        return pack_message(result)


class _EncodedJSONResponse(JSONResponse):
    def render(self, content: bytes) -> bytes:
        return content


async def management_response(*, health: bool, engine=None, models=None) -> JSONResponse:
    from vllm_omni.native_control import control

    runtime = _ModelRuntime(engine, models, None)
    try:
        code, body = await control.management_reply(runtime, health)
        return _EncodedJSONResponse(body, status_code=code)
    finally:
        await runtime.close()


@asynccontextmanager
async def local_routes(engine, *, models=None, model_class_name: str | None = None, rollouts=None):
    """Serve native routes on an authenticated loopback listener for this context.

    Yields the TCP port and authorization headers. The engine and model registry belong to the caller
    and continue to run on its asyncio event loop. Public serving still uses
    the deployment's CLI and middleware.
    """
    from vllm_omni.native_control import control

    config = getattr(engine, "get_diffusion_od_config", None)
    od_config = config() if callable(config) else None
    robot_enabled = (getattr(od_config, "model_class_name", None) or model_class_name) == "Motubrain2Pipeline"
    metadata = robot = None
    if robot_enabled:
        from vllm_omni.entrypoints.motubrain2 import Motubrain2Serving
        from vllm_omni.entrypoints.motubrain2_codec import pack_message

        robot = Motubrain2Serving.from_engine(engine)
        if robot is not None:
            metadata = pack_message(robot.metadata)

    token = secrets.token_urlsafe(32)
    stopping = asyncio.Event()
    runtime = _ModelRuntime(engine, models, robot)
    service = None if rollouts is None else rollouts.native_service
    if rollouts is not None and service is None:
        raise ValueError("The rollout service must provide the Rust session store")
    port, server = control.serve_local(token, runtime, stopping, robot_enabled, metadata, service)
    try:
        yield port, {"Authorization": f"Bearer {token}"}
    finally:
        stopping.set()
        await runtime.close()
        await server
