# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from websockets.asyncio.client import connect

from vllm_omni.entrypoints.motubrain2_codec import pack_message, unpack_message
from vllm_omni.entrypoints.native_server import local_routes

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def require_native_serving():
    if not hasattr(pytest.importorskip("vllm_omni_control"), "serve_local"):
        pytest.skip("requires the Rust serving extension")


async def test_native_http_contract():
    async with local_routes(None) as (port, headers):
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
            assert (await client.get("/v1/models")).status_code == 401
            client.headers.update(headers)
            response = await client.get("/health")
            assert response.status_code == 503
            assert response.json() == {"status": "unhealthy", "reason": "No engine initialized"}
            assert (await client.get("/v1/models")).json() == {"object": "list", "data": []}
            assert (await client.get("/v1/realtime/robot/motubrain2")).status_code == 404
            unavailable = await client.post("/v1/realtime/sessions", json={"model": "dreamzero"})
            assert unavailable.status_code == 501
            assert unavailable.json()["detail"] == "RL rollout serving not available for this model."


async def test_native_http_preserves_registry_json():
    listing = {"data": [{"id": "test"}], "registry": {"$serde_json::private::Number": "12"}}

    async def available():
        return SimpleNamespace(model_dump=lambda: listing)

    registry = SimpleNamespace(show_available_models=available)
    async with local_routes(None, models=registry) as (port, headers):
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers=headers, trust_env=False) as client:
            response = await client.get("/v1/models")
            assert response.headers["content-type"] == "application/json"
            assert response.json() == listing


async def test_rollout_state_is_shared_with_python_api():
    from vllm_omni.entrypoints.openai.protocol.rollout import CreateSessionRequest
    from vllm_omni.entrypoints.openai.serving_rl_rollout import ServingRLRollout
    from vllm_omni.native_control import control

    if control is None:
        pytest.skip("requires VLLM_OMNI_NATIVE=1")
    released = []
    owner = asyncio.get_running_loop()

    class Policy:
        model_name = "DreamZero"

        @property
        def engine_client(self):
            return self

        def build_request(self, obs, session_id, reset):
            assert reset and obs["prompt"] == "test"
            return SimpleNamespace(prompt="test", request_id=session_id, sampling_params={})

        async def generate(self, **kwargs):
            assert asyncio.get_running_loop() is owner
            yield SimpleNamespace(images=[np.asarray([2], dtype=np.float32)])

        def drop_session(self, session):
            released.append(session)

    policy = Policy()
    serving = ServingRLRollout(policy)
    async with local_routes(None, rollouts=serving) as (port, headers):
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers=headers, trust_env=False) as client:
            created = await serving.create_session(CreateSessionRequest(model="dreamzero"))
            route = f"/v1/realtime/sessions/{created.session_id}"
            request = {"step_id": 2**80, "observation": {"prompt": "test"}, "action": {}}
            future = await client.post(route + "/step", json=request)
            assert future.status_code == 400
            assert future.json()["error"]["step_id"] == 2**80
            assert future.json()["error"]["code"] == "step_out_of_order"
            request["step_id"] = 0
            request["observation"] = {"prompt": "test", "images": {"observation/camera": [[0] * 1024] * 1024}}
            stepped = await client.post(route + "/step", json=request)
            assert stepped.status_code == 200
            assert stepped.json()["model_metadata"]["committed_step_id"] == 0
            assert (await serving.get_status(created.session_id)).context_length == 1
            duplicate = await client.post(route + "/step", json=request)
            assert duplicate.status_code == 400
            assert duplicate.json()["error"]["code"] == "step_already_committed"
            await serving.reset_session(created.session_id)
            assert (await client.get(route + "/status")).json()["committed_step_id"] == -1
            assert (await client.post(route + "/close")).json()["closed"]
            assert (await serving.get_status(created.session_id)).closed
    assert released == [created.session_id, created.session_id, created.session_id + ":stateless"]


async def test_listener_shutdown_interrupts_its_pending_rollout(monkeypatch):
    from vllm_omni.entrypoints.openai.protocol.rollout import CreateSessionRequest
    from vllm_omni.entrypoints.openai.serving_rl_rollout import ServingRLRollout
    from vllm_omni.native_control import control

    if control is None:
        pytest.skip("requires VLLM_OMNI_NATIVE=1")
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def blocked(**kwargs):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    serving = ServingRLRollout(Mock(model_name="test"))
    monkeypatch.setattr(serving, "_infer_world_model", blocked)
    session = await serving.create_session(CreateSessionRequest(model="test"))
    request = {"step_id": 0, "observation": {}, "action": {}}

    async def serve_and_stop():
        async with httpx.AsyncClient(trust_env=False) as client:
            async with local_routes(None, rollouts=serving) as (port, headers):
                url = f"http://127.0.0.1:{port}/v1/realtime/sessions/{session.session_id}/step"
                pending = asyncio.create_task(client.post(url, json=request, headers=headers))
                await entered.wait()
            assert (await pending).status_code == 503
            await cancelled.wait()
            assert (await serving.get_status(session.session_id)).committed_step_id == -1

    await asyncio.wait_for(serve_and_stop(), 10)


async def test_native_ws_dispatches_on_owning_python_loop():
    loop = asyncio.get_running_loop()
    actions = np.arange(4, dtype=np.float32).reshape(2, 2)
    metadata = {"action_horizon": 2, "action_dim": 2}
    calls = []

    class Engine:
        def get_diffusion_od_config(self):
            return SimpleNamespace(
                model_class_name="Motubrain2Pipeline", model_config={"motubrain2_metadata": metadata}
            )

        async def generate(self, *, prompt, request_id, sampling_params_list):
            assert asyncio.get_running_loop() is loop
            extra = sampling_params_list[0].extra_args
            calls.append((extra["session_id"], extra["reset"]))
            np.testing.assert_array_equal(extra["robot_obs"]["state"], actions)
            yield SimpleNamespace(multimodal_output={"actions": actions})

    async with local_routes(Engine()) as (port, headers):
        async with connect(f"ws://127.0.0.1:{port}/v1/realtime/robot/motubrain2", additional_headers=headers) as socket:
            assert unpack_message(await socket.recv()) == metadata
            request = pack_message({"session_id": "episode", "state": actions})
            for _ in range(2):
                await socket.send(request)
                np.testing.assert_array_equal(unpack_message(await socket.recv()), actions)
            await socket.send(pack_message({"endpoint": "reset"}))
            assert unpack_message(await socket.recv()) == {"status": "reset successful"}
            await socket.send(request)
            np.testing.assert_array_equal(unpack_message(await socket.recv()), actions)
    assert calls == [("episode", True), ("episode", False), ("episode", True)]
