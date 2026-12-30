# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.native_control import control

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


@pytest.fixture
def pipeline():
    return control.Pipeline([(0, []), (1, [0]), (3, [0]), (4, [3, 1])])


async def test_run_returns_original_python_objects(pipeline):
    payload = object()
    calls = {}

    class Workers:
        async def execute(self, stage, inputs):
            calls[stage] = inputs
            return (stage, payload)

        def abort(self, stage):
            pytest.fail(f"unexpected abort for {stage}")

    result = await pipeline.run(4, Workers())
    assert result == (4, payload)
    assert calls[0] == []
    assert calls[1][0] is calls[3][0]
    assert calls[4] == [(3, payload), (1, payload)]


async def test_cancel_reaches_inflight_python_worker(pipeline):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    release = asyncio.Event()

    class Workers:
        async def execute(self, stage, inputs):
            assert stage == 0
            started.set()
            await release.wait()

        def abort(self, stage):
            assert stage == 0
            release.set()
            cancelled.set()

    future = pipeline.run(4, Workers())
    try:
        await asyncio.wait_for(started.wait(), 5)
        future.cancel()
        with pytest.raises(asyncio.CancelledError):
            await future
        await asyncio.wait_for(cancelled.wait(), 5)
    finally:
        release.set()


@pytest.mark.parametrize("suspend_in_worker", [False, True])
async def test_request_driver_cancellation_reaches_suspended_awaitable(suspend_in_worker):
    queue: asyncio.Queue[object] = asyncio.Queue()
    entered = asyncio.Event()
    cleaned = asyncio.Event()

    async def add(message):
        assert asyncio.current_task() is task
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cleaned.set()

    engine = SimpleNamespace(
        request_async_queue=queue, _direct_admission=True, _continuation_type=str, _handle_add_request=add
    )

    async def run():
        await control.requests(engine)

    task = asyncio.create_task(run())
    if suspend_in_worker:
        queue.put_nowait(SimpleNamespace(type="add_request"))
        await asyncio.wait_for(entered.wait(), 2)
    else:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set() == suspend_in_worker
    queue.put_nowait("still open")
    assert queue.get_nowait() == "still open"


async def test_driver_preserves_worker_exception_and_stops_dispatch():
    error = ValueError("worker failed")
    queue: asyncio.Queue[object] = asyncio.Queue()

    async def add(message):
        await asyncio.sleep(0)
        raise error

    engine = SimpleNamespace(
        request_async_queue=queue, _direct_admission=True, _continuation_type=str, _handle_add_request=add
    )
    queue.put_nowait(SimpleNamespace(type="add_request"))
    queue.put_nowait(SimpleNamespace(type="shutdown"))
    with pytest.raises(ValueError) as raised:
        await control.requests(engine)
    assert raised.value is error
    assert queue.qsize() == 1
