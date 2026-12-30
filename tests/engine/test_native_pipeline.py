# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from queue import Queue
from types import SimpleNamespace

import pytest

from vllm_omni.engine.async_engine_utils import OutputQueueSink
from vllm_omni.engine.messages import AbortRequestMessage, ShutdownRequestMessage, StageSubmissionMessage
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.native_control import control

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def make_engine(queue):
    return Orchestrator(
        request_async_queue=queue,
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )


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

    engine = make_engine(queue)
    engine._handle_add_request = add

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

    engine = make_engine(queue)
    engine._handle_add_request = add
    queue.put_nowait(SimpleNamespace(type="add_request"))
    queue.put_nowait(SimpleNamespace(type="shutdown"))
    with pytest.raises(ValueError) as raised:
        await control.requests(engine)
    assert raised.value is error
    assert queue.qsize() == 1


def submission(index):
    return StageSubmissionMessage(
        type="add_request" if index % 2 == 0 else "streaming_update",
        request_id=str(index),
        prompt={},
        original_prompt={},
        output_prompt_text=None,
        sampling_params_list=[],
        final_stage_id=0,
        preprocess_ms=0.0,
        request_timestamp=0.0,
        enqueue_ts=0.0,
    )


async def test_ready_admissions_cross_once_per_batch_and_stop_at_shutdown():
    queue: asyncio.Queue[object] = asyncio.Queue()
    engine = make_engine(queue)
    seen = []
    batches = []
    apply = engine._apply_request_batch

    async def record(plan):
        batches.append(len(plan))
        return await apply(plan)

    async def add(msg):
        assert msg.type == "add_request"
        seen.append(msg.request_id)

    async def update(msg):
        assert msg.type == "streaming_update"
        seen.append(msg.request_id)

    async def abort(msg):
        seen.append("abort")

    engine._apply_request_batch = record
    engine._handle_add_request = add
    engine._handle_streaming_update = update
    engine._handle_abort = abort
    for i in range(35):
        queue.put_nowait(submission(i))
    queue.put_nowait(AbortRequestMessage(request_ids=["0"]))
    queue.put_nowait(submission(35))
    queue.put_nowait(ShutdownRequestMessage())
    unread = submission(36)
    queue.put_nowait(unread)
    await asyncio.wait_for(engine._request_handler(), 2)
    assert seen == [*map(str, range(35)), "abort", "35"]
    assert batches == [32, 4, 2]
    assert engine._batch_scheduler.counts() == (38, 3, 0, 0)
    assert queue.get_nowait() is unread


async def test_cancel_in_ready_batch_never_submits_the_tail():
    queue: asyncio.Queue[object] = asyncio.Queue()
    engine = make_engine(queue)
    seen = []
    started = asyncio.Event()

    async def suspend(msg):
        seen.append(msg.request_id)
        started.set()
        await asyncio.Future()

    engine._handle_add_request = engine._handle_streaming_update = suspend
    for i in range(3):
        queue.put_nowait(submission(i))
    task = asyncio.create_task(engine._request_handler())
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen == ["0"]


async def test_native_chunk_batches_preserve_objects_and_recheck_after_error():
    engine = make_engine(asyncio.Queue())
    engine.stage_pools = [SimpleNamespace(final_output=True)]
    engine.output_async_queue = OutputQueueSink(Queue())
    engine.request_states = {key: OrchestratorRequestState(key, stage_submit_ts={0: 7.0}) for key in ("a", "b")}
    chunks = [SimpleNamespace(request_id="a", finished=False) for _ in range(35)]
    other = SimpleNamespace(request_id="b", finished=False)
    error = SimpleNamespace(request_id="a", finished=True, error="failed")

    async def fail(stage, output):
        assert output is error
        engine.request_states.pop(output.request_id)

    engine._handle_stage_error = fail
    await engine._handle_processed_outputs(0, 3, [*chunks, error, chunks[0], other])
    messages = engine.output_async_queue.drain(100)
    assert len(messages) == 36
    for message, original in zip(messages, [*chunks, other], strict=True):
        assert message.engine_outputs is original
        assert message.replica_id == 3 and message.stage_submit_ts == 7.0
        assert not message.finished and message.metrics is None
    assert engine._batch_scheduler.counts() == (0, 0, 36, 3)


async def test_bounded_sink_preserves_backpressure():
    engine = make_engine(asyncio.Queue())
    engine.stage_pools = [SimpleNamespace(final_output=True)]
    engine.output_async_queue = asyncio.Queue(maxsize=1)
    engine.request_states["a"] = OrchestratorRequestState("a")
    chunks = [SimpleNamespace(request_id="a", finished=False) for _ in range(2)]
    task = asyncio.create_task(engine._handle_processed_outputs(0, 0, chunks))
    await asyncio.sleep(0)
    assert not task.done()
    assert engine.output_async_queue.get_nowait().engine_outputs is chunks[0]
    await asyncio.wait_for(task, 2)
    assert engine.output_async_queue.get_nowait().engine_outputs is chunks[1]
    assert engine._batch_scheduler.counts() == (0, 0, 0, 0)
