# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


@pytest.fixture
def pipeline():
    extension = pytest.importorskip("vllm_omni_control")
    if not hasattr(extension, "Pipeline"):
        pytest.skip("requires the Rust pipeline extension")
    return extension.Pipeline([(0, []), (1, [0]), (3, [0]), (4, [3, 1])])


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
