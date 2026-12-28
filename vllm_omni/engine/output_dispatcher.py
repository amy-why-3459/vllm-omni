# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Wait for stage output, replica membership changes, or shutdown."""

import asyncio
import time
from collections import deque
from typing import Any

from vllm_omni.native_control import control

StageOutput = tuple[float, str, int, int, Any]
DispatchTick = tuple[bool, bool, bool, StageOutput | None, int]


class _PythonDispatcher:
    def __init__(self, interval: float):
        self.interval = interval
        self.deadline = time.monotonic() + interval
        self.queue: deque[StageOutput] = deque()
        self.membership = False
        self.stopped = False
        self.loop = asyncio.get_running_loop()
        self.wake = asyncio.Event()

    def push(self, output: StageOutput) -> int:
        self.queue.append(output)
        self.wake.set()
        return len(self.queue)

    def membership_changed(self) -> None:
        self.loop.call_soon_threadsafe(self._on_membership)

    def _on_membership(self) -> None:
        self.membership = True
        self.wake.set()

    def stop(self) -> None:
        self.stopped = True
        self.wake.set()

    def poll(self) -> DispatchTick | None:
        now = time.monotonic()
        timer = now >= self.deadline
        reconcile = self.membership or timer
        if not (self.stopped or reconcile or self.queue):
            return None
        idle = timer and not self.membership and not self.queue
        if reconcile:
            self.deadline = now + self.interval
        self.membership = False
        output = self.queue.popleft() if self.queue and not self.stopped else None
        return self.stopped, reconcile, idle, output, len(self.queue)

    async def wait(self) -> None:
        # Only the event-loop thread mutates the queue and this event.
        self.wake.clear()
        try:
            await asyncio.wait_for(self.wake.wait(), max(0.0, self.deadline - time.monotonic()))
        except asyncio.TimeoutError:
            pass


class OutputDispatcher:
    def __init__(self, shutdown: asyncio.Event, interval: float):
        self.queue = control.StageDispatcher(interval) if control is not None else _PythonDispatcher(interval)
        self._shutdown_task = asyncio.create_task(self._watch_shutdown(shutdown), name="orch-shutdown-wait")

    async def _watch_shutdown(self, shutdown: asyncio.Event) -> None:
        await shutdown.wait()
        self.queue.stop()

    async def next(self) -> DispatchTick:
        # Give the readers and shutdown watcher a turn even with queued output.
        await asyncio.sleep(0)
        while (tick := self.queue.poll()) is None:
            await self.queue.wait()
        return tick

    async def close(self) -> None:
        self._shutdown_task.cancel()
        await asyncio.gather(self._shutdown_task, return_exceptions=True)
