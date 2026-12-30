# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Wait for stage output, replica membership changes, or shutdown."""

import asyncio
from typing import Any

from vllm_omni.native_control import control


class OutputDispatcher:
    """Notify the Rust consumer on the stage clients' asyncio loop."""

    def __init__(self, shutdown: asyncio.Event, interval: float):
        self.queue = control.StageDispatcher(interval)
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._shutdown_task = asyncio.create_task(self._watch_shutdown(shutdown), name="orch-shutdown-wait")

    def push(self, output: tuple[float, str, int, int, Any]) -> int:
        depth = self.queue.push(output)
        self._wake.set()
        return depth

    def membership_changed(self) -> None:
        self.queue.membership_changed()
        self._loop.call_soon_threadsafe(self._wake.set)

    async def _watch_shutdown(self, shutdown: asyncio.Event) -> None:
        await shutdown.wait()
        self.queue.stop()
        self._wake.set()

    async def wait(self, remaining: float) -> None:
        # An output pushed since the last wait may already have been drained.
        # Recheck the Rust queue before installing a reconciliation timer.
        if not self._wake.is_set():
            timer = self._loop.call_later(remaining, self._wake.set)
            try:
                await self._wake.wait()
            finally:
                timer.cancel()
        self._wake.clear()

    @staticmethod
    async def yield_turn() -> None:
        await asyncio.sleep(0)

    async def close(self) -> None:
        self._shutdown_task.cancel()
        await asyncio.gather(self._shutdown_task, return_exceptions=True)
