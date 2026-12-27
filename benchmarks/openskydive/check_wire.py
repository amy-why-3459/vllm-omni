# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU integration for the checked bridge, with alternate instructions and no model measurements."""

import asyncio
import sys
from unittest.mock import AsyncMock

from desk import Desk
from fast_desktop import Desktop
from mini import Mini
from run_task import execute, state


async def main(kind):
    task = Desk(kind)
    fast = Desktop()

    def log(label, **kw):
        if label in ("execute", "observe", "rejected", "answer"):
            print(label, str(kw)[:300], flush=True)

    m = Mini(log, mock=True)
    m.intent_id = "initial"
    m.spoken_intent = True
    m.pending = ["initial"]
    m.send = AsyncMock()
    m.append = AsyncMock()
    if kind == "sum":
        instructions = "Open Calculator and calculate 86 plus 52"
        seq = [("open", "Calculator", ""), ("calculate", "86+52", ""), ("finish", "Finished", "")]
    elif kind == "switch":
        instructions = "Open Dictionary"
        seq = [("open", "Dictionary", ""), ("finish", "Dictionary opened", "")]
    else:
        instructions = "Type my name Alex into this form"
        seq = [("type", "Name", "Alex"), ("click", "Apple", ""), ("finish", "Entry added", "")]

    async def drain():
        a, t, v = seq.pop(0)
        cid = f"call_{len(seq)}"
        m.pending.append(cid)
        return [dict(id=cid, name="desktop", args=dict(action=a, target=t, text=v))]

    m.drain = drain
    try:
        await task.start()
        await fast.prepare(task.chrome)
        answer = await execute(task, m, instructions, log, fast, (task.apps, None))
        assert answer[0] == "done"
        if kind == "sum":
            assert (await state(task))[1] == "138"
        elif kind == "switch":
            assert "Dictionary" in (await state(task))[0]
        else:
            print("Single field edit", task.page.ops)
            assert [op["value"] for op in task.page.ops if op["op"] == "name"] == ["Alex"]
            assert task.page.state == {"name": "Alex", "fruit": "Apple"}, task.page.state
        print("PASS", kind)
    finally:
        if task.page:
            print("Final", task.page.ops, task.page.state)
        await fast.close()
        await task.close()


asyncio.run(main(sys.argv[1]))
