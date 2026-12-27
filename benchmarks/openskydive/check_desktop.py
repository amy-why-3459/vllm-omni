# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Driver integration checks use alternate requests. Never add them to the scored set."""

import asyncio
import sys

from desk import Desk
from fast_desktop import Desktop
from ground import View
from points import icon_centers
from run_task import inventory, state


async def exercise(name):
    app = Desk(name)
    fast = Desktop()
    try:
        await app.start()
        await fast.prepare(app.chrome)
        v = View(inventory(app.apps), "Check the active window")

        async def step(op, **kw):
            body, pic, stats = await fast.perform(op, kw, v.app)
            if op == "open":
                apps, _ = await app.run("print(computer.list_apps())")
                print("INVENTORY", inventory(apps), apps[:420], flush=True)
                v.app_list(inventory(apps))
            v.read(body)
            print(
                "STATUS",
                stats,
                "controls",
                len(v.items),
                "app",
                v.app,
                "display",
                v.display,
                "state",
                app.page.state if app.page else None,
                flush=True,
            )
            print(v.describe()[:1600], flush=True)
            return pic

        async def click(target):
            return await step("click", element=v.find(target))

        if name == "sum":
            await step("open", app_name="Calculator")
            await step("type", text="147+38", enter=True)
            assert v.display == "185", v.display
            assert (await state(app))[1] == "185"
        elif name == "switch":
            await step("open", app_name="Dictionary")
            assert "Dictionary" in (await state(app))[0]
        elif name == "form":
            await step("look")
            await step("type", element=v.find("Name", True), text="Nora")
            assert app.page.state.get("name") == "Nora"
            frame = await click("Cherry")
            assert app.page.state.get("fruit") == "Cherry"
            points = icon_centers(frame)
            print("icons", points)
            await step("click", at=points[0])
            assert app.page.state["starred"]
        elif name == "correction":
            await step("look")
            await step("click", element=next(x.n for x in v.items if x.label.startswith("Inbox ")))
            await asyncio.sleep(0.46)
            # Choose and then deselect a non-newsletter. Do not archive anything.
            for count in [1, 0]:
                await step(
                    "click",
                    element=next(x.n for x in v.items if "flat viewing" in x.label and x.role == "check box"),
                )
                await asyncio.sleep(0.39)
                assert len(app.page.state["selected"]) == count
            assert not app.page.state["archived"]
        elif name == "browse":
            await step("look")
            await click("Train times")
            await click("Hamburg")
            assert app.page.state.get("city") == "Hamburg"
            await click(next(e.label for e in v.items if "Thursday" in e.label))
            assert app.page.state.get("day", "").startswith("Thursday")
        else:
            await step("look")
            await click("Newsletters")
            await click("Select all")
            assert len(app.page.state.get("selected", [])) == 3
            await click("Select all")
            assert not app.page.state["selected"]
        print("VERIFIED", name)
    finally:
        await fast.close()
        await app.close()


asyncio.run(exercise(sys.argv[1]))
