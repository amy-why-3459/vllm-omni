# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Protocol tests run without a server and without desktop input."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from desk import Desk
from mini import Mini, Wire


def test_first_observation_before_click():
    async def run():
        received = []
        m = Mini(lambda *a, **kw: None)
        m.pending = ["c1", "c2"]
        m.spoken_intent = {"kind": "request"}
        m.intent_id = "c1"
        m.first = [{"id": "c2", "name": "open", "args": {"app_name": "Firefox"}}]
        m.send = AsyncMock(side_effect=lambda msg: received.append(msg["item"]))
        m.append = AsyncMock()
        m.drain = AsyncMock(return_value=[dict(id="c3", name="desktop", args={"action": "click", "target": "Search"})])
        apps = "app=12 'Google Chrome for Testing' (running) · 1 window 'Search page'"
        w = Wire(m, apps, "Click Search")
        tree = 'Window 0, App: "Google Chrome for Testing"\nTree: full\n123 web area Search page\n  472 button Search'
        await w.text(tree)
        r = await w.reply(1)
        assert [v["call_id"] for v in received] == ["c1", "c2"]
        assert "Search" in received[0]["output"] and "Not run" in received[1]["output"]
        assert r.calls[0]["name"] == "click"
        assert r.calls[0]["args"]["app"] == 12 and r.calls[0]["args"]["element"] == 472

    asyncio.run(run())


def test_handles_no_window():
    async def run():
        page = SimpleNamespace(start=lambda: None, url="http://127.0.0.1/")
        import os
        import tempfile
        from unittest.mock import patch

        import desk

        d = object.__new__(Desk)
        d.page = page
        d.run = AsyncMock(
            side_effect=[
                ("app=9 'Chromium' (running) · 0 windows", None),
                ("app=9 'Chromium' (running) · 1 window 'Example'", None),
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmp, "CHROME_PATH": "dummy", "HOME": tmp}),
            patch.object(desk.subprocess, "Popen"),
            patch.object(asyncio, "sleep", new=AsyncMock()),
        ):
            await d.start()
        assert "1 window" in d.apps

    asyncio.run(run())


def test_corrections_do_not_rewrite_exclusions():
    from ground import resolve_corrections

    apps = {"notes", "calendar"}
    assert resolve_corrections("Open Notes, no, Calendar.", apps) == "Open Calendar."
    assert resolve_corrections("add 27 and 123, sorry, 456", apps) == "add 27 and 456"
    assert resolve_corrections("Pick all. No, keep the red one.", apps) == "Pick all. No, keep the red one."


def test_reject_stale_ambiguous_and_disabled_elements():
    import pytest
    from ground import RefusedError, View

    view = View("app=0 'Chromium' (running) · 1 window 'Test'", "Click Proceed")
    view.read('Window 0, App: "Chromium"\nTree: full\n1 web area Sample\n  4 button (disabled) Save | 5 button Proceed')
    assert view.find("Proceed") == 5
    for label in ("Save", "#4", "17"):
        with pytest.raises(RefusedError):
            view.find(label)
    view.read('Window 0, App: "Chromium"\nTree: full\n1 web area Sample\n  10 button Proceed | 11 button Proceed')
    for label in ("Proceed", "#5"):
        with pytest.raises(RefusedError):
            view.find(label)
    assert view.find("#11") == 11


def test_open_targets_observed_browser_only():
    import pytest
    from ground import RefusedError, View

    v = View("app=17 'Google Chrome for Testing' (running) · 1 window 'Test'", "Use Chrome")

    def request(name):
        return dict(id="3", name="desktop", args=dict(action="open", target=name))

    assert v.bind(request("Chrome")) == {"id": "3", "name": "look", "args": {"app": 17}}
    with pytest.raises(RefusedError):
        v.bind(request("Terminal"))
    v.app_list("app=17 'Google Chrome for Testing' (running) · 0 windows")
    with pytest.raises(RefusedError):
        v.bind(request("Chrome"))


def test_numeric_grounding():
    import pytest
    from ground import RefusedError, View

    v = View("app=5 'Calculator' (running) · 1 window 'Calculator'", "Multiply 55 by 9, no 8")

    def call(expr):
        return dict(id="c3", name="desktop", args={"action": "calculate", "target": expr})

    assert v.bind(call("55 × 8"))["args"] == {
        "app": 5,
        "text": "55*8",
        "title": "calculate 55 × 8",
        "enter": True,
    }
    for expr in ("55*9", "55", "55;8", "55*8+1"):
        with pytest.raises(RefusedError):
            v.bind(call(expr))


def test_real_fixture_inventory_cannot_be_spoofed_by_text():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    d = object.__new__(Desk)
    d.allowed = set()
    d.window_names = set()
    d.session = SimpleNamespace(
        execute=AsyncMock(return_value={"content": [{"type": "text", "text": "app=0 'Chromium' (running) · 1 window"}]})
    )
    asyncio.run(d.run('app.read(view="both")'))
    assert not d.allowed
    asyncio.run(d.run("print(computer.list_apps())"))
    assert d.allowed == {0}


def test_natural_answer_requires_a_grounded_final_statement():
    from end_turn import terminal_answer
    from ground import View

    v = View("app=5 'Calculator' (running) · 1 window", "Multiply 7 by 4")
    v.display = "28"

    def answer(text, settled=True):
        return terminal_answer(text, v, settled=settled)

    assert answer("The result is 28.") is None
    v.performed.append("calculate 7*4")
    assert answer("The result is twenty-eight.") == "The result is twenty-eight."
    assert answer("The result is 28.", False) is None
    assert answer("The result is 27.") is None
    assert answer("Now I'll check whether the result is 28.") is None
    assert answer("The result is 28, and") is None
    v.error = "Not run"
    assert answer("The result is 28.") is None


def test_full_label_selection_and_protected_input():
    import pytest
    from ground import RefusedError, View

    v = View("app=1 'Chromium' (running) · 1 window", "Choose an item")
    v.read(
        'Window 0, App: "Chromium"\nTree: full\n1 web area Test\n  8 button Inbox 7, '
        'Value: Inbox | 9 button Inbox\n  10 text field Name, Value: ""\n  11 text '
        "field PIN, Protected: true"
    )
    assert v.find("#8 button Inbox 7 Inbox") == 8
    assert v.find("#9 button Inbox") == 9
    assert v.find("Name") == v.find("#10", True) == 10
    for ref in ("Inbox", "#9 button Inbox 7 Inbox", "PIN", "#11", "#17 button Inbox"):
        with pytest.raises(RefusedError):
            v.find(ref)


def test_no_speculative_execution_while_tool_runs():
    async def run():
        m = Mini(lambda *a, **kw: None)
        m.spoken_intent = {"kind": "request"}
        m.pending = ["active"]
        m.send = AsyncMock()
        m.append = AsyncMock()

        async def drain():
            m.pending.append("early")
            return [dict(id="early", name="desktop", args={"action": "click", "target": "Submit"})]

        m.drain = drain
        await m.tool_started()
        m.append.assert_awaited_once_with()
        assert not m.send.called
        await m.feedback({"active": "current window"})
        out = [x.args[0]["item"] for x in m.send.await_args_list]
        assert [(x["call_id"], x["output"]) for x in out][0] == ("active", "current window")
        assert out[1]["call_id"] == "early" and "Not run" in out[1]["output"]
        assert not m.pending

    asyncio.run(run())


def test_only_matching_spoken_response_can_end_speech():
    async def run():
        m = Mini(lambda *a, **kw: None)
        m.pending = ["active"]
        frames = [
            {"type": "response.output_text.delta", "response_id": "spoken", "delta": "I will"},
            {"type": "response.done", "response": {"id": "tool", "status": "completed"}},
            {"type": "input_audio_buffer.processed"},
            {"type": "response.output_text.delta", "response_id": "spoken", "delta": " look."},
            {"type": "input_audio_buffer.processed"},
            {"type": "response.done", "response": {"id": "spoken", "status": "completed"}},
            {"type": "input_audio_buffer.processed"},
        ]
        m.recv = AsyncMock(side_effect=frames)
        m.send = AsyncMock()
        await m.tool_started()
        assert m.processed == 3 and m.response_complete
        assert not m.speaking
        assert m.pending == ["active"]

    asyncio.run(run())


def test_incomplete_response_does_not_end_task():
    async def run():
        m = Mini(lambda *a, **kw: None)
        m.n = 1
        m.recv = AsyncMock(
            side_effect=[
                {"type": "response.output_text.delta", "response_id": "s", "delta": "Done."},
                {"type": "response.done", "response": {"id": "s", "status": "cancelled"}},
                {"type": "input_audio_buffer.processed"},
            ]
        )
        await m.drain()
        assert not m.speaking and not m.response_complete and m.response_interrupted

    asyncio.run(run())


def test_web_answers_reject_plans_unrelated_claims_and_only_visible_text():
    from end_turn import terminal_answer
    from ground import View

    v = View("app=0 'Chromium' (running) · 1 window", "Review a folder")
    v.read('Window 0, App: "Chromium"\nTree: full\n1 web area Mail\n  2 button Projects\n  3 static text Empty')

    def answer(words):
        return terminal_answer(words, v, settled=True)

    assert answer("Projects is empty.") is None  # A matching word alone never suffices.
    v.performed.append("click Projects")
    assert answer("Projects is empty.") == "Projects is empty."
    assert answer("Projects is ready. I'll select everything now.") is None
    assert answer("The unrelated draft was sent.") is None
    assert answer("Projects is not yet finished.") is None


def test_explicit_exclusion_uses_live_row_and_stops_bulk_actions():
    import pytest
    from ground import RefusedError, View

    apps = "app=0 'Chromium' (running) · 1 window"
    v = View(apps, "Move the messages. Except for the one from Lake Tours.")
    v.has_image = True

    def read(state):
        v.read(
            (
                'Window 0, App: "Chromium"\nTree: full\n1 web area Messages\n  2 check box '
                "(off) Select all | 3 button Move\n  4 check box ("
            )
            + state
            + (
                ") Select Travel\n    5 static text Lake Tours\n  6 check box (off) Select "
                "Sports\n    7 static text Lake Tours East"
            )
        )

    def req(ref, action="click"):
        return v.bind(dict(id="1", name="desktop", args={"action": action, "target": ref}))

    read("off")
    assert "#4" in v.describe()
    for ref in ("#2", "#4"):
        with pytest.raises(RefusedError):
            req(ref)
    assert req("#6")["args"]["element"] == 6
    with pytest.raises(RefusedError):
        req("50,50", "click_at")
    read("on")
    with pytest.raises(RefusedError):
        req("#3")
    assert req("#4")["args"]["element"] == 4
    read("off")
    assert req("#3")["args"]["element"] == 3
    v.read(
        'Window 0, App: "Chromium"\nTree: full\n1 web area Messages\n  4 check box '
        "(off) Select Sports\n    5 static text Lake Tours East"
    )
    assert req("#4")["args"]["element"] == 4


def test_typing_request_offers_combined_action_and_never_supplies_text():
    import pytest
    from ground import RefusedError, View

    v = View("app=0 'Chromium' (running) · 1 window", "Enter my city in the form")
    v.read('Window 0, App: "Chromium"\nTree: full\n1 web area Form\n  6 text field City')
    assert "type" in v.describe()
    with pytest.raises(RefusedError):
        v.bind(dict(id="2", name="desktop", args={"action": "click", "target": "City"}))
    assert (
        v.bind(dict(id="2", name="desktop", args={"action": "type", "target": "City", "text": "Denver"}))["args"][
            "text"
        ]
        == "Denver"
    )


def test_dispatched_coordinate_with_no_observable_change_cannot_submit():
    import pytest
    from ground import RefusedError

    m = Mini(lambda *a, **kw: None)
    w = Wire(m, "app=0 'Chromium' (running) · 1 window", "Fill the fields and choose the icon")
    tree = (
        'Window 0, App: "Chromium"\nTree: full\n1 web area Form\n  6 text field City\n '
        ' 7 static text "enabled: no"\n  8 button Submit'
    )
    w.view.read(tree)
    w.view.has_image = True
    w.driver("app.click(at=p)", "click_at 400,500", "Action [dispatched]\n" + tree)
    assert not w.view.performed
    assert w.unconfirmed_point
    for action, ref in (("click", "Submit"), ("finish", "Done"), ("click_at", "400,500")):
        with pytest.raises(RefusedError):
            w.bind(dict(id="c1", name="desktop", args={"action": action, "target": ref}))
    w.driver(
        "app.click(at=p)",
        "click_at 600,500",
        "Action [dispatched]\n" + tree.replace("enabled: no", "enabled: yes"),
    )
    assert not w.unconfirmed_point
    assert w.bind(dict(id="c2", name="desktop", args={"action": "click", "target": "Submit"}))["args"]["element"] == 8
