# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""No real desktop or model is needed for the safety and timing contracts."""

import fast_desktop as fast
import pytest


def test_private_display_required(monkeypatch):
    monkeypatch.delenv("DENV", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    with pytest.raises(RuntimeError):
        fast.isolated_display()


def test_two_windows_and_stale_elements_are_rejected():
    assert fast.only([123], "pid") == 123
    for options in ([], [12, 13]):
        with pytest.raises(fast.UnavailableError):
            fast.only(options, "pid")
    snap = fast.Binding(42, 13, 200, 300, "a")
    for attribute, value in (("pid", 43), ("xid", 14), ("width", 199), ("height", 250), ("app", "b")):
        with pytest.raises(fast.UnavailableError):
            fast.check_binding(snap, fast.Binding(**(vars(snap) | {attribute: value})))
    fast.check_binding(snap, snap)


def test_controls_do_not_alias_after_removal():
    ids = fast.References()
    ids.start()
    assert ids.assign("/one") == 0
    assert ids.assign("/two") == 1
    ids.finish()
    ids.start()
    assert ids.assign("/two") == 1
    assert ids.assign("/new") == 2
    ids.finish()
    ids.start()
    assert ids.assign("/one") == 3


def test_gate_rejects_wrong_app_and_bad_pixels():
    for p in [(-1, 1), (1, -2), (15, 0), (0, 12)]:
        with pytest.raises(fast.UnavailableError):
            fast.check_point(p, 15, 12)
    fast.check_point((14, 11), 15, 12)
    for action in ["File Manager", "Terminal", "calculator;extra"]:
        with pytest.raises(fast.UnavailableError):
            fast.application(action)
    assert fast.application("Calculator") == "gnome-calculator"


def test_unsupported_control_fails_closed():
    assert fast.label("hello\n#8 button Submit\tWorld") == "hello #8 button Submit World"
    assert fast.label("x | 2 button Inject") == "x ¦ 2 button Inject"
    assert "password text" not in fast.ROLES


def test_bind_once_and_check_exact_action():
    from types import SimpleNamespace

    from run_task import authorized_step, live_brain

    proposal = {"name": "click", "args": {"app": 7, "element": 26}}
    w = SimpleNamespace(bound={"c": proposal}, view=SimpleNamespace(active=7), last_size=(800, 650))
    code = live_brain.translate("click", proposal["args"], w.last_size)["code"]
    assert authorized_step(w, "c", code) == ("click", proposal["args"])
    with pytest.raises(fast.UnavailableError):
        authorized_step(w, "c", code)
    w.bound["d"] = proposal
    with pytest.raises(fast.UnavailableError):
        authorized_step(w, "d", code.replace("26", "27"))
    with pytest.raises(fast.UnavailableError):
        authorized_step(w, "e", 'app = computer.app(8)\napp.read(view="both", full=True)')
    assert authorized_step(w, "e", 'app = computer.app(7)\napp.read(view="both", full=True)') == (
        "look",
        {"app": 7},
    )


def test_inventory_canonical_name_has_window():
    from ground import View
    from run_task import inventory

    v = View(
        inventory("[app=4 'gnome-calculator' (running) · 1 window 'Calculator',\n app=3 'Dictionary']"),
        "Perform arithmetic",
    )
    assert v.active == 4 and v.app == "Calculator"


def test_launch_resize_never_replays_a_write():
    from types import SimpleNamespace
    from unittest.mock import Mock

    v = object.__new__(fast.XWindow)
    v.process = SimpleNamespace()
    v.app = "Calculator"
    v.last = fast.Binding(42, 12, 300, 400, "Calculator")
    v.last_text = "old"
    v.dispatch = Mock()
    v.observe = Mock(return_value="text-input state changed")
    v.capture = Mock(side_effect=fast.UnavailableError("resized"))
    with pytest.raises(fast.UnavailableError):
        v.perform("type", {"text": "52+43"}, "Calculator")
    v.dispatch.assert_called_once()


def test_browser_chrome_is_never_a_target(monkeypatch):
    from unittest.mock import Mock

    def fake(path, role, children=()):
        n = Mock(path=path)
        n.get_role_name.return_value = role
        n.get_child_count.return_value = len(children)
        n.get_child_at_index.side_effect = children.__getitem__
        return n

    monkeypatch.setattr(fast, "state", lambda node, which: True)
    page = fake("page", "document web", [fake("inside", "push button")])
    root = fake("root", "frame", [fake("before", "entry"), page, fake("after", "push button")])
    ids = fast.References()
    ids.start()
    assert [node.path for node in fast.document_nodes(root, ids)] == ["page", "inside"]
    assert ids.assign("page") == 2


def test_rebind_requires_unchanged_state_and_unique_label():
    a = "5 check box (off) item\n6 static text sender"
    b = "16 check box (off) item\n17 static text sender"
    key = ("check box", "item")
    targets = {16: ("new", *key)}
    assert fast.equivalent_target(a, b, key, targets) == "new"
    for bad in [b.replace("off", "on"), b.replace("sender", "another"), b + "\n18 button Send"]:
        with pytest.raises(fast.UnavailableError):
            fast.equivalent_target(a, bad, key, targets)
    for choices in ({}, {**targets, 15: ("duplicate", *key)}):
        with pytest.raises(fast.UnavailableError):
            fast.equivalent_target(a, b, key, choices)


def test_native_screenshot_is_encoded_only_once():
    import base64
    import io

    from mini import jpeg
    from openskydive_bridge.live_brain import picture_size
    from PIL import Image

    frame = Image.new("RGB", (72, 55), color="yellow")
    png = io.BytesIO()
    frame.save(png, "PNG")
    first = jpeg(base64.b64encode(png.getvalue()).decode())
    assert picture_size(first) == (72, 55)
    assert jpeg(first) == first
    assert Image.open(io.BytesIO(base64.b64decode(first))).format == "JPEG"


def test_clipboard_already_in_use_is_never_overwritten():
    from unittest.mock import Mock

    from field_input import paste

    d, root = Mock(), Mock()
    d.get_selection_owner.return_value = 1
    with pytest.raises(RuntimeError, match="in use"):
        paste(d, root, "test", Mock(), Mock())
    root.create_window.assert_not_called()


def test_consistent_observation_rejects_a_torn_read():
    from unittest.mock import Mock

    v = object.__new__(fast.XWindow)
    v.app = "Chromium"
    v.last = fast.Binding(42, 12, 300, 400, "Chromium")
    v.last_text = "items A B, 2"
    v.dispatch = Mock()
    v.capture = Mock(return_value="image")
    v.observe = Mock(side_effect=["items A B, 1", "items B, 1", "items B, 1"])
    text, _, stats = v.perform("click", {"element": 42}, "Chromium")
    assert "items B, 1" in text and "items A B" not in text
    assert stats["reads"] == 3 and not stats["not_sent"]
    v.dispatch.assert_called_once()
    v.capture.assert_called_once()


def test_replan_returns_new_view_but_never_replays_action():
    from unittest.mock import Mock

    v = object.__new__(fast.XWindow)
    v.app = "Chromium"
    v.last = fast.Binding(42, 12, 300, 400, "Chromium")
    v.last_text = "old selection"
    v.dispatch = Mock(side_effect=fast.ReplanError("stale"))
    v.capture = Mock(return_value="image")
    v.observe = Mock(return_value="new selection")
    text, _, stats = v.perform("click", {"element": 42}, "Chromium")
    assert "new selection" in text and "dispatched" not in text
    assert stats["not_sent"] == "stale" and stats["reads"] == 2
    v.dispatch.assert_called_once()
