# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small X11/AT-SPI driver for one private Xvfb test window.

LiveBrain has already translated and checked the proposed tool. Accept only its
typed action, resolve against the latest observed controls, and read the real
window after dispatch. No task names, fixture data or general code execution.
"""

import asyncio
import base64
import io
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import gi
from field_input import paste
from PIL import Image
from Xlib import XK, X, display
from Xlib.ext import xtest

gi.require_version("Atspi", "2.0")
from gi.repository import Atspi, GLib  # noqa: E402


class UnavailableError(RuntimeError):
    pass


class ReplanError(UnavailableError):
    """A pre-dispatch observation invalidated the command. No input was sent."""


def isolated_display():
    root = Path(os.environ.get("ABASE", "/nonexistent")) / "desktop"
    run = Path(os.environ.get("DENV", "/nonexistent"))
    if not (
        run.is_dir()
        and run.resolve().parent == root.resolve()
        and run.name.startswith("run-")
        and str(run) == os.environ.get("HOME")
        and str(run / "xauth") == os.environ.get("XAUTHORITY")
        and re.fullmatch(r":[1-9]\d{3,4}", os.environ.get("DISPLAY", ""))
    ):
        raise UnavailableError("The fast driver requires a private run.sh display")


def only(values, what):
    if len(values) != 1:
        raise UnavailableError("Missing or ambiguous " + what)
    return values[0]


def application(name):
    binaries = {"Calculator": "gnome-calculator", "Dictionary": "gnome-dictionary"}
    if name not in binaries:
        raise UnavailableError("Application outside the isolated desktop")
    return binaries[name]


def label(s):
    return " ".join(str(s or "").split()).replace(" | ", " ¦ ")[:300]


@dataclass(frozen=True)
class Binding:
    pid: int
    xid: int
    width: int
    height: int
    app: str


def check_binding(old, new):
    if old != new:
        raise UnavailableError("Window changed since the observation")


def check_point(point, width, height):
    if len(point) != 2 or not (0 <= point[0] < width and 0 <= point[1] < height):
        raise UnavailableError("Point outside the observed window")


class References:
    """Keep IDs for live objects. Never rebind the ID of a disappeared object."""

    def __init__(self):
        self.prior = {}
        self.index = 0

    def start(self):
        self.current = {}

    def assign(self, path):
        if path in self.prior:
            index = self.prior[path]
        else:
            index = self.index
            self.index += 1
        self.current[path] = index
        return index

    def finish(self):
        self.prior = self.current


ROLES = {
    "push button": "button",
    "toggle button": "toggle button",
    "check box": "check box",
    "radio button": "radio button",
    "entry": "text field",
    "link": "link",
    "static": "static text",
    "heading": "heading",
    "combo box": "combo box",
}
STATE = Atspi.StateType


def state(a, which):
    return a.get_state_set().contains(which)


def walk(node, depth=0):
    if depth > 40 or not node:
        return
    yield node
    if node.get_role_name() == "password text":
        return
    for i in range(node.get_child_count()):
        yield from walk(node.get_child_at_index(i), depth + 1)


def document_nodes(frame, ids):
    # Preserve initial tree numbering without exposing browser chrome that
    # occurs before *or after* the document in the accessibility tree.
    for node in walk(frame):
        if node.get_role_name() == "document web" and state(node, STATE.SHOWING):
            yield from walk(node)
            return
        ids.assign(node.path)


def flush_events():
    context = GLib.MainContext.default()
    for _ in range(256):
        if not context.pending():
            break
        context.iteration(False)


def equivalent_target(before, after, expected, targets):
    """Only a unique, unchanged control in an otherwise identical view may move."""

    def rows(s):
        return [line.partition(" ")[2] for line in s.splitlines()]

    role, name = expected
    if not name or rows(before) != rows(after):
        raise UnavailableError("Visible state changed during refresh")
    return only([node for node, r, n in targets.values() if (r, n) == (role, name)], "replacement control")


def usable(node, role, name):
    try:
        return (
            not state(node, STATE.DEFUNCT)
            and node.get_role_name() == role
            and label(node.get_name()) == name
            and all(state(node, s) for s in (STATE.SHOWING, STATE.ENABLED, STATE.SENSITIVE))
        )
    except GLib.Error:
        return False


class XWindow:
    def __init__(self, chrome):
        isolated_display()
        self.d = display.Display()
        self.root = self.d.screen().root
        if not self.d.has_extension("XTEST"):
            raise UnavailableError("XTEST is required by the isolated test desktop")
        self.process = chrome
        self.spawned = None
        self.app = None
        self.last = None
        self.frame = None
        self.document = None
        self.targets = {}
        self.ids = References()
        self.last_text = ""
        Atspi.set_timeout(200, 200)
        if Atspi.init() != 0:
            raise UnavailableError("Could not initialize AT-SPI")
        self.desktop = Atspi.get_desktop(0)

    def close(self):
        if self.spawned and self.spawned.poll() is None:
            self.spawned.terminate()
            try:
                self.spawned.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.spawned.kill()
                self.spawned.wait()
        self.d.close()
        Atspi.exit()

    def binding(self):
        if self.process is None or self.process.poll() is not None:
            raise UnavailableError("Application is no longer running")

        def attr(w, key):
            p = w.get_full_property(self.d.intern_atom(key), X.AnyPropertyType)
            if p is None or not len(p.value):
                raise UnavailableError("Missing " + key)
            return int(p.value[0])

        xid = attr(self.root, "_NET_ACTIVE_WINDOW")
        if not xid:
            raise UnavailableError("No active window")
        win = self.d.create_resource_object("window", xid)
        pid = attr(win, "_NET_WM_PID")
        if pid != self.process.pid or win.get_attributes().map_state != X.IsViewable:
            raise UnavailableError("The active window does not belong to our process")
        size = win.get_geometry()
        self.win = win
        return Binding(pid, xid, size.width, size.height, self.app)

    def locate(self):
        flush_events()
        current = self.binding()
        if self.last:
            check_binding(self.last, current)
        if self.frame is None:
            apps = [self.desktop.get_child_at_index(i) for i in range(self.desktop.get_child_count())]
            app = only([x for x in apps if x and x.get_process_id() == current.pid], "AT-SPI process")
            frames = [app.get_child_at_index(i) for i in range(app.get_child_count())]
            self.frame = only(
                [f for f in frames if f and f.get_role_name() in ("frame", "window") and state(f, STATE.SHOWING)],
                "visible frame",
            )
        if state(self.frame, STATE.DEFUNCT) or not state(self.frame, STATE.SHOWING):
            raise UnavailableError("AT-SPI frame closed")
        return current

    def observe(self):
        current = self.locate()
        self.ids.start()
        targets = {}
        rows = []
        web = self.spawned is None
        in_doc = not web
        # Enumerate in tree order, including structural elements. Drop browser
        # controls outside the visible document. Text-only nodes cannot act.
        if self.document and not state(self.document, STATE.DEFUNCT):
            nodes = walk(self.document)
            for p, idx in self.ids.prior.items():
                if idx < self.ids.prior.get(self.document.path, 0):
                    self.ids.current[p] = idx
        else:
            nodes = document_nodes(self.frame, self.ids) if web else walk(self.frame)
        for node in nodes:
            idx = self.ids.assign(node.path)
            role = node.get_role_name()
            if web and role == "document web" and state(node, STATE.SHOWING):
                self.document = node
                in_doc = True
                rows.append(f"{idx} web area " + label(node.get_name()))
                continue
            if not in_doc or role not in ROLES and role != "editbar":
                continue
            if not state(node, STATE.SHOWING) or state(node, STATE.DEFUNCT):
                continue
            if web and self.document and node.get_application().get_process_id() != current.pid:
                raise UnavailableError("Document process changed")
            if role == "editbar" and not web:
                rows.append(f'{idx} unknown (text-input) Value: "' + label(node.get_text(0, -1)) + '"')
                continue
            text = label(node.get_name())
            if role == "static":
                if text:
                    rows.append(f"{idx} static text {text}")
                continue
            if role == "heading" and node.get_child_count():
                continue
            flags = []
            if not state(node, STATE.ENABLED) or not state(node, STATE.SENSITIVE):
                flags.append("disabled")
            if role in ("toggle button", "check box", "radio button"):
                flags.append("on" if state(node, STATE.CHECKED) or state(node, STATE.PRESSED) else "off")
            suffix = ""
            if role == "entry":
                suffix = ', Value: "' + label(node.get_text(0, -1)) + '"'
            elif role == "push button" and node.get_child_count():
                child = node.get_child_at_index(0)
                if child and child.get_role_name() == "static" and child.get_name():
                    suffix = ", Value: " + label(child.get_name())
            flags = " (" + ", ".join(flags) + ")" if flags else ""
            rows.append(f"{idx} {ROLES[role]}{flags} {text}{suffix}")
            if role != "heading":
                targets[idx] = (node, role, text)
        if web and (not in_doc or not targets):
            raise UnavailableError("No visible document controls")
        self.ids.finish()
        self.targets = targets
        self.last = current
        return "\n".join(rows)

    def capture(self):
        current = self.binding()
        check_binding(self.last, current)
        w, h = current.width, current.height
        image = self.win.get_image(0, 0, w, h, X.ZPixmap, 0xFFFFFFFF)
        if not image or len(image.data) != 4 * w * h:
            raise UnavailableError("Window pixels unavailable")
        bitmap = Image.frombytes("RGB", (w, h), image.data, "raw", "BGRX")
        out = io.BytesIO()
        bitmap.save(out, "JPEG", quality=89)
        return base64.b64encode(out.getvalue()).decode()

    def click(self, x, y):
        cur = self.binding()
        check_binding(self.last, cur)
        check_point((x, y), cur.width, cur.height)
        p = self.root.translate_coords(self.win, x, y)
        xtest.fake_input(self.d, X.MotionNotify, x=p.x, y=p.y)
        self.d.sync()
        cursor = self.win.query_pointer()
        if not cursor.same_screen or abs(cursor.win_x - x) > 1 or abs(cursor.win_y - y) > 1:
            raise UnavailableError("Pointer no longer in the observed window")
        check_binding(cur, self.binding())
        xtest.fake_input(self.d, X.ButtonPress, 1)
        xtest.fake_input(self.d, X.ButtonRelease, 1)
        self.d.sync()

    def keys(self, chars, enter=False):
        plan = []
        for symbol in [ord(c) for c in chars] + ([XK.XK_Return] if enter else []):
            choices = [(code, slot) for code, slot in self.d.keysym_to_keycodes(symbol) if slot in (0, 1)]
            if not choices:
                raise UnavailableError("Key not on current keyboard")
            plan.append(choices[0])
        shift = self.d.keysym_to_keycode(XK.XK_Shift_L)
        check_binding(self.last, self.binding())
        for code, upper in plan:
            if upper:
                xtest.fake_input(self.d, X.KeyPress, shift)
            xtest.fake_input(self.d, X.KeyPress, code)
            xtest.fake_input(self.d, X.KeyRelease, code)
            if upper:
                xtest.fake_input(self.d, X.KeyRelease, shift)
        self.d.sync()

    def dispatch(self, action, args):
        check_binding(self.last, self.locate())
        if action == "click" and "at" in args:
            x, y = args["at"]
            if not (0 <= x <= 1000 and 0 <= y <= 1000):
                raise UnavailableError("Invalid normalized coordinates")
            self.click(round(x * (self.last.width - 1) / 1000), round(y * (self.last.height - 1) / 1000))
            return
        if "element" in args:
            match = self.targets.get(args["element"])
            if not match:
                raise UnavailableError("Stale control")
            node, role, name = match
            if not usable(node, role, name):
                # A redraw can recreate every accessibility object. No input
                # has been sent. Recheck the full visible view and uniqueness.
                if not name or sum((r, n) == (role, name) for _, r, n in self.targets.values()) != 1:
                    raise ReplanError("Ambiguous original control")
                refreshed = self.observe()
                try:
                    node = equivalent_target(self.last_text, refreshed, (role, name), self.targets)
                except UnavailableError as exc:
                    raise ReplanError(str(exc)) from exc
                if not usable(node, role, name):
                    raise ReplanError("Control remains stale or disabled")
                self.last_text = refreshed
                self.refreshed = True
            if action == "type" and role != "entry":
                raise UnavailableError("Not an editable text field")
            rect = node.get_extents(Atspi.CoordType.SCREEN)
            if rect.width < 1 or rect.height < 1:
                raise UnavailableError("No control bounds")
            origin = self.root.translate_coords(self.win, 0, 0)
            self.click(rect.x + rect.width // 2 - origin.x, rect.y + rect.height // 2 - origin.y)
            if action == "click":
                return
            deadline = time.monotonic() + 0.35
            while not state(node, STATE.FOCUSED):
                if time.monotonic() >= deadline:
                    raise UnavailableError("Focus not confirmed after click")
                time.sleep(0.008)
                flush_events()
        elif action != "type" or self.app != "Calculator":
            raise UnavailableError("No supported target")
        if action == "type" and "element" in args:

            def focused():
                check_binding(self.last, self.binding())
                if state(node, STATE.DEFUNCT) or not state(node, STATE.FOCUSED):
                    raise UnavailableError("Field lost focus")

            if node.get_text(0, -1):
                raise UnavailableError("Refusing to overwrite a populated field")

            # One edit prevents multiple application callbacks arriving out of order.
            def confirmed():
                flush_events()
                return node.get_text(0, -1) == args["text"]

            paste(self.d, self.root, args["text"], focused, confirmed)
            deadline = time.monotonic() + 0.45
            while node.get_text(0, -1) != args["text"]:
                if time.monotonic() >= deadline:
                    raise UnavailableError("Text did not match after paste")
                time.sleep(0.01)
                flush_events()
            if args.get("enter"):
                focused()
                self.keys("", True)
        elif action == "type":
            self.keys(args["text"], args.get("enter", False))
        else:
            raise UnavailableError("Unknown desktop operation")

    def perform(self, action, args, app_name):
        start = time.monotonic()
        self.refreshed = False
        if action == "open":
            if self.process is not None:
                raise UnavailableError("Cannot replace an active test window")
            name = args["app_name"]
            self.process = self.spawned = subprocess.Popen(
                [application(name)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            self.app = name
        elif self.app is None:
            if action != "look" or not re.fullmatch(
                r"(?:Chromium(?:-browser)?|Google Chrome(?: for Testing)?)", app_name
            ):
                raise UnavailableError("A browser observation must come first")
            self.app = app_name
        elif self.app != app_name:
            raise UnavailableError("Application mismatch")
        dispatched = action not in ("look", "open")
        refresh_reason = ""
        if dispatched:
            try:
                self.dispatch(action, args)
            except ReplanError as exc:
                # Only the checks before the first input can request replanning.
                # Do not mark the action as dispatched or replay it.
                refresh_reason = str(exc)
                dispatched = False
        sent = time.monotonic()
        deadline = sent + (3.0 if not self.last else 0.95)
        previous = None
        reads = 0
        if dispatched:
            time.sleep(0.035)
        while True:
            try:
                # A newly mapped GTK frame can resize during its initial layout.
                # Only refresh the initial read. Never replay an input or carry
                # coordinates across the resize.
                text = self.observe()
                if self.app == "Calculator" and "text-input" not in text:
                    raise UnavailableError("Window still opening")
                # The accessibility tree can change *during* traversal. A single
                # read could mix an old list with a new status line. Require two
                # consecutive matching reads after an action, including IDs.
                reads += 1
                now = time.monotonic()
                ready = not dispatched or text != self.last_text or now - sent >= 0.32
                needs_confirmation = dispatched or bool(refresh_reason) or action == "open"
                if ready and (not needs_confirmation or text == previous):
                    image = self.capture()
                    break
                if now >= deadline:
                    raise UnavailableError("Window did not settle after the action")
                previous = text
            except GLib.Error:
                previous = None
                # A re-render can retire nodes during traversal. Retry just the
                # observation, never an action whose effect may already exist.
                if time.monotonic() >= deadline:
                    raise
                self.document = None
                if self.frame:
                    self.frame.clear_cache()
            except UnavailableError:
                if action != "open" or time.monotonic() >= deadline:
                    raise
                previous = None
                self.last = self.frame = None
                self.targets.clear()
            time.sleep(0.025)
        self.last_text = text
        prefix = "Action [dispatched]: input sent. Verify the observed result.\n" if dispatched else ""
        prefix += f'Window 0, App: "{self.app}"\nImage: Window 0\nTree: full\n'
        detail = {
            "driver": "private-x11-atspi",
            "refreshed": self.refreshed,
            "reads": reads,
            "not_sent": refresh_reason,
            "action": action,
            "dispatch_s": round(sent - start, 4),
            "read_s": round(time.monotonic() - sent, 4),
        }
        return prefix + text + f"\nImage: window {self.last.width}x{self.last.height} px", image, detail


class Desktop:
    """Serialize all native work on one thread while the realtime stream advances."""

    def __init__(self):
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.native = None

    async def prepare(self, chrome):
        self.native = await asyncio.get_running_loop().run_in_executor(self.worker, XWindow, chrome)

    async def perform(self, action, args, app):
        return await asyncio.get_running_loop().run_in_executor(self.worker, self.native.perform, action, args, app)

    async def close(self):
        if self.native is not None:
            await asyncio.get_running_loop().run_in_executor(self.worker, self.native.close)
        self.worker.shutdown()
