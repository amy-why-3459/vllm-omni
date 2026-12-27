# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind a model action to a control in the latest real window. No reference tasks or oracle."""

import re
from dataclasses import dataclass

from openskydive_bridge.live_brain import _slimmed

APP = re.compile(r"app=(\d+) '([^']+)'( \(running\) · (\d+) windows?)?")
BROWSER = re.compile(r"(?:google chrome(?: for testing)?|chromium(?:-browser)?|chrome|browser)", re.I)
CONTROL = re.compile(
    r"^(\d+) (toggle button|button|check box|text field|radio button|link|static text|heading|combo box)"
    r"(?: \(([^)]*)\))? (.*)$"
)
VALUE = re.compile(r'\bValue: ("[^"]*"|[^,\n]+)')
DISPLAY = re.compile(r"(?m)^\s*\d+ (?:unknown \(text-input[^)]*\)|text field \([^)]*\)) Value: (.*)$")
MATH = re.compile(r"\s*[-+]?\d+(?:\.\d+)?(?:\s*[-+*/]\s*\d+(?:\.\d+)?)+\s*")


class RefusedError(ValueError):
    pass


def norm(value):
    return " ".join(str(value).strip(' "\t').casefold().split())


def resolve_corrections(words, available):
    # Limit automatic repairs to adjacent numeric or installed app alternatives.
    def repair(m):
        a, b = m.groups()
        if a.isdigit() and b.isdigit() or (norm(a) in available and norm(b) in available):
            return b
        return m.group()

    return re.sub(r"\b(\w+)[, ]+(?:no|sorry|i mean)[, ]+(\w+)\b", repair, words, flags=re.I)


@dataclass(frozen=True)
class Control:
    n: int
    role: str
    label: str
    state: str
    value: str

    def describe(self):
        flags = " ".join(f for f in self.state.split(", ") if f in ("off", "on", "disabled", "checked", "selected"))
        return f"#{self.n} {self.role} {self.label} {flags} {self.value}".strip()

    @property
    def enabled(self):
        return self.role not in ("static text", "heading") and "disabled" not in self.state


def controls(text):
    # Keep the driver's own numbers. Hidden descendants, window chrome and protected inputs are excluded.
    visible = _slimmed(text)
    web = re.search(r"(?m)^.*?\d+ web area\b", visible)
    if web:
        visible = visible[web.start() :]
    for item in re.split(r"\n| \| ", visible):
        m = CONTROL.match(item.strip())
        if not m or "Protected: true" in item:
            continue
        n, role, flags, rest = m.groups()
        label = re.split(r", (?:Description|Placeholder|Value|Secondary Actions|Labels for):", rest)[0].strip('" ')
        value = VALUE.search(rest)
        yield Control(int(n), role, label, flags or "", value[1].strip('"') if value else "")


class View:
    def __init__(self, apps, goal):
        self.available = {}
        self.running = {}
        self.active = None
        self.items = []
        self.display = None
        self.error = ""
        self.app_list(apps)
        self.goal = resolve_corrections(goal, self.available)
        self.performed = []
        self.has_image = False

    def app_list(self, text):
        self.available = {
            norm(n): n
            for _, n, _, _ in APP.findall(text)
            if norm(n) in ("calculator", "dictionary") or BROWSER.fullmatch(n)
        }
        self.running = {int(i): n for i, n, _, w in APP.findall(text) if w and int(w) > 0 and norm(n) in self.available}
        if self.active not in self.running:
            self.active = None
            self.items = []
            self.has_image = False
        if len(self.running) == 1:
            self.active = next(iter(self.running))

    def read(self, text):
        if text.startswith(("Not run", "ComputerUseError")):
            self.error = text.splitlines()[0][:240]
            return
        app = re.search(r'App: "([^"]+)"', text)
        if not app:
            return
        ids = [i for i, n in self.running.items() if norm(n) == norm(app[1])]
        if len(ids) != 1:
            return
        self.active = ids[0]
        if "Tree: unchanged" not in text:
            self.items = list(controls(text))
        entries = DISPLAY.findall(text)
        if entries:
            self.display = entries[0].strip().strip('"')

    @property
    def app(self):
        return self.running.get(self.active, "")

    @property
    def editing(self):
        return bool(re.search(r"\b(type|enter|fill|write)\b", self.goal, re.I)) and any(
            x.role == "text field" and x.enabled for x in self.items
        )

    def exclusions(self):
        """Match only a named exception and an adjacent visible record label.
        Rebuild this set on every read. Browser IDs can change after a click.
        """
        match = re.search(
            r"\b(?:keep|skip|exclude|except(?: for)?|leave out)\s+"
            r"(?:(?:the\s+)?(?:one|message|email|item)\s+(?:from|by|named)\s+)?"
            r"([^.,!?]+)[.!?]?\s*$",
            self.goal,
            re.I,
        )
        if not match:
            return []
        label = norm(match[1])
        rows = []
        for control, following in zip(self.items, self.items[1:]):
            if control.role == "check box" and following.role == "static text" and norm(following.label) == label:
                rows.append(control)
        return rows

    def check_target(self, index):
        control = next(x for x in self.items if x.n == index)
        if self.editing and control.role == "text field":
            raise RefusedError("Use type with this field and the requested text. It focuses the field automatically.")
        excluded = self.exclusions()
        if not excluded:
            return
        if control in excluded and "on" not in control.state.split(", "):
            raise RefusedError("The user explicitly excluded this row. Leave it unselected.")
        if norm(control.label) == "select all":
            raise RefusedError("Select only the requested rows. A row is explicitly excluded.")
        if any("on" in row.state.split(", ") for row in excluded) and control not in excluded:
            raise RefusedError("Deselect the excluded row before proceeding.")

    def describe(self):
        if self.active is None:
            return "No windows. Use open. Installed applications: " + ", ".join(self.available.values())
        head = [f"Current window: {self.app}. All actions use this window."]
        if norm(self.app) == "calculator":
            return (
                head[0]
                + f" Display: {self.display or '(empty)'}. Use calculate with a single whole arithmetic expression, "
                "including the operator. Do not click individual digits."
            )
        lines = []
        if self.editing:
            lines.append(
                "Use type directly for each text field with target=#number and text=value. "
                "No focus click is needed. If an icon has no number, locate it in the screenshot and use click_at."
            )
        for excluded in self.exclusions():
            lines.append(f"User exclusion: keep #{excluded.n} unselected. Do not use Select all.")
        for x in self.items:
            if x.role == "static text":
                if x.label and x.label not in ("-", "") and not (lines and x.label in lines[-1]):
                    lines.append("  " + x.label[:100])
            else:
                lines.append(x.describe())
        return "\n".join(head + lines)[:4100]

    def find(self, ref, typing=False):
        candidates = [x for x in self.items if x.enabled and (not typing or x.role == "text field")]
        label = norm(ref)
        annotated = re.fullmatch(r"#(\d+) (.+)", label)
        if annotated:
            # Some calls repeat the entire row. Require both a live ID and the
            # matching label, never reinterpret a stale ID by itself.
            found = [
                x
                for x in candidates
                if x.n == int(annotated[1])
                and (
                    norm(x.describe()) == label
                    or norm(x.label) == annotated[2]
                    or norm(x.role + " " + x.label) == annotated[2]
                )
            ]
        elif re.fullmatch(r"#?\d+", label):
            found = [x for x in candidates if x.n == int(label.lstrip("#"))]
        else:
            found = [
                x
                for x in candidates
                if label and label in (norm(x.label), norm(x.value) if x.role != "text field" else "")
            ]
            if not found and label:
                found = [x for x in candidates if norm(x.label).startswith(label + " ")]
        if len(found) != 1:
            raise RefusedError("Choose one enabled control shown now. No unique match for " + repr(ref))
        return found[0].n

    def bind(self, call):
        if call["name"] != "desktop":
            raise RefusedError("Intent received already. Use desktop for one action.")
        raw = call["args"]
        name = norm(raw.get("action", ""))
        target = str(raw.get("target", "")).strip()
        value = str(raw.get("text", "")).strip()
        if name == "finish":
            if not self.performed:
                raise RefusedError("No desktop action has succeeded yet.")
            if norm(self.app) == "calculator" and re.search(r"\d", self.goal) and not self.display:
                raise RefusedError("Display is empty. Enter the expression first.")
            return dict(id=call["id"], name="finish", args={"answer": value or target or "Done."})
        args = {"title": (name + " " + target)[:95]}
        if name == "open":
            title = norm(target or value)
            if BROWSER.fullmatch(title):
                ids = [i for i, n in self.running.items() if BROWSER.fullmatch(n)]
                if len(ids) != 1:
                    raise RefusedError("No unique shared browser.")
                return dict(id=call["id"], name="look", args={"app": ids[0]})
            if title not in self.available or not re.search(r"\b" + re.escape(title) + r"\b", self.goal, re.I):
                raise RefusedError("Only open an installed app explicitly named in the final instruction.")
            args["app_name"] = self.available[title]
        elif self.active is None:
            raise RefusedError("Open the requested application first.")
        else:
            args["app"] = self.active
            if name in ("click_at", "key", "type_enter") and self.exclusions():
                raise RefusedError("Use named controls when a row must be excluded.")
            if name == "click":
                args["element"] = self.find(target)
                self.check_target(args["element"])
            elif name == "click_at":
                m = re.fullmatch(r"\[?\s*(\d+)\s*,\s*(\d+)\s*\]?", target)
                if not self.has_image or not m or max(map(int, m.groups())) > 1000:
                    raise RefusedError("Need coordinates x,y on current screen, 0 to 1000.")
                name = "click"
                args["at"] = list(map(int, m.groups()))
            elif name == "calculate" or (name in ("type", "type_enter") and norm(self.app) == "calculator"):
                expr = (
                    (value or target).replace(" ", "").replace("×", "*").replace("÷", "/").replace("−", "-").rstrip("=")
                )
                if norm(self.app) != "calculator" or not MATH.fullmatch(expr):
                    raise RefusedError("Use the open calculator and a complete mathematical expression.")
                # Never substitute numerical operands from the benchmark or execute generated Python.
                numbers = re.findall(r"\d+(?:\.\d+)?", self.goal.replace(",", ""))
                if numbers and sorted(numbers) != sorted(re.findall(r"\d+(?:\.\d+)?", expr)):
                    raise RefusedError("Operands differ from the corrected instruction. Recheck all numbers.")
                args.update(text=expr, enter=True)
                name = "type"
            elif name in ("type", "type_enter"):
                args.update(element=self.find(target, True), text=value, enter=name == "type_enter")
                name = "type"
            elif name == "key":
                args.update(key=target or value)
            elif name != "look":
                raise RefusedError("Unknown action. Choose a listed desktop action.")
        return dict(id=call["id"], name=name, args=args)
