# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import datetime
import os
import re
import subprocess
import tempfile
from pathlib import Path

from computer_use_mcp.session import ExecutionSession
from form_page import DryPage
from mail_page import MailPage
from trains_page import TrainsPage


class MailFixture(MailPage):
    def __init__(self, landing):
        super().__init__(1, landing)
        self.state = self.initial()

    def apply(self, op):
        with self._lock:
            self.ops.append(op)
            self.change(op)


def page_for(task):
    if task == "form":
        return DryPage()
    if task == "browse":
        return TrainsPage(datetime.date.today())
    if task in ("mail", "correction"):
        return MailFixture(task == "correction")


class Desk:
    def __init__(self, task):
        self.page = page_for(task)
        self.session = ExecutionSession(30000, allow_global_input=True)
        self.chrome = None
        self.allowed = set()
        self.window_names = set()

    async def start(self):
        if self.page:
            self.page.start()
            profile = tempfile.mkdtemp(dir=os.environ["XDG_RUNTIME_DIR"])
            self.chrome = subprocess.Popen(
                [
                    os.environ["CHROME_PATH"],
                    "--app=" + self.page.url,
                    "--user-data-dir=" + profile,
                    "--disable-infobars",
                    "--test-type",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                    "--force-renderer-accessibility",
                    "--password-store=basic",
                    "--disable-sync",
                    "--window-size=1050,800",
                    "--no-sandbox",
                    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                ],
                stdout=subprocess.DEVNULL,
                stderr=open(Path(os.environ["HOME"]) / "chrome.log", "w"),
            )
        for _ in range(20):
            self.apps, _ = await self.run("print(computer.list_apps())")
            if not self.page or re.search(
                r"'(?:Google Chrome(?: for Testing)?|Chromium(?:-browser)?)' \(running\) · [1-9]\d* window",
                self.apps,
                re.I,
            ):
                break
            await asyncio.sleep(0.4)
        else:
            raise RuntimeError("No browser found: " + self.apps)
        if self.page:
            await asyncio.sleep(1.2)

    async def run(self, code, title="Read"):
        out = await self.session.execute(code, title=title)
        body = "\n".join(x["text"] for x in out["content"] if x["type"] == "text")
        img = next((x["data"] for x in reversed(out["content"]) if x["type"] == "image"), None)
        if code != "print(computer.list_apps())":
            return body, img
        self.allowed.clear()
        self.window_names.clear()
        for idx, name in re.findall(r"app=(\d+) '([^']+)' \(running\) · [1-9]\d* window", body):
            if re.search("chrome|chromium|calculator|dictionary", name, re.I):
                self.allowed.add(int(idx))
                self.window_names.add(name)

        return body, img

    async def close(self):
        await self.session.close()
        if self.chrome:
            self.chrome.terminate()
            try:
                self.chrome.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.chrome.kill()
        if self.page:
            self.page.close()
