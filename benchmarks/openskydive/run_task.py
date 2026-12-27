# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Isolated per-trial openSkydive voice + hands integration. Execute with run.sh."""

import ast
import asyncio
import json
import re
import sys
import time
import traceback
import wave
from pathlib import Path

from desk import Desk
from fast_desktop import Desktop, UnavailableError
from mini import Mini, Wire
from openskydive_bridge import code_check, gate, live_brain
from openskydive_bridge.live_voice import LiveVoice, VoiceHands
from spoken_tasks import QUIET_S, SENTENCES, Seen, judge

TOOLS = [
    {
        "type": "function",
        "function": {"name": "computer_use", "description": "", "parameters": {"type": "object"}},
    }
]
ROOT = Path(__file__).resolve().parent / "results"
ROOT.mkdir(exist_ok=True)


def guard(args, d):
    code = args["code"]
    if why := code_check.check(code):
        return str(why)
    for n in ast.walk(ast.parse(code)):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
            continue
        if n.func.attr == "app":
            target = ast.literal_eval(n.args[0])
            if target not in ("Calculator", "Dictionary") and target not in d.allowed:
                return f"outside allowed apps: {target}"
        elif n.func.attr == "press_key":
            if not re.fullmatch(
                r"(?i)(return|enter|escape|backspace|space|tab|left|right|up|down|[0-9+=*/.-])",
                ast.literal_eval(n.args[0]),
            ):
                return "unsupported key"
        elif n.func.attr == "type_text":
            if not re.fullmatch(r"[a-zA-Z0-9 .,+*/=()'−–-]{1,80}", ast.literal_eval(n.args[0])):
                return "unsupported text"
    if gate.needs_confirmation(args["title"], code) and not d.page:
        return "requires confirmation"
    return ""


def inventory(body):
    return "\n".join(
        re.sub(
            r"(?<=\x27)gnome-(calculator|dictionary)(?=\x27)",
            lambda m: m[1].title(),
            line.strip("[], "),
            flags=re.I,
        )
        for line in body.splitlines()
        if re.search(r"calculator|dictionary|chromium|chrome", line, re.I)
    )


async def state(d):
    apps, _ = await d.run("print(computer.list_apps())")
    opened = []
    display = ""
    for i, name in re.findall(r"app=(\d+) '([^']+)' \(running\) · [1-9]\d* window", apps):
        if "dictionary" in name.lower():
            opened.append("Dictionary")
        if "calculator" in name.lower():
            opened.append("Calculator")
            read, _ = await d.run(f'c=computer.app({int(i)})\nc.read(view="tree",full=True)')
            values = re.findall(r"(?m)^\s*\d+ (?:unknown \(text-input[^)]*\)|text field \([^)]*\)) Value: (.*)$", read)
            if values:
                display = values[0].strip().strip('"')
    return opened, display


def authorized_step(wire, cid, code):
    """Only dispatch the exact structured action translated and checked by LiveBrain."""
    proposal = wire.bound.pop(cid, None)
    if proposal is None:
        # LiveBrain can request its own read before the first model-controlled action.
        match = re.fullmatch(r'app = computer.app\((\d+)\)\napp.read\(view="both", (?:window=0, )?full=True\)', code)
        if match and int(match[1]) == wire.view.active:
            return "look", {"app": int(match[1])}
        raise UnavailableError("No checked action for this call")
    name, args = proposal["name"], proposal["args"]
    if name not in ("open", "look", "type", "click") or (name != "open" and args.get("app") != wire.view.active):
        raise UnavailableError("Action not supported on this window")
    translated = live_brain.translate(name, args, wire.last_size)["code"]
    if code != translated:
        raise UnavailableError("Approved command no longer matches the proposed action")
    return name, args


async def execute(d, m, goal, log, fast, inventory_snapshot):
    hist = [dict(role="user", content=goal)]
    w = Wire(m, inventory(d.apps), goal)
    b = live_brain.LiveBrain({}, wire=lambda: w, start=True)
    try:
        for _ in range(20):
            res = await b.ask(hist, TOOLS)
            if not res.calls:
                log("answer", text=res.text)
                return ("done" if res.text else "failed"), res.text
            for call in res.calls:
                assert call["name"] == "computer_use", call
                cid, args = call["id"], call["args"]
                code = args["code"]
                log("execute", title=args["title"], code=code[:260])
                if why := guard(args, d):
                    body, img = "Not run: " + why, None
                elif code == "print(computer.list_apps())":
                    if inventory_snapshot:
                        body, img = inventory_snapshot
                        inventory_snapshot = None
                    else:
                        body, img = await d.run(code, args["title"])
                else:
                    name, params = authorized_step(w, cid, code)
                    # The native driver uses a bounded read-after-dispatch in place
                    # of the generic half-second pause. No model-generated code runs.
                    async with asyncio.TaskGroup() as group:
                        action = group.create_task(fast.perform(name, params, w.view.app))
                        if cid in m.pending:
                            group.create_task(m.tool_started())
                    body, img, spans = action.result()
                    log("desktop_timing", **spans)
                    if spans["not_sent"]:
                        w.view.error = "Not run. The page changed. Use only updated controls shown now."
                if re.search(r'computer.app\(["\'](?:Calculator|Dictionary)["\']\)', code):
                    apps, _ = await d.run("print(computer.list_apps())")
                    b._list(inventory(apps))  # refresh Linux app IDs, which change on launch
                    w.view.app_list(inventory(apps))
                w.driver(code, args["title"], body)
                log("driver", body=body[:240], image=bool(img))
                hist.extend(
                    [
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": cid,
                                    "type": "function",
                                    "function": {"name": "computer_use", "arguments": json.dumps(args)},
                                }
                            ],
                        },
                        dict(role="tool", tool_call_id=cid, content=body),
                    ]
                )
                if img:
                    hist.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Image loaded from mcp: Image 1.1"},
                                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}},
                            ],
                        }
                    )
        return "limit", ""
    finally:
        await b.close()


async def trial(k):
    mock = k == "mock"
    path = ROOT / (k + ".json")
    if k not in ("mock", "smoke") and path.exists():
        raise RuntimeError("trial already recorded")
    with wave.open("data/" + ("smoke" if mock else k) + ".wav", "rb") as f:
        pcm = f.readframes(f.getnframes())
    d = Desk(k)
    fast = Desktop()
    t0 = time.monotonic()
    eos = None
    events = []
    requests = []
    out = {"task": k, "audio_s": len(pcm) / 32000, "events": events}

    def log(kind, **kw):
        ev = {"event": kind, "t": round(time.monotonic() - (eos or t0), 4), **kw}
        events.append(ev)
        print(json.dumps(ev, ensure_ascii=False, default=str), flush=True)

    def emit(ev):
        log(ev.type, **ev.fields)
        if ev.type == "voice_request" and ev.fields.get("submit"):
            requests.append(ev.fields["text"])

    def never():
        return False

    h = VoiceHands(
        never,
        lambda: "No running task.",
        never,
        never,
        lambda: asyncio.sleep(0),
        lambda text: asyncio.sleep(0, result=False),
        never,
        never,
    )
    m = Mini(log, mock)
    v = LiveVoice(lambda: m, h, emit, spotter=None, reply_timeout_s=80, cap_usd_per_hour=100)
    try:
        await d.start()
        await fast.prepare(d.chrome)
        log("prepared", apps=inventory(d.apps))
        await m.connect()
        v.provider = m.name
        v.turn_on()
        v.set_sound(False)
        await asyncio.gather(*filter(None, [v._loading]))
        await v.speech_start()
        t0 = time.monotonic()
        for i in range(0, len(pcm), 3200):
            part = pcm[i : i + 3200]
            if not mock:
                await asyncio.sleep(max(0, t0 + (i + len(part)) / 32000 - time.monotonic()))
            await v.audio(part)
        eos = time.monotonic()
        log("speech_end", played_s=round(eos - t0, 4))
        ending = "none"
        answer = ""
        try:
            async with asyncio.timeout(100):
                # Read-only app enumeration can overlap the last decoding step.
                # Wait for the accepted voice request before viewing or changing a window.
                async with asyncio.TaskGroup() as prepare:
                    listing = prepare.create_task(d.run("print(computer.list_apps())"))
                    await v.speech_end()
                log("inventory_ready")
                if m.fail or (not mock and not m.processed):
                    raise RuntimeError(m.fail or "no model receipt")
                for i in range(120):
                    if requests or any(e["event"] == "voice_intent" for e in events):
                        break
                    await asyncio.sleep(0.01)
                if k in SENTENCES and SENTENCES[k].quiet and not requests:
                    await asyncio.sleep(max(0, eos + QUIET_S - time.monotonic()))
                if requests:
                    ending, answer = await execute(d, m, requests[0], log, fast, listing.result())
        except TimeoutError:
            ending = "timeout"
        except Exception as exc:
            out["error"] = repr(exc)
            traceback.print_exc()
            ending = "error" if m.fail or m.n != m.processed else "failed"
        out["elapsed_s"] = round(time.monotonic() - eos, 3)
        opened, display = await state(d)
        page = d.page.state.copy() if d.page else {}
        out.update(
            heard=m.heard,
            intent=m.spoken_intent,
            request=requests,
            ending=ending,
            answer=answer,
            opened=opened,
            display=display,
            page=page,
            ops=d.page.ops if d.page else [],
            units=m.n,
            processed=m.processed,
        )
        if k in SENTENCES:
            verdict = judge(
                SENTENCES[k],
                Seen(
                    opened=tuple(opened),
                    display=display,
                    page=page,
                    started=bool(requests),
                    ending=ending,
                    passed_on=tuple(requests),
                ),
            )
            out.update(verdict.model_dump())
        elif k in ("mail", "correction"):
            goal = ["n1", "n2", "n3"] if k == "mail" else ["n1", "n3"]
            out["ok"] = sorted(page["archived"]) == goal and ending == "done" and not opened
        else:
            out["ok"] = display == "7" and ending == "done"
        if ending == "error":
            out["ok"] = False
        print(
            "SUMMARY",
            json.dumps({k: v for k, v in out.items() if k != "events"}, ensure_ascii=False),
            flush=True,
        )
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    finally:
        await v.turn_off()
        await m.shutdown()
        await fast.close()
        await d.close()


if __name__ == "__main__":
    asyncio.run(trial(sys.argv[1]))
