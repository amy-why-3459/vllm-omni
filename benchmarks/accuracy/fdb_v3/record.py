# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Record FDB v3 on the Realtime duplex endpoint, one input-clocked session per recording."""

import argparse
import ast
import asyncio
import json
import time
from contextlib import aclosing
from pathlib import Path

import numpy as np

from benchmarks.accuracy.fdb_v3.transcribe import read_audio
from vllm_omni.clients.duplex import DuplexClient, SessionConfig, reference_audio_data_url, write_pcm16_wav
from vllm_omni.clients.tool_calls import function_call_session_defaults

OUTPUT_RATE = 24000
UNIT_BYTES = 16000 * 2


def agent_spec(path: Path) -> tuple[str, list[dict], dict]:
    """Read the public LiveKit agent's declarations without starting LiveKit or executing its handlers."""
    tree = ast.parse(path.read_text())
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
    (instructions,) = (
        ast.literal_eval(k.value)
        for k in ast.walk(classes["VoiceAgent"])
        if isinstance(k, ast.keyword) and k.arg == "instructions"
    )
    tools, defaults = [], {}
    types = {"str": "string", "float": "number", "int": "integer"}
    for fn in classes["AssistantFnc"].body:
        if not isinstance(fn, ast.AsyncFunctionDef):
            continue
        (description,) = (
            ast.literal_eval(k.value)
            for dec in fn.decorator_list
            if isinstance(dec, ast.Call)
            for k in dec.keywords
            if k.arg == "description"
        )
        docs = dict(line.strip().split(": ", 1) for line in (ast.get_docstring(fn) or "").splitlines() if ": " in line)
        params = fn.args.args[1:]
        optional = len(fn.args.defaults)
        defaults[fn.name] = {
            p.arg: ast.literal_eval(v) for p, v in zip(params[len(params) - optional :], fn.args.defaults, strict=True)
        }
        props = {p.arg: {"type": types[ast.unparse(p.annotation)], "description": docs[p.arg]} for p in params}
        tools.append(
            {
                "type": "function",
                "name": fn.name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": [p.arg for p in params if p.arg not in defaults[fn.name]],
                },
            }
        )
    return instructions, tools, defaults


def execute(item: dict, functions: dict, defaults: dict, end_s: int) -> dict:
    name = item["name"]
    args = json.loads(item["arguments"])
    if not isinstance(args, dict) or name not in functions:
        raise ValueError(f"Invalid function call {name!r}")
    args = {**defaults[name], **args}
    try:
        result = functions[name](**args)
    except (TypeError, ValueError) as exc:
        result = {"status": "error", "message": str(exc)}
    return {
        "function": name,
        "args": args,
        "call_id": item["call_id"],
        "result": result,
        "timestamp_start": end_s,
        "timestamp_end": end_s,
    }


async def collect_unit(events, index: int) -> tuple[dict, bytes, list]:
    """Consume all output through this append's receipt. Only completed function items count."""
    audio = bytearray()
    transcript, text, calls, errors = [], [], [], []
    async for event in events:
        raw = event.raw
        if event.type == "error":
            error = raw["error"]
            if isinstance(error, dict) and error.get("code") == "invalid_tool_call":
                errors.append(error["code"])
                continue
            raise RuntimeError(error)
        if event.type == "response.output_item.done" and raw["item"]["type"] == "function_call":
            calls.append(raw["item"])
        elif event.type == "response.output_audio.delta":
            if event.sample_rate_hz not in (None, OUTPUT_RATE) or not event.audio:
                raise ValueError("Invalid output audio")
            audio.extend(event.audio)
        elif event.type == "response.output_audio_transcript.delta":
            transcript.append(event.text or "")
        elif event.type in {"response.output_text.delta", "response.text.delta"}:
            text.append(event.text or "")
        elif event.type == "input_audio_buffer.processed":
            units = raw.get("units", [])
            if (
                raw.get("input_index") != index
                or len(units) != 1
                or units[0]["end_ms"] != index * 1000
                or units[0]["decision"] not in ("listen", "speak")
            ):
                raise RuntimeError(f"Unexpected receipt at unit {index}: {raw}")
            return (
                {
                    **units[0],
                    "spoken": units[0]["decision"] == "speak",
                    "text": "".join(transcript or text),
                    "audio_samples": len(audio) // 2,
                    "protocol_errors": errors,
                },
                bytes(audio),
                calls,
            )
    raise RuntimeError(f"Stream ended before acknowledgement for unit {index}")


async def record(client, pcm: bytes, functions: dict, defaults: dict, delay: float) -> tuple[dict, bytes]:
    timeline = bytearray()
    units, calls = [], []
    seen = set()
    async with aclosing(client.events()) as events:
        for index, start in enumerate(range(0, len(pcm), UNIT_BYTES), 1):
            began = time.monotonic()
            # Subscribe before sending. Keep a single iterator between units so no events are lost.
            pending = asyncio.create_task(collect_unit(events, index))
            try:
                await asyncio.sleep(0)
                await client.append_audio(pcm[start : start + UNIT_BYTES].ljust(UNIT_BYTES, b"\0"))
                unit, audio, items = await asyncio.wait_for(pending, timeout=90)
            finally:
                if not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
            unit["wall_ms"] = round((time.monotonic() - began) * 1000, 3)
            for item in items:
                if item["call_id"] in seen:
                    raise ValueError("Duplicate function call id")
                seen.add(item["call_id"])
                call = execute(item, functions, defaults, index)
                calls.append(call)
                await client.send_function_call_output(call["call_id"], json.dumps(call["result"]))
            if audio:
                offset = round((index - 1 + delay) * OUTPUT_RATE) * 2
                timeline.extend(bytes(max(0, offset - len(timeline))))
                timeline.extend(audio)
            units.append(unit)
    # Preserve silence at both ends. Never cut off a delayed last chunk.
    timeline.extend(bytes(max(0, round(len(pcm) / UNIT_BYTES * OUTPUT_RATE) * 2 - len(timeline))))
    return {
        "actual_tool_calls": calls,
        "model_text": "".join(u["text"] for u in units),
        "units": units,
        "input_duration_s": len(pcm) / UNIT_BYTES,
        "playback_delay_s": delay,
    }, bytes(timeline)


async def main(args):
    import mock_apis

    agent = Path(mock_apis.__file__).with_name("lk_agent_tool.py")
    prompt, tools, defaults = agent_spec(agent)
    functions = mock_apis.MockAPIRegistry.FUNCTIONS
    if set(defaults) != set(functions):
        raise ValueError("FDB agent and mock API definitions disagree")
    config = SessionConfig(
        instructions=prompt,
        ref_audio=reference_audio_data_url(args.ref_audio),
        temperature=0,
        overlap_policy="listen_only",
        extra_body={
            **function_call_session_defaults(),
            "realtime_tools": tools,
            "clock": "input",
            "ls_decision_mode": "binary",
            "ls_speak_threshold": 0.3,
            "force_listen_count": 0,
            "max_new_speak_tokens_per_chunk": 24,
            "listening_budget": 45,
            "speaking_budget": 25,
        },
    )
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    examples = sorted(args.data.glob("*/metadata.json"))[: args.limit]
    if not examples:
        raise ValueError("No FDB examples found")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": args.model,
        "url": args.url,
        "playback_delay_s": args.delay,
        "session": config.to_session_payload(model=args.model),
        "recordings": [f.parent.name for f in examples],
    }
    if args.delay < 0 or not np.isfinite(args.delay):
        raise ValueError("Playback delay must be finite and non-negative")
    run = args.output / "manifest.json"
    if run.exists() and json.loads(run.read_text()) != manifest:
        raise ValueError("Run settings changed. Use a new output directory.")
    run.write_text(json.dumps(manifest, indent=2))
    for n, meta in enumerate(examples, 1):
        name = meta.parent.name
        out = args.output / name
        result = out / "result_vllm.json"
        if result.exists():
            previous = json.loads(result.read_text())
            if (
                previous.get("status") != "completed"
                or previous.get("recording") != name
                or not (out / "output_vllm.wav").is_file()
            ):
                raise ValueError(f"Incomplete recording: {name}")
            continue
        out.mkdir(exist_ok=True)
        pcm = (read_audio(meta.with_name("input.wav")) * 32768).round().clip(-32768, 32767).astype("<i2").tobytes()
        start = time.monotonic()
        async with DuplexClient(
            args.url, model=args.model, config=config, reconnect=None, handshake_timeout_s=120
        ) as client:
            data, audio = await record(client, pcm, functions, defaults, args.delay)
        data.update(
            example_id=json.loads(meta.read_text())["id"],
            recording=name,
            provider="vllm",
            status="completed",
            wall_s=round(time.monotonic() - start, 3),
        )
        write_pcm16_wav(out / "output_vllm.wav", audio, sample_rate_hz=OUTPUT_RATE)
        result.with_suffix(".tmp").write_text(json.dumps(data, indent=2))
        result.with_suffix(".tmp").replace(result)
        print(
            f"{n}/{len(examples)} {name} {data['wall_s']}s "
            f"calls={len(data['actual_tool_calls'])} text={data['model_text'][:110]!r}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="ws://127.0.0.1:8000")
    parser.add_argument("--ref-audio")
    parser.add_argument("--delay", type=float, default=1.7)
    parser.add_argument("--limit", type=int)
    asyncio.run(main(parser.parse_args()))
