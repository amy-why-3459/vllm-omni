import asyncio
import base64
import hashlib
import json
import os
import sys
import time
import uuid
import wave
from pathlib import Path

import websockets
from urllib.parse import urlencode

root = Path(__file__).parent
run_dir = root / sys.argv[1]
run_dir.mkdir(exist_ok=False)
ref = Path(os.environ["MINICPM_CHECKPOINT"]) / "assets" / "HT_ref_audio.wav"
model = "openbmb/MiniCPM-o-4_5"
source = Path("tests/assets/minicpmo_4_5/text_stream_number_16k.wav")
with wave.open(str(source)) as w:
    pcm = w.readframes(w.getnframes())
pcm += bytes((-len(pcm)) % 32000)
events = []
p = os.environ.get("PORT", "8000")
url = f"ws://127.0.0.1:{p}/v1/realtime?" + urlencode({"model": model, "duplex": "1", "autostart": "0"})


def record(direction, event):
    value = dict(event)
    if value.get("type") == "response.output_audio.delta":
        audio = base64.b64decode(value.pop("delta", "") or value.pop("audio", ""))
        if audio:
            path = run_dir / (str(value.get("response_id")) + ".pcm")
            with path.open("ab") as out:
                out.write(audio)
            value.update(
                pcm_bytes=len(audio), sha256=hashlib.sha256(audio).hexdigest(), pcm_end_ms=path.stat().st_size / 48
            )
    if "audio" in value:
        value["audio"] = "<pcm>"
    if "session" in value:
        value["session"] = {
            k: v
            for k, v in value["session"].items()
            if k in ("id", "session_id", "modalities", "epoch", "extra_body", "instructions")
        }
    value.pop("resume_token", None)
    events.append(value)
    with (run_dir / "wire.jsonl").open("a") as f:
        f.write(json.dumps(dict(time=time.time(), direction=direction, **value), default=str) + "\n")


async def main():
    async with websockets.connect(url, max_size=64 * 1024 * 1024) as ws:

        async def send(event):
            event.setdefault("event_id", "trace_" + uuid.uuid4().hex[:10])
            record("client", event)
            await ws.send(json.dumps(event))

        async def reader():
            async for msg in ws:
                record("server", json.loads(msg))

        task = asyncio.create_task(reader())

        async def wait(fn, name, timeout=100):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if task.done():
                    await task
                err = next((e for e in events if e["type"] == "error"), None)
                if err:
                    raise ValueError(err)
                if value := fn():
                    return value
                await asyncio.sleep(0.04)
            raise TimeoutError(name)

        def matching(kind):
            return [e for e in events if e["type"] == kind]

        def server(kind=None):
            path = root / "server-events.jsonl"
            if not path.exists():
                return []
            rows = [json.loads(s) for s in path.read_text().splitlines() if s.endswith("}")]
            return [r for r in rows if r["session"] == session and (not kind or r["event"] == kind)]

        try:
            await send(
                {
                    "type": "session.update",
                    "session": {
                        "model": model,
                        "modalities": ["text", "audio"],
                        "input_audio_format": "pcm16",
                        "output_audio_format": "pcm16",
                        "temperature": 0,
                        "turn_detection": None,
                        "overlap_policy": "listen_only",
                        "playback_commit_policy": "ack_only",
                        "instructions": "You are a helpful English speaking assistant. Follow the user's latest instruction.",
                        "ref_audio": "data:audio/wav;base64," + base64.b64encode(ref.read_bytes()).decode(),
                        "extra_body": {
                            "auto_response": True,
                            "force_listen_count": 0,
                            "silence_continuation_max_lead_units": 4,
                            "sliding_window_mode": "basic",
                        },
                    },
                }
            )
            created = (await wait(lambda: matching("session.created"), "session"))[0]
            session = created["session"].get("session_id") or created["session"].get("id") or created["session_id"]
            print("session", session, flush=True)
            await send(
                {
                    "type": "input.text.append",
                    "text": "Tell me a detailed story about a lighthouse keeper on a distant island. Speak in several long paragraphs.",
                }
            )
            first = (
                await wait(
                    lambda: [e for e in matching("response.output_audio.delta") if e.get("pcm_bytes")], "first PCM"
                )
            )[0]
            rid = first["response_id"]
            ack = max(1, min(100, int(first["pcm_end_ms"] / 2)))
            await send({"type": "playback.ack", "response_id": rid, "played_ms": ack, "committed_ms": ack})
            await wait(lambda: matching("playback.acknowledged"), "ACK")

            def two_spans():
                rows = server("_record_unit_audio_progress")
                return rows and len([u for u in rows[-1]["ledger"] if u["audio_start_ms"] is not None]) >= 2

            await wait(two_spans, "two PCM unit starts")
            start = time.time()
            for off in range(0, len(pcm), 6400):
                chunk = pcm[off : off + 6400]
                await send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode(),
                        "format": "pcm16",
                        "sample_rate_hz": 16000,
                        "duration_ms": len(chunk) // 32,
                        "audio_end_ms": (off + len(chunk)) // 32,
                        "is_speech": True,
                    }
                )
                await asyncio.sleep(0.05)

            def submitted():
                return (
                    len(
                        [
                            r
                            for r in server("_record_submitted_unit")
                            if r["time"] >= start and not r["args"]["silence_continuation"]
                        ]
                    )
                    >= 3
                )

            await wait(submitted, "queued real media")
            await send({"type": "response.cancel", "response_id": rid})
            await wait(lambda: server("worker.rollback"), "resident rollback")
            await send(
                {
                    "type": "input.text.append",
                    "text": "What is the secret number I just told you? Answer with the number only.",
                }
            )

            def second():
                return [
                    e for e in matching("response.output_audio.delta") if e["response_id"] != rid and e.get("pcm_bytes")
                ]

            await wait(second, "follow-up PCM")
            new = second()[0]["response_id"]

            async def ack_second():
                seen = 0
                while True:
                    packet = second()[-1]
                    played = int(packet["pcm_end_ms"])
                    if played > seen:
                        await send(
                            {"type": "playback.ack", "response_id": new, "played_ms": played, "committed_ms": played}
                        )
                        seen = played
                    await asyncio.sleep(0.2)

            second_acks = asyncio.create_task(ack_second())
            try:
                await wait(
                    lambda: [e for e in matching("response.done") if e.get("response", {}).get("id") == new],
                    "follow-up completion",
                )
            finally:
                second_acks.cancel()
                await asyncio.gather(second_acks, return_exceptions=True)
            print("responses", rid, new, flush=True)
        finally:
            await send({"type": "session.close"})
            await asyncio.sleep(0.3)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


asyncio.run(main())
