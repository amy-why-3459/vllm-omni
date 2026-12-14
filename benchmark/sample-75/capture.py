import asyncio
import base64
import hashlib
import json
import os
import subprocess
import sys
import wave
from array import array
from pathlib import Path

from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import load_samples
from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import generate_sample
from vllm_omni.clients.realtime import RealtimeEventCollector

root = Path(sys.argv[1])
dataset = "Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6"
sample, = load_samples(dataset, split="PR_correction", ids=["75"])
packets, wire = [], []
original = RealtimeEventCollector.add

def capture(self, event, **kwargs):
    if isinstance(event, dict):
        kind = event.get("type")
        row = {k: event[k] for k in ("type", "event_id", "server_event_seq", "response_id", "item_id", "_media_clock_ms") if k in event}
        if kind == "response.output_audio.delta":
            pcm = base64.b64decode(event.get("delta") or event["audio"], validate=True)
            assert event.get("format", "pcm16") == "pcm16" and event.get("sample_rate_hz", 24000) == 24000
            packets.append(pcm)
            row.update(bytes=len(pcm), sha256=hashlib.sha256(pcm).hexdigest())
        if kind in ("response.output_text.delta", "response.output_audio_transcript.delta"):
            row["text"] = event.get("delta", "")
        if kind == "response.done":
            row["status"] = event["response"]["status"]
        if kind == "session.created":
            row["session_id"] = event["session"]["id"]
        wire.append(row)
    return original(self, event, **kwargs)

RealtimeEventCollector.add = capture
result = asyncio.run(generate_sample(sample, url=f"ws://127.0.0.1:{(root/'port').read_text().strip()}/v1/realtime?duplex=1", model="openbmb/MiniCPM-o-4_5", ref_audio=None, output_root=root/"output", collect_stage_metrics=True))
assert not result.error, result.error
audio = b"".join(packets)
assert len(audio) == result.audio_bytes and max(map(abs, array("h", audio))) > 0
assert result.timed_chunks and any(e.get("status")=="completed" for e in wire)
with wave.open(str(root/"75.wav"), "wb") as f:
    f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
    f.writeframes(audio)
with wave.open(str(root/"75.wav"), "rb") as f:
    assert f.readframes(f.getnframes()) == audio
(root/"events.jsonl").write_text("".join(json.dumps(e,ensure_ascii=False)+"\n" for e in wire))
info = dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(), dataset=dataset, split="PR_correction", sample_id="75", checkpoint="openbmb/MiniCPM-o-4_5@fb09628e98b1f55d8d5b863e0eccfcdd11bff499", deployment="vllm_omni/deploy/minicpmo_4_5.yaml", instructions=result.metadata["instructions"], fps=1, unit_ms=1000, pace="realtime", mix="question", temperature="server default", seed="server default; session seed unspecified", reference_voice=None, gpu=(root/"hardware").read_text().strip().splitlines()[-1], packets=len(packets), sample_rate=24000, pcm_ms=len(audio)/48, pcm_sha256=hashlib.sha256(audio).hexdigest(), response=result.timed_chunks)
(root/"75.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(info,ensure_ascii=False))
