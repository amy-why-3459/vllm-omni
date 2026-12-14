import atexit
import hashlib
import json
import os
import wave
from pathlib import Path

from vllm_omni.clients.realtime import RealtimeEventCollector
from vllm.entrypoints.cli.main import main

records = {}
original = RealtimeEventCollector.audio_bytes

def capture(self, response_id=None):
    pcm = original(self, response_id)
    if response_id is None and pcm:
        sid = next((e["session"]["id"] for e in self.events if e.get("type")=="session.created"), None)
        if sid:
            parts = [(rid, self.response_audio.get(rid, ())) for rid in self.response_ids]
            records[sid] = (self.output_sample_rate_hz, pcm, parts)
    return pcm

def persist():
    dest = Path(os.environ["BENCHMARK_DIR"]).parent / "received"
    dest.mkdir(exist_ok=True)
    for session, (sample_rate, pcm, parts) in records.items():
        assert session.startswith("duplex-") and session.replace("-","").isalnum()
        with wave.open(str(dest/(session+".wav")), "wb") as out:
            out.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            out.writeframes(pcm)
        rows = []
        offset = 0
        for rid, chunks in parts:
            for buf in chunks:
                rows.append(dict(response_id=rid, offset=offset, size=len(buf), sha256=hashlib.sha256(buf).hexdigest()))
                offset += len(buf)
        assert offset == len(pcm)
        (dest/(session+".jsonl")).write_text("".join(json.dumps(e,ensure_ascii=False)+"\n" for e in rows))
    print(f"Retained audio for {len(records)} sessions after timing")
RealtimeEventCollector.audio_bytes = capture
atexit.register(persist)
main()
