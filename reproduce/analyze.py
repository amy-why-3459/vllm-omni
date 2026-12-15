"""Attribute response busy RTF to the union of recorded stage work intervals."""

import argparse
import collections
import json
import statistics
from pathlib import Path


def union(spans):
    end = 0
    duration = 0
    for start, length in sorted(spans):
        stop = start + length
        duration += max(0, stop - max(end, start))
        end = max(end, stop)
    return duration


def analyze(result):
    by_id = {
        (s["session_id"], r): t
        for s in result["duplex_session_metrics"]
        for t in s["server_stats"]["turns"]
        for r in t.get("response_ids", [])
    }
    stages = (0, 1, 2)
    records = []
    for row in result["duplex_request_metrics"]:
        if row.get("busy_rtf") is None:
            continue
        turn = by_id[row["session_id"], row["response_id"]]
        audio = sum(a["duration_ms"] for a in turn["audio"]) * 1e6
        by_stage = collections.defaultdict(list)
        for chunk in turn["chunks"]:
            for work in chunk["stage_work"]:
                by_stage[work["stage_id"]].extend(work["spans"])
        all_spans = [span for values in by_stage.values() for span in values]
        busy = union(all_spans) / audio
        assert abs(busy - row["busy_rtf"]) < 0.00001
        thinker_only_chunks = [
            span
            for chunk in turn["chunks"]
            if all(work["stage_id"] == 0 for work in chunk["stage_work"])
            for work in chunk["stage_work"]
            for span in work["spans"]
        ]
        record = {
            "busy": busy,
            "busy_ms": union(all_spans) / 1e6,
            "chunks": len(turn["chunks"]),
            "thinker_only_chunks_rtf": union(thinker_only_chunks) / audio,
            "audio_s": audio / 1e9,
        }
        for i in stages:
            record[f"stage_{i}_alone"] = union(by_stage[i]) / audio
            record[f"without_{i}"] = union([span for j, v in by_stage.items() if j != i for span in v]) / audio
        record["stage_0_all_spans"] = sum(
            len(w["spans"]) for c in turn["chunks"] for w in c["stage_work"] if w["stage_id"] == 0
        )
        records.append(record)
    events = []
    for start, latency in zip(result["start_times"], result["request_latencies_s"], strict=True):
        events.extend(((start, 1), (start + latency, -1)))
    peak = live = 0
    for _, change in sorted(events):
        live += change
        peak = max(peak, live)
    return {"samples": len(records), "peak": peak, **{k: statistics.fmean(r[k] for r in records) for k in records[0]}}


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("raw", type=Path)
    print(json.dumps(analyze(json.loads(args.parse_args().raw.read_text())), indent=2))
