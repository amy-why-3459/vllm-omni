# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure 16 persistent SSE and 16 WebSocket clients against the same Qwen3-TTS server."""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import httpx
import pybase64 as base64
from websockets.sync.client import connect

from tests.helpers.runtime import OmniServer
from tests.helpers.stage_config import get_deploy_config_path, modify_stage_config

COMMON = dict(model="test-tts", voice="vivian", language="English", response_format="pcm", max_new_tokens=160, seed=27)
TEXT = "The blue cup is on the table beside the open window."


def dial(port):
    sock = connect(f"ws://127.0.0.1:{port}/v1/audio/speech/stream", open_timeout=40, close_timeout=10)
    try:
        sock.send(json.dumps(dict(COMMON, type="session.config", stream_audio=True, split_granularity="none")))
        sock.send('{"type":"session.ping"}')
        assert json.loads(sock.recv(timeout=60))["type"] == "session.pong"
        return sock
    except BaseException:
        sock.close()
        raise


def request(conn, route, idx):
    chunks = []
    arrivals = []
    first = terminal = None
    begin = time.perf_counter()
    if route == "http":
        with conn.stream(
            "POST", "/v1/audio/speech", json=dict(COMMON, input=TEXT, stream=True, stream_format="sse")
        ) as resp:
            resp.raise_for_status()
            assert resp.headers["content-type"].startswith("text/event-stream")
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                msg = json.loads(line[5:])
                assert terminal is None
                if msg["type"] == "speech.audio.delta":
                    assert (msg["sample_rate"], msg["channels"]) == (24000, 1)
                    chunk = base64.b64decode(msg["audio"], validate=True)
                    assert chunk
                    if first is None:
                        first = time.perf_counter()
                    arrivals.append(time.perf_counter() - begin)
                    chunks.append(chunk)
                else:
                    assert msg["type"] == "speech.audio.done", msg
                    terminal = time.perf_counter()
    else:
        conn.send(json.dumps(dict(type="input.text", text=TEXT)))
        conn.send('{"type":"input.done"}')
        state = "new"
        while True:
            frame = conn.recv(timeout=180)
            if isinstance(frame, bytes):
                assert state == "active" and frame
                if first is None:
                    first = time.perf_counter()
                arrivals.append(time.perf_counter() - begin)
                chunks.append(frame)
                continue
            msg = json.loads(frame)
            assert msg.get("utterance_index") == idx, msg
            if msg["type"] == "audio.start":
                assert state == "new" and (msg["sample_rate"], msg["channels"]) == (24000, 1)
                state = "active"
            elif msg["type"] == "audio.done":
                assert state == "active" and not msg["error"] and msg["total_bytes"] == sum(map(len, chunks))
                state = "done"
            else:
                assert msg["type"] == "session.done" and state == "done" and msg["total_sentences"] == 1, msg
                terminal = time.perf_counter()
                break
    assert first is not None and terminal is not None and len(chunks) > 1 and len(arrivals) == len(chunks)
    data = b"".join(chunks)
    assert len(data) % 2 == 0 and any(data)
    return dict(
        begin=begin,
        end=terminal,
        first_ms=(first - begin) * 1000,
        total_ms=(terminal - begin) * 1000,
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        pcm=data,
        chunk_bytes=list(map(len, chunks)),
        arrival_s=arrivals,
    )


def worker(port, route, worker_id, count, barrier):
    samples = []
    conn = None
    idx = 0

    def open_conn():
        return (
            dial(port)
            if route == "ws"
            else httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False)
        )

    try:
        conn = open_conn()
        request(conn, route, idx)
        idx += 1
        barrier.wait(timeout=300)
        for _ in range(count):
            begin = time.perf_counter()
            try:
                if conn is None:
                    conn = open_conn()
                item = request(conn, route, idx)
                idx += 1
            except Exception as exc:
                item = dict(begin=begin, end=time.perf_counter(), error=repr(exc)[:400])
                if conn:
                    conn.close()
                conn = None
                idx = 0
            samples.append(dict(route=route, worker=worker_id, **item))
        return samples
    except BaseException:
        barrier.abort()
        raise
    finally:
        if conn:
            conn.close()


def measure(port: int, directory: Path, options: argparse.Namespace) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    clients = 32
    barrier = Barrier(clients)
    with ThreadPoolExecutor(clients) as pool:
        tasks = [pool.submit(worker, port, ("http", "ws")[i % 2], i, 10, barrier) for i in range(clients)]
        rows = [row for task in tasks for row in task.result()]
    for index, row in enumerate(rows):
        if "pcm" in row:
            (directory / f"{index}.pcm").write_bytes(row.pop("pcm"))
    report = dict(model=str(options.model), text=TEXT, parameters=COMMON, max_num_seqs=options.max_num_seqs, rows=rows)
    (directory / "records.json").write_text(json.dumps(report, indent=2))
    failures = sum("error" in row for row in rows)
    if failures:
        raise RuntimeError(f"{failures} requests failed. See {directory}/records.json")
    elapsed = max(row["end"] for row in rows) - min(row["begin"] for row in rows)
    print(
        directory,
        "requests/s",
        len(rows) / elapsed,
        "audio seconds/s",
        sum(row["bytes"] for row in rows) / 48000 / elapsed,
    )
    for route in ("http", "ws"):
        samples = [row for row in rows if row["route"] == route]
        for field in ("first_ms", "total_ms"):
            values = sorted(row[field] for row in samples)
            print(route, field, "p95", values[math.ceil(len(values) * 0.95) - 1], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Trusted local Qwen3-TTS-12Hz-1.7B-CustomVoice snapshot"
    )
    parser.add_argument("--max-num-seqs", type=int, choices=(4, 8), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    options = parser.parse_args()
    if not options.model.is_dir() or options.rounds < 1:
        parser.error("Provide a local model directory and at least one round")
    cfg = modify_stage_config(
        get_deploy_config_path("qwen3_tts.yaml"),
        updates={"stages": {i: {"enforce_eager": True, "max_num_seqs": options.max_num_seqs} for i in (0, 1)}},
    )
    args = [
        "--stage-init-timeout",
        "1200",
        "--init-timeout",
        "2400",
        "--trust-remote-code",
        "--deploy-config",
        str(cfg),
        "--served-model-name",
        "test-tts",
    ]
    with OmniServer(str(options.model.resolve()), args, startup_timeout=2700, wait_for_device_memory=False) as server:
        for index in range(options.rounds):
            measure(server.port, options.output_dir / f"round-{index}", options)


if __name__ == "__main__":
    main()
