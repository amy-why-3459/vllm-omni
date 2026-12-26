# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Attach timed Parakeet transcripts to FDB v3 recordings, ready for the upstream evaluators."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def word_chunks(tokens: list[str], starts: list[float], ends: list[float]) -> list[dict]:
    """Merge SentencePiece fragments into words, retaining their original time base."""
    chunks = []
    for token, start, end in zip(tokens, starts, ends, strict=True):
        if token.startswith(" ") or not chunks:
            chunks.append({"text": token.strip(), "timestamp": [round(start, 3), round(end, 3)]})
        else:
            chunks[-1]["text"] += token
            chunks[-1]["timestamp"][1] = round(end, 3)
    return [c for c in chunks if c["text"]]


def first_turn_end(chunks: list[dict]) -> float | None:
    # Same first inter-word gap criterion as FDB v3 run_tool_benchmark.py.
    for current, following in zip(chunks, chunks[1:]):
        if following["timestamp"][0] - current["timestamp"][1] > 2.0:
            return current["timestamp"][1]
    return chunks[-1]["timestamp"][1] if chunks else None


def load_asr(path: Path, threads: int):
    import onnx_asr
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v2", path=path, providers=["CPUExecutionProvider"], sess_options=opts
    ).with_timestamps()


def read_audio(path: Path) -> np.ndarray:
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    return resample_poly(samples.mean(axis=1), 16000, rate).astype(np.float32)


def transcribe(model, path: Path) -> dict:
    result = model.recognize(read_audio(path))
    return {
        "text": result.text,
        "tokens": list(result.tokens),
        "timestamps": list(map(float, result.timestamps)),
        "ends": list(map(float, result.end_timestamps)),
    }


def attach(result: Path, user: dict, agent: dict) -> None:
    data = json.loads(result.read_text())
    for prefix, trace in (("input_", user), ("", agent)):
        data[prefix + "transcript"] = trace["text"]
        data[prefix + "asr_chunks"] = word_chunks(trace["tokens"], trace["timestamps"], trace["ends"])
    data["user_speech_end_rel"] = first_turn_end(data["input_asr_chunks"])
    chunks = data["asr_chunks"]
    data["audio_agent_speech_start"] = chunks[0]["timestamp"][0] if chunks else None
    data["asr_model"] = "parakeet-tdt-0.6b-v2-onnx"
    temp = result.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(result)


def main(args):
    model = load_asr(args.asr, args.threads)
    names = json.loads((args.output / "manifest.json").read_text())["recordings"]
    for i, name in enumerate(names, 1):
        result = args.output / name / "result_vllm.json"
        if not result.exists():
            raise ValueError(f"Missing recording {name}")
        user = transcribe(model, args.data / name / "input.wav")
        agent = transcribe(model, result.with_name("output_vllm.wav"))
        attach(result, user, agent)
        print(f"{i}/{len(names)} {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    main(parser.parse_args())
