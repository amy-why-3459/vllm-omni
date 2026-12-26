# Full-Duplex-Bench v3 for MiniCPM-o 5.5

This client drives a running vLLM-Omni duplex server. It reads the instructions
and the 12 function schemas from the released LiveKit agent and only invokes the
benchmark's local mock functions. No LiveKit account is needed.

See the [100-recording results](RESULTS.md) for accuracy, timing and run settings.

## Prepare the benchmark

Use a trusted checkout of [Full-Duplex-Bench v3](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v3).
Extract the official archive linked there to get 100 directories containing
`metadata.json` and `input.wav`. Set `FDB` to the checkout's `v3` directory.
Install the optional dependencies in the evaluation environment. For CPU
transcription, download the float model from
[Parakeet TDT v2 ONNX](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/tree/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45)
and set `ASR` to its local directory. Set `MODEL` to the served checkpoint.

```bash
python -m pip install 'onnx-asr==0.13.0' onnxruntime soundfile scipy jiwer openai
export PYTHONPATH="$PWD:$FDB:${PYTHONPATH:-}"
DATA="$FDB/fdb_v3_data_released"
OUT="$PWD/.tmp/fdb-v3-results"
```

## Record and score

Start the server with the branch's `vllm_omni/deploy/minicpmo_5_5.yaml`
in duplex mode. The default profile uses two GPUs. Run the following from the
repository root in the evaluation environment.

```bash
python -m benchmarks.accuracy.fdb_v3.record --url ws://127.0.0.1:8000 \
    --model "$MODEL" --ref-audio "$MODEL/assets/ref_audio_en.wav" \
    --data "$DATA" --output "$OUT"
python -m benchmarks.accuracy.fdb_v3.transcribe --data "$DATA" \
    --output "$OUT" --asr "$ASR"
python -m benchmarks.accuracy.fdb_v3.score --output "$OUT"
```

Recording is serial. Each recording opens a new session with input clock,
greedy decoding, binary threshold 0.3, 24 spoken tokens and 45/25 non-spoken
tokens when listening/speaking. Each one-second append waits for its receipt.
A completed tool is executed once and returned before the next append.
The last input unit is zero padded. Audio starts at the unit's start plus
`--delay` (default 1.7 seconds), preserving gaps and any preceding audio tail.
Mock tools have no injected delay. The timestamp of each call is the end of
the unit that completed it. The run includes cold requests and has no warm-up.

Use `--limit N` on the recorder for a subset and a separate output directory
for each configuration. Restarting the same command resumes complete recordings.
The manifest records the model, prompt, reference audio, options and recording
IDs. Keep each run with its server log, hardware, revision and deployment YAML.
The scorer requires a transcribed result for every recording in the manifest.

## Interpret the reports

- `exact/summary.json` contains the upstream normalized argument comparison,
  tool selection F1 and binary tool pass rate. Repeated scenario IDs from
  different speakers count separately. See `evaluation.json` and
  `pass_rate.json` for the domain, difficulty and per-case scores.
- To run semantic judging, set `OPENAI_BASE_URL` and `OPENAI_API_KEY` for
  the intended judge endpoint. Pass `--judge-model MODEL_NAME` to
  `score`. This sends transcripts, timestamps, expectations and tool traces to
  that endpoint. `judged/` also reports spoken response quality, model-text
  response quality, filler counts and key-information latency. The public
  pass rate checks tools and arguments. `pass_with_response` additionally
  requires the ASR transcript to pass the response judge.
- Turn taking requires recognized output speech. The first input word gap
  over two seconds marks the end of the first user turn. Negative first-word
  latency counts as interruption. Upstream latency averages exclude those
  interruptions and missing observations. These values use audio time.
  The ONNX export and token-to-word regrouping can differ from NeMo timestamps.
- `unit_ms` measures wall time from append to receipt, including transport.
  `wall_over_input` divides total session wall time by source audio duration.
  WER compares normalized model text against output ASR, with per-case
  and pooled word counts. Cases with no reference words are excluded from WER.
- Report the checkpoint, voice, prompt, judge and playback delay with the
  numbers. Changing these can affect accuracy and timing.
