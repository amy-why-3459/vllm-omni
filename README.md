# MiniCPM-o 4.5 resident interruption playback trace

One WebSocket session on commit `a0d9b9f9e0e4d2884bc7343baec4f865692695d8` used the default three-stage CUDA deployment. The client requested a lighthouse story, acknowledged 100 ms of playback, sent a recording that says “The secret number is seven,” cancelled the story and asked what number it had supplied. The two WAVs contain generated model output. The interrupted WAV includes all delivered PCM, including the unplayed suffix.

| Observation | Recorded value |
| --- | --- |
| Session epoch | 0 |
| Resident Thinker request across both turns | `duplex-s.ZHVwbGV4LTQ4NTZmMWEyOTU2MzQxZGQ5NjRlNmZiNjY5NzY4NTE5.e.0.r.stage0` |
| Partially heard unit | Seq 1, starting at 0 ms |
| First wholly unplayed speaking unit | Seq 2, starting at 840 ms |
| KV boundary | Keep through seq 1, truncate at token 122, prefill 43 tail rows |
| Discarded synthetic units | 2 |
| Replayed user input | 3 (11 rows), 4 (11 rows), 5 (11 rows) |
| Second response transcript | 7  |
| PCM from the first response after its cancellation event | 0 packets |

The worker recorded identical embedding SHA-256 digests before and after replay for each real unit. The rebuilt user units end in the listen and end-of-unit tokens. The worker restored the sampling history at the first rolled unit. Each packet in the wire log includes its event ID, response ID, item ID, byte count, cumulative end time and PCM digest. The summary ties the scheduler's plan to the cached unit IDs. [Trace summary](trace.json) · [Client events](wire.jsonl) · [Stage and worker events](server-events.jsonl)

[Interrupted response WAV](interrupted.wav) · [Follow-up response WAV](follow-up.wav) · [Input recording](https://github.com/vllm-project/vllm-omni/blob/a0d9b9f9e0e4d2884bc7343baec4f865692695d8/tests/assets/minicpmo_4_5/text_stream_number_16k.wav)

The separate [Omni-DuplexEval comparison](omni-duplex-eval.json) covers the 120 `PR_correction` nightly samples at concurrency 8, using the same GPU for the merge base and this PR. Generation was timed once per revision. The judge scored those responses after timing ended.

## Reproduction

Use vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.20.2 and the MiniCPM-o checkpoint revision recorded in [trace.json](trace.json). This run used one NVIDIA L20X. Clone this evidence branch separately from the vLLM-Omni checkout so the observer and driver can share a directory. From the vLLM-Omni checkout, start the server with the observer on the import path.

```bash
export EVIDENCE_DIR=/path/to/evidence-checkout
export MINICPM_CHECKPOINT=/path/to/MiniCPM-o-4_5-snapshot
export PORT=8000
PYTHONPATH="$EVIDENCE_DIR:$PWD:${PYTHONPATH:-}" python -m vllm_omni.entrypoints.cli.main serve "$MINICPM_CHECKPOINT" --omni --host 127.0.0.1 --port "$PORT" --served-model-name openbmb/MiniCPM-o-4_5 --trust-remote-code --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml
```

In a second shell with the same variables, run the driver from the same source checkout after the service is ready.

```bash
python "$EVIDENCE_DIR/client.py" reproduction
```

The observer appends events to `server-events.jsonl`. Filter by the fresh session ID printed by the driver. The client writes its wire log and signed 16-bit mono PCM at 24 kHz into `reproduction/`. The run uses a simulated playback acknowledgement and checks one interruption ordering.
