# MiniCPM-o duplex encoder inputs at C32

Measured previous PR head `d3a8e66538` and optimization commit `422da80696`. Both served 120 fixed `PR_correction` clips over the real-time WebSocket at C32 on the same NVIDIA L20X, with identical resolved deployments, both Code2Wav replicas confirmed READY before traffic, two warmups and one timed replay per revision. vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.20.2. Both runs used the MiniCPM-o checkpoint `fb09628e98`, dataset `de63329f76` and Qwen2.5-VL-7B-Instruct judge `cc59489813`.

| C32 metric | Previous PR head | Candidate | Change |
|---|---:|---:|---:|
| Sessions/s | 0.5730 | 0.5778 | +0.9% |
| Mean first audio (ms) | 523.7 | 554.2 | +5.8% |
| P99 first audio (ms) | 990.6 | 956.6 | -3.4% |
| Mean client RTF | 0.918 | 0.917 | -0.1% |
| Mean busy RTF | 2.703 | 1.658 | -38.6% |
| Generated audio (s) | 557.84 | 534.96 | -4.1% |
| All corrections judged correct | 102/120 | 103/120 | +1 clips |
| Clips producing speech | 120/120 | 120/120 | +0 clips |

The judge scored the saved replies from all 120 clips. 3 clips gained and 2 lost the all-corrections-success outcome. Peak admitted concurrency was 32/32. Timed clips with a recorded timeout were 0/0, server errors 0/0, and window-release timeout messages in the log are reported separately in the benchmark summary. The candidate server logged the vision input IPC path. It also logged consumption of prefetched CPU frames. The 120 response traces show mean Stage 0 generation time of 2.279 → 1.829 s, and mean Stage 1 generation time of 0.470 → 0.437 s. These timings include work beyond the encoder transfer.

A separate two-process input transfer test measured 10.45 ms/batch over the socket and 5.89 ms/batch with the shared slot. The trace contained 48 batches of one, two, four or eight FP32 448×448 patches. 36 batches fit the slot. Both arms checked the resulting BF16 GPU inputs for exact equality at each batch size before the timed trace. Timings include transport and conversion to the vision tower dtype.

## Reproduction

Each arm's `case.json` lists the inputs, benchmark options and model revision. Replace the portable model identifier with the local snapshot and `RESULT_DIRECTORY` with a writable path. Run the repository benchmark from the corresponding checkout.

```sh
python -m pytest -s tests/dfx/perf/scripts/run_benchmark.py --test-config-file=/path/to/case.json -m 'full_model and cuda and cards_1' --run-level full_model
```

The cases save generated replies for the judge. The judge used video at 2 fps and four evaluation workers. Each arm includes the resolved deployment, compressed raw benchmark, per-response stage timings, generated replies and decisions, client packet arrivals, and the generated audio and terminal-event trace for sample 0. The input fixture runs once with `PYTHONPATH` set to the old or new checkout and one visible GPU.

```sh
python /path/to/input_transfer.py socket
python /path/to/input_transfer.py ipc
```
