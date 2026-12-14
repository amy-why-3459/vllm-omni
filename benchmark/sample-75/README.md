# Correction sample 75

| Arm | Generated audio | Response | Received chunks |
| --- | --- | --- | --- |
| Merge base, separate functional capture | [WAV](base-75.wav) | [Text and capture configuration](base-75.json) | [Packet and terminal events](base-events.jsonl) |
| Final PR, timed C8 request | [WAV](head-75.wav) | [Judged text and decision](head-75.json) | [Packet sizes and hashes](head-events.jsonl) |

The [pinned dataset](https://huggingface.co/datasets/Hothan/Omni-DuplexEval/tree/de63329f76daa5e0c604363ef6a2c383dfba45f6) supplies the original clip and question. The baseline’s 120 timed requests retained returned text and timings. The baseline WAV here was recorded separately from the same checkpoint and sample using the repository’s per-sample generator with one active session. It is excluded from all reported benchmark metrics. The final PR WAV is from the measured 120-sample C8 run.

To reproduce the separate baseline capture, serve the model and default three-stage deployment on the recorded merge base (served name: `openbmb/MiniCPM-o-4_5`). From that checkout, create a fresh output directory, write the local service port to `port` and the GPU name, memory and driver to `hardware` there, then run `python /path/to/capture.py /path/to/output`. [Capture driver](capture.py)
