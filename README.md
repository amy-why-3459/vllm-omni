# MiniCPM-o 4.5 full-duplex C8 results on one L20X

This branch contains the outputs of two Omni-DuplexEval runs. All WAVs and transcripts are model-generated responses. The judge scores the text corrections against the source videos. It does not score voice naturalness.

| Run | vLLM-Omni commit | Mean busy RTF | Mean client RTF | First audio (ms) | All corrections correct |
|---|---|---:|---:|---:|---:|
| [Baseline](baseline) | `442dfd8a3b32e060bb7e944906ffd942cf1a419a` | 0.466111 | 0.868460 | 278.822 | 97/120 |
| [L20X profile](profile) | `e100afbc47537318a4468c47e0cba3b1f240617b` | 0.414020 | 0.907699 | 259.897 | 103/120 |

Both use the same NVIDIA L20X (143771 MiB, driver 570.133.20), Python 3.12.13, vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.20.2 and OpenAI SDK 3.57.0. Each run used two warmups, seed 0 for the benchmark, then one timed pass over the same 120 PR_correction IDs with question mix, realtime pacing and 1 FPS. The judge ran after serving exited on the same GPU. Both passes delivered 120 voiced responses and reached eight live sessions.

- Model [openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499)
- Inputs [Hothan/Omni-DuplexEval](https://huggingface.co/datasets/Hothan/Omni-DuplexEval/tree/de63329f76daa5e0c604363ef6a2c383dfba45f6)
- Judge [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)

## Inspect a response

Open [baseline 0](baseline/audio/0.wav) and [profile 0](profile/audio/0.wav). Each arm's `responses.json` maps the dataset ID to its WAV, SHA-256, response ID, transcript, timing metadata and per-event judge scores. The audio is the received 24 kHz mono PCM16 stream for that session. All 240 WAVs were decoded and their durations matched the response records. The source clips are available through the pinned dataset.

Each `raw.json` contains the benchmark output, including stage intervals and emitted audio packet times in `duplex_session_metrics`. Machine-specific paths were replaced with model IDs and portable paths, and non-finite numbers are represented as strings. `case.json` records the case including judge settings. The replay disables inline judging and runs the judge on the saved responses. The benchmark applies the C8 overrides in the case to each arm's deployment YAML. `summary.json` includes mean, median and maximum response measurements. The quality check requires complete voiced and timed coverage and at least the baseline correction count. The absolute busy RTF target was below 0.1.

## Reproduce

Use two clean vLLM-Omni checkouts at the commits above with the listed dependencies, jq, a single visible L20X and the dataset available. Set MODEL_DIR and JUDGE_DIR to the corresponding snapshot directories. Set EVIDENCE to the absolute path of this branch's checkout. Run the first command from the baseline checkout and the second from the profile checkout.

```bash
bash "$EVIDENCE/reproduce/run.sh" baseline
bash "$EVIDENCE/reproduce/run.sh" profile
```

The client wrapper copies received audio after collecting session metrics in each arm. The judge uses the repository's evaluator on the saved transcripts. To inspect the saved timing records without running the model, run the following from this evidence checkout.

```bash
python reproduce/analyze.py baseline/raw.json
python reproduce/analyze.py profile/raw.json
```

Busy RTF divides the union of a response's stage work intervals by emitted audio duration and averages the response ratios. The analysis computes peak live sessions from exact request start and finish times. The benchmark's one-second overlap count can include a finishing session and its replacement. Client RTF measures from the last audio append before response creation through receipt of the last audio packet, divided by emitted duration. The profile also switches the Thinker language projections to FP8. The two runs compare whole deployment profiles, with one measurement each.
