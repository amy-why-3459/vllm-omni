# MiniCPM-o 4.5 Omni-DuplexEval paired C8 runs

The comparison runs the same ordered 120 samples from `PR_correction` once on each revision, using the same NVIDIA L20X. Two warmups precede each timed population. The timing excludes judging. Samples can produce different numbers of speech tokens and different audio lengths. [Commits, model, dataset, protocol, sampling settings and aggregate metrics](../omni-duplex-eval.json)

| Arm | Generated text and individual judge records | Original performance records |
| --- | --- | --- |
| Merge base `7074646faf97` | [120 responses and scores](base-responses.jsonl) | [Raw timings](base-timings.json.gz) |
| Final PR `07ebf249c639` | [120 responses and scores](head-responses.jsonl) | [Raw timings](head-timings.json.gz) |

[Paired verdicts, judged text and timings by sample](paired-scores.csv) · [Listen to sample 75 from both revisions](sample-75/) · [All 120 generated final-PR WAVs and per-packet checksums](head-audio.zip) · [Actual session IDs, audio durations and PCM hashes](head-audio-manifest.json)

The final run retained PCM bytes already returned by the benchmark client. WAV encoding and writing happen after the timed section. The packet checksums, response IDs, decoded durations and DFX metrics agree for all 120 measured sessions. Warmup audio is excluded from the archive. Historical baseline C8 retained generated text and stage timings; its separately recorded sample-75 WAV is identified in its own directory. The timing JSON replaces local checkpoint, tokenizer and output-directory paths with public identifiers.

Both arms used the repository’s MiniCPM-o 4.5 nightly C8 case, the standard three-stage CUDA deployment on one GPU, 1 fps, real-time input and the question mix. The judge used the pinned Qwen2.5-VL-7B-Instruct checkpoint, video URL at 2 fps, temperature 0.1 and four workers after generation finished. The source fixture is [Hothan/Omni-DuplexEval](https://huggingface.co/datasets/Hothan/Omni-DuplexEval/tree/de63329f76daa5e0c604363ef6a2c383dfba45f6). The [WAV capture wrapper](capture_benchmark.py) wraps the normal `vllm bench serve` command using its original arguments and the runner-provided `BENCHMARK_DIR`. The [separate interruption trace](../trace.json) covers playback rollback on the final PR.
