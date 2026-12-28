# MiniCPM-o 4.5 on one Ascend 950DT

This branch stores reproducibility data for the Talker change. The source PR contains no generated binaries.

| Arm | Runtime | Available media |
| --- | --- | --- |
| [base01](base01) | Upstream, with the common CFM tile fix | [c8 WAV](base01/c8r1/0000.wav) · [c32 WAV](base01/c32r1/0000.wav) · [chunks](base01/c32r1/chunks/) · [scores](base01/quality.json) |
| [opt01](opt01) | Talker change with the same CFM fix | [c8 WAV](opt01/c8r1/0000.wav) · [c32 WAV](opt01/c32r1/0000.wav) · [chunks](opt01/c32r1/chunks/) · [scores](opt01/quality.json) |
| [longbase](longbase) and [longopt](longopt) | Fresh servers, same two configurations | [base WAV](longbase/c1r1/0000.wav) · [candidate WAV](longopt/c1r1/0000.wav) · [synthesis text](long.txt) |
| [fused02](fused02) | Extra exercise of the opt-in batch path on the candidate | [c32 WAV](fused02/c32r1/0000.wav) · [chunks](fused02/c32r1/chunks/) |

## Environment and comparison

- Base `4a2e7c1442a729e1d3212d07c2ecad210f934eeb`, candidate `f988c93acbe4a99bed8b11310a9c338b8d32baa5`. Upstream added a LingBot test after initial measurements on `babe79def370b67fa8a332994523fb0a4aa37f5e`. Its entire runtime is identical to the new base. The short comparison used candidate code before final comment and docstring edits. All 3,046 Python and YAML hashes were checked against the source bundles. Two Python files changed afterwards, with identical executable ASTs after excluding docstrings. Long and optional runs used the final implementation.
- Both serving arms replaced only `vllm_omni/platforms/npu/models/minicpmo_cfm_layer_norm.py` with the version at `8a5996d2bd0ebb027f1f9f9981c4508d038dbce6` from [#13116](https://github.com/vllm-project/vllm-omni/pull/13116). This independent A5 tile limit lets the Code2Wav stage start. Its Talker guard was excluded on both sides. The A5 pytest runs used the actual source trees without this overlay.
- Single 950DT (86,016 MiB) per server, TP=PP=1, stages 0/1/2 co-located, same host with independent single-card jobs and shared CPU. Short base and candidate used different cards. Server lifetimes overlapped. This is an observed comparison on a shared host, with possible scheduling variance. Each service used a fresh process, default NPU stage limits of eight and the stock graph configuration. Only fused02 flips `fused_batch_decode` to true. No change to the shipped defaults.
- Python 3.12.16, vLLM 0.36.0+empty (770a0d5ea), vLLM-Ascend A5 3f7a35b5c, torch 2.13.0+cpu, torch-npu 2.13.0.post1+dev20261216, CANN 9.3.0.P253, driver 25.6.rc3, triton-ascend 3.6.0+dev20261215, Transformers 5.19.0. No CUDA. ModelScope OpenBMB/MiniCPM-o-4_5 at 57e2a63b47677b063558c717054de405d88a43d1. See [hashes](inputs.sha256) for the weight files, reference and evaluation inputs.
- Use the same Seed-TTS EN split for both arms. The client preserves input order, reference, seed 42, temperature 0, the TTS template, and the same sampling and length limits. Scheduling and Talker sampling can vary. Output waveforms need not be bit-identical.

## Reproduce

Use a separate clean checkout at each revision, with that tree first on PYTHONPATH and an Ascend environment matching the above. Set MODEL, PORT, SEED_ROOT and EVIDENCE to your local checkpoint, port, Seed-TTS root and this evidence checkout. From the source checkout run the following.

```bash
git fetch https://github.com/vllm-project/vllm-omni.git refs/pull/13116/head
file=vllm_omni/platforms/npu/models/minicpmo_cfm_layer_norm.py
git show "8a5996d2bd0ebb027f1f9f9981c4508d038dbce6:$file" > "$file"
export PYTHONPATH="$PWD:$PYTHONPATH" HF_HUB_OFFLINE=1 VLLM_TARGET_DEVICE=npu VLLM_OMNI_TARGET_DEVICE=npu
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
vllm-omni serve "$MODEL" --omni --trust-remote-code --deploy-config "$PWD/vllm_omni/deploy/minicpmo_4_5.yaml" \
  --host 127.0.0.1 --port "$PORT" --stage-init-timeout 1200 --init-timeout 1600 --log-stats
```

In an empty output directory after health is ready, run `bash "$EVIDENCE/replay.sh"` with exported PORT and SEED_ROOT. For the long check use a fresh server and run `bash "$EVIDENCE/replay.sh" long` in another empty directory. The wrapper groups the original client commands. Use Python with aiohttp, numpy and soundfile. Each run starts with a non-streaming request from [smoke.py](smoke.py), saved as response.json (text and terminal reason) and reply.wav. Warmups take 3, 24 and 48 distinct prompts at offsets 1050, 1020 and 960. Then each of three rounds runs the first 8/64/96 rows at concurrency 1/8/32 in that order. Long runs use only the first warmup and three repetitions of the longer passage with row 0's speaker reference. The extra opt-in run uses the short schedule.

## Reading the evidence

- [Base stats](base01/stats.json) and [candidate stats](opt01/stats.json) use all measured requests at each concurrency. Latencies are in seconds. TTFP is the arrival of the first non-empty PCM chunk. RTF is last audio arrival divided by generated duration. E2E includes the final SSE marker. Each round's perf.json reports wall time, client concurrency, rates and input digest. RPS in stats.json averages per-round rates. The JSONL records retain actual per-request timings, token usage, chunk sizes, arrivals, terminal reason, audio digest and text parity. For privacy, reference audio is omitted, absolute paths removed, and the texts outside the examples replaced by hashes. Raw per-round records and all signal checks are included.
- Each c1r1, c8r1 and c32r1 sample is row zero, “Get the trust fund to the bank early.” The long runs substitute the passage in long.txt. See the corresponding requests.jsonl record for the exact returned text and input. Example audio is generated 24 kHz mono signed 16-bit PCM. Each chunks directory contains the received PCM payloads split at the recorded byte offsets, after decoding base64 and stripping the initial WAV header. Concatenation matches 0000.wav frame data. These are decoded chunks, without the SSE envelope. Each complete stream passed the final marker and duration checks.
- To reproduce the summaries, run `python metrics.py /path/to/vllm-omni base01 opt01 longbase longopt fused02` here. The script calls the upstream continuity metric from the first argument, with a 100 ms threshold. Server timing.txt contains de-identified OmniTiming entries in completion order. The first is the cold request. Later rows are grouped by sequential run boundaries. Where a stage is absent its count is lower. These rounded, overlapping stage times cannot be summed. Transfer times below log precision, separate response encoding, idle and postprocessing costs are unresolved. HBM traces are device-wide samples at roughly three-second intervals, so their maxima are lower bounds on peaks. captures.txt contains selected graph events and errors. Some messages log only once per shape.
- For **offline scoring** use [score.py](score.py) from an evaluation directory with local Whisper-large-v3 in whisper/, the WavLM-Large speaker verification checkpoint, matching sv_code implementation, and seed/en/. Run `python score.py "$RUN" --device npu:0 --metric wer --batch-size 16`, then the same with `--metric sim` and `--metric report`. For each arm the measured files were indexed consecutively by concurrency, round, row and scored together, checking file hashes. The scorer uses independent local weights, Transformers 5.19.0 FP32 greedy English ASR, jiwer 4.0.0 word counts after normalization, and WavLM-Large ECAPA speaker cosine. It uses the same torch/NPU versions in an offline environment. It does not invoke vLLM. See per-row counts and SIM in each measured requests.jsonl. No subjective listening test or equivalence margin was used. The long runs have signal and text checks only. For the optional arm, only the 96 streams from c32r1 were scored for quality. All three arms had 15 errors in 1,035 words on this subset. SIM was 0.4410 (base), 0.4416 (candidate) and 0.4408 (optional).
