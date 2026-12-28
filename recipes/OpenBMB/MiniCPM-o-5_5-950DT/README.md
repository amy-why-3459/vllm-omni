# MiniCPM-o 5.5 benchmark snapshot on two Ascend 950DTs

This fork records one experiment for [vLLM-Omni #13228](https://github.com/vllm-project/vllm-omni/pull/13228).
The starting point is [#13183 at f83eb30187](https://github.com/vllm-project/vllm-omni/commit/f83eb3018716510673130cfd9962ccb5fdcac84f).
Use an isolated checkout. The graph adapters here depend on that version's Turn pipeline and duplex graph interfaces.
The mainline PR covers Thinker state selection and optional causal Flow replay only.

## Environment

The experiment used the 5.5 checkpoint at revision `8d2d82f96122084356403e848b010217b9f2b30d`,
vLLM 0.36.0 at `770a0d5ea` with the model support from [vllm-project/vllm#76852](https://github.com/vllm-project/vllm/pull/76852),
vLLM-Ascend `3f7a35b5c`, CANN 9.3.0.P253, PyTorch 2.13.0+cpu, torch-npu 2.13.0.post1+dev20261216
and Transformers 5.19.0. Speech output requires a local NPU port of minicpmo-utils 2.0.2 for
device placement, autocast and reference loading. These dependencies and the media are external.

## Serving

Use commit `82834bd924dabe1db7cb465597a1fe3ad677c624` for Turn and the duplex snapshot
for the realtime endpoint. The first device runs the BF16 Thinker. The second runs the Talker and
all Code2Wav replicas. Repeated device indices designate processes sharing one device.
Run one mode at a time from the repository root. Set `MODEL_PATH` to the local checkpoint and
expose the two reserved devices as logical devices 0 and 1.

```bash
mode=duplex  # Use turn on the Turn commit.
export VLLM_TARGET_DEVICE=npu VLLM_OMNI_TARGET_DEVICE=npu
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE="$mode"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --host 127.0.0.1 \
  --port 24385 --deploy-config "recipes/OpenBMB/MiniCPM-o-5_5-950DT/$mode.yaml" \
  --parallel-stage-init --stage-init-timeout 950 --init-timeout 1100
```

## Workloads and limitations

- Turn used the English Seed-TTS set with 64 concurrent requests, no oversampling and no shuffle.
  We ran the first 128 prompts and then all 1,088 prompts on the same service.
- Duplex used the 120 PR_correction IDs from the repository's Omni-DuplexEval performance suite
  with 16 concurrent sessions, question audio, 1 fps video, the English reference and unit receipts.
  We ran the first 16 sessions and then the same 120-session list with response-level aggregation.
- Both profiles use ten Flow steps. The warm-up prompts overlap each measured set.
  S3 quantization fell back to eager execution on the 600-frame reference shape in Turn.
- The duplex experiment adapts the 4.5 streaming encoder for A5 and uses per-stream NPU
  runners for vision and text sampling. It assumes frozen inference weights.
  The benchmark exercises the configured A5 paths only. No validation on other devices, training,
  online weight updates, speaker similarity or speech recognition accuracy is implied.
