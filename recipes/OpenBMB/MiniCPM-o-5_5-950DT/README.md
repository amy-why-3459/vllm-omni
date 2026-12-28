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

Use commit `82834bd924dabe1db7cb465597a1fe3ad677c624` for Turn and `e400b15ecaf79c74c8483eb563157238b148f3fe`
for the realtime endpoint. The first device runs the BF16 Thinker. The second runs the Talker and
all Code2Wav replicas. Repeated device indices designate processes sharing one device.
Run one mode at a time from the repository root. Set `MODEL_PATH` to the local checkpoint and
expose the two reserved devices as logical devices 0 and 1. Set `mode=turn` for Turn.

```bash
mode=duplex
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

## Client commands

Use the same checkout and environment as the matching server. Set `DATASET_PATH` to the directory containing
`en/meta.lst` for Seed-TTS or to the `PR_correction.jsonl` manifest for Omni-DuplexEval, with its local media.
Run the applicable block in a fresh Bash shell after the corresponding health check succeeds.

### Seed-TTS

```bash
set -eo pipefail
set -u
: "${MODEL_PATH:?Set MODEL_PATH to the local 5.5 checkpoint}"
: "${DATASET_PATH:?Set DATASET_PATH}"
RUN="${RESULT_DIR:-$PWD/bench-results-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RUN"
RUN="$(cd "$RUN" && pwd)"
port="${PORT:-24385}"
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn
for count in ${COUNTS:-"128 1088"};do
 for n in $count;do
  dir="$RUN/seed$n"; mkdir -p "$dir"
  echo "BENCH seed$n $(date -Iseconds)"
  timeout 1800s vllm-omni bench serve --omni --host 127.0.0.1 --port "$port" --model "$MODEL_PATH" --trust-remote-code --backend openai-chat-omni \
   --endpoint /v1/chat/completions --dataset-name seed-tts --dataset-path "$DATASET_PATH" --seed-tts-locale en --no-oversample --disable-shuffle --num-prompts "$n" --max-concurrency 64 --num-warmups 0 --ready-check-timeout-sec 0 \
   --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
   --percentile-metrics ttft,audio_ttfp,audio_rtf,e2el,audio_duration --metric-percentiles 50,95,99 --omni-request-timeout-s 240 --save-result --save-detailed --result-dir "$dir" --result-filename results.json >"$dir/client.log" 2>&1
 done
done
```

### Omni-DuplexEval

```bash
set -eo pipefail
set -u
: "${MODEL_PATH:?Set MODEL_PATH to the local 5.5 checkpoint}"
: "${DATASET_PATH:?Set DATASET_PATH}"
RUN="${RESULT_DIR:-$PWD/bench-results-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RUN"
RUN="$(cd "$RUN" && pwd)"
port="${PORT:-24385}"
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=duplex
COUNTS=${COUNTS:-"16 120"}
for n in $COUNTS;do
 bench="$RUN/duplex$n"
 mkdir -p "$bench"
 echo "BENCH duplex$n $(date -Iseconds)"
 data="$bench/pr_correction.jsonl"
 python - "$DATASET_PATH" "$n" "$data" <<'PY'
import json,sys
from pathlib import Path
ids='0,2,3,4,5,7,8,9,10,11,12,13,14,15,16,17,18,20,21,22,23,24,25,26,27,28,29,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,72,74,75,76,77,78,79,80,81,82,84,85,86,87,90,92,93,94,95,96,97,98,99,100,101,102,103,104,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132'.split(',')[:int(sys.argv[2])]
rows={str(row['id']):row for row in map(json.loads,open(sys.argv[1]))}
with open(sys.argv[3],"w") as f:
 for i in ids:
  r=rows[i]
  for k in ('question_audio','video'):
   p=Path(r[k])
   if not p.is_absolute():p=Path(sys.argv[1]).resolve().parent/p
   assert p.is_file(),p
   r[k]=str(p)
  print(json.dumps(r),file=f)
PY
 timeout 2100s vllm-omni bench serve --omni --backend openai-realtime-duplex \
 --dataset-name omni-duplex-eval --dataset-path "$data" --model "$MODEL_PATH" \
 --base-url "http://127.0.0.1:$port" --endpoint /v1/realtime --trust-remote-code \
 --duplex-eval-ref-audio "$MODEL_PATH/assets/ref_audio_en.wav" \
 --duplex-eval-response-root "$bench/responses" --duplex-eval-split PR_correction \
 --num-prompts "$n" --max-concurrency 16 --num-warmups 0 --disable-shuffle \
 --duplex-eval-fps 1 --duplex-eval-mix question --duplex-metric-aggregation response \
 --extra-body '{"unit_receipts":true}' --ready-check-timeout-sec 0 --omni-request-timeout-s 900 \
 --percentile-metrics ttft,audio_ttfp,audio_rtf,e2el,audio_duration --metric-percentiles 50,95,99 \
 --result-dir "$bench" --result-filename results.json --save-result --save-detailed >"$bench/client.log" 2>&1
done
```
