#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Start both local processes. GPU ownership is scoped to serve_model.sh.
set -eu
cd "$(dirname "$0")"
export FRUIT_ENV_SCRIPT="${FRUIT_ENV_SCRIPT:-/data/$USER/scripts/env.sh}"
# shellcheck source=/dev/null
source "$FRUIT_ENV_SCRIPT" || exit 1
export MODEL_PORT="${MODEL_PORT:-18755}"
web_port="${WEB_PORT:-7865}"
web_args=()
if [[ "${FRUIT_AUDIO:-0}" == 1 ]]; then
    web_args+=(--ref-audio "${MODEL_PATH:-/data/$USER/MiniCPM-o-5_5}/assets/ref_audio_zh.wav")
fi
if [[ -z "${MINICPM_DEPS:-}" && -f ../../../../../deps/vllm/model_executor/models/minicpmo5_5.py ]]; then
    export MINICPM_DEPS
    MINICPM_DEPS="$(realpath ../../../../../deps)"
    if [[ -d ../../../../../hf_modules ]]; then
        export HF_MODULES_CACHE
        HF_MODULES_CACHE="$(realpath ../../../../../hf_modules)"
    fi
fi
FRUIT_MODEL_STATE="$(mktemp)"
export FRUIT_MODEL_STATE
python -u server.py --port "$web_port" --model-port "$MODEL_PORT" --model-state "$FRUIT_MODEL_STATE" "${web_args[@]}" &
web_pid=$!
trap 'kill "$web_pid" 2>/dev/null || true; wait "$web_pid" 2>/dev/null || true; rm -f "$FRUIT_MODEL_STATE"' EXIT
sleep 1
kill -0 "$web_pid" || exit 1
echo "Open http://127.0.0.1:$web_port/ — the AI button needs the model to finish loading."
./serve_model.sh "$@"
