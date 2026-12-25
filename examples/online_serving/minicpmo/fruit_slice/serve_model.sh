#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
export FRUIT_ENV_SCRIPT="${FRUIT_ENV_SCRIPT:-/data/$USER/scripts/env.sh}"
export MODEL_PATH="${MODEL_PATH:-/data/$USER/MiniCPM-o-5_5}"
export MODEL_PORT="${MODEL_PORT:-18755}"
FRUIT_ROOT="$(cd "$here/../../../.." && pwd)"
export FRUIT_ROOT
export FRUIT_PROFILE="$here/thinker.yaml"
if [[ -n "${FRUIT_MODEL_STATE:-}" ]]; then echo "queued $$" > "$FRUIT_MODEL_STATE"; fi
# Expand CUDA_VISIBLE_DEVICES inside the GPU reservation.
# shellcheck disable=SC2016
exec gpu run --gpus 1 --note "MiniCPM-o 5.5 fruit Slice" "$@" -- bash -lc '
    cvd="${CUDA_VISIBLE_DEVICES:?}"
    source "$FRUIT_ENV_SCRIPT" || exit 1
    export CUDA_VISIBLE_DEVICES="$cvd"
    if [[ -n "${FRUIT_MODEL_STATE:-}" ]]; then echo "loading $$" > "$FRUIT_MODEL_STATE"; fi
    cd "$FRUIT_ROOT" || exit 1
    export VLLM_NO_USAGE_STATS=1
    export PYTHONPATH="$FRUIT_ROOT${MINICPM_DEPS:+:$MINICPM_DEPS}${PYTHONPATH:+:$PYTHONPATH}"
    exec vllm-omni serve "$MODEL_PATH" --served-model-name minicpmo-5.5 --omni \
        --trust-remote-code --host 127.0.0.1 --port "$MODEL_PORT" \
        --stage-init-timeout 900 --init-timeout 1200 --deploy-config "$FRUIT_PROFILE"
'
