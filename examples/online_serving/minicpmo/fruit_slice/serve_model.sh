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
case "${FRUIT_AUDIO:-0}" in
    0) gpus=1; export FRUIT_PROFILE="$here/thinker.yaml" ;;
    1) gpus=2; export FRUIT_PROFILE="$FRUIT_ROOT/vllm_omni/deploy/minicpmo_5_5.yaml" ;;
    *) echo "FRUIT_AUDIO must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n "${FRUIT_MODEL_STATE:-}" ]]; then echo "queued $$" > "$FRUIT_MODEL_STATE"; fi
# Expand CUDA_VISIBLE_DEVICES inside the GPU reservation.
# shellcheck disable=SC2016
exec gpu run --gpus "$gpus" --note "MiniCPM-o 5.5 fruit Slice" "$@" -- bash -lc '
    cvd="${CUDA_VISIBLE_DEVICES:?}"
    source "$FRUIT_ENV_SCRIPT" || exit 1
    export CUDA_VISIBLE_DEVICES="$cvd"
    export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=duplex
    if [[ -n "${FRUIT_MODEL_STATE:-}" ]]; then echo "loading $$" > "$FRUIT_MODEL_STATE"; fi
    cd "$FRUIT_ROOT" || exit 1
    export VLLM_NO_USAGE_STATS=1
    export PYTHONPATH="$FRUIT_ROOT${MINICPM_DEPS:+:$MINICPM_DEPS}${PYTHONPATH:+:$PYTHONPATH}"
    exec vllm-omni serve "$MODEL_PATH" --served-model-name minicpmo-5.5 --omni \
        --trust-remote-code --host 127.0.0.1 --port "$MODEL_PORT" \
        --stage-init-timeout 900 --init-timeout 1200 --parallel-stage-init --deploy-config "$FRUIT_PROFILE"
'
