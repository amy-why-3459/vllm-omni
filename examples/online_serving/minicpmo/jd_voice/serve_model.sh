#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
JD_ROOT="$(cd "$here/../../../.." && pwd)"
export JD_ROOT
export JD_ENV="${JD_ENV:-/data/$USER/scripts/env.sh}"
export MODEL_PATH="${MODEL_PATH:-/data/$USER/MiniCPM-o-5_5}"
export MODEL_PORT="${MODEL_PORT:-18757}"
export JD_PROFILE="${JD_PROFILE:-$here/../fruit_slice/thinker.yaml}"
# Keep the serving process inside its single-GPU reservation.
# shellcheck disable=SC2016
exec gpu run --gpus 1 --note "MiniCPM-o 5.5 realtime voice browser" "$@" -- bash -lc '
    cvd="${CUDA_VISIBLE_DEVICES:?}"
    source "$JD_ENV" || exit 1
    export CUDA_VISIBLE_DEVICES="$cvd"
    cd "$JD_ROOT" || exit 1
    export PYTHONPATH="$JD_ROOT${MINICPM_DEPS:+:$MINICPM_DEPS}${PYTHONPATH:+:$PYTHONPATH}"
    export VLLM_NO_USAGE_STATS=1
    exec vllm-omni serve "$MODEL_PATH" --served-model-name minicpmo-5.5 --omni \
      --trust-remote-code --host 127.0.0.1 --port "$MODEL_PORT" \
      --stage-init-timeout 900 --init-timeout 1200 --deploy-config "$JD_PROFILE"
'
