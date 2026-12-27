#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
for task in smoke correction switch sum late-number browse form mail dont-open side-talk; do
    if [[ -f "results/$task.json" ]]; then
        continue
    fi
    curl --noproxy '*' -fsS http://127.0.0.1:19676/health >/dev/null
    ./run.sh python run_task.py "$task" >"results/$task.log" 2>&1 || {
        tail -20 "results/$task.log"
        exit 1
    }
    grep '^SUMMARY' "results/$task.log"
    if [[ "$task" == smoke ]]; then
        python -c 'import json; r=json.load(open("results/smoke.json")); assert r["ok"] and r["units"]==r["processed"]'
    fi
done
