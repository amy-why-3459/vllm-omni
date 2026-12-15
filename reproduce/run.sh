#!/usr/bin/env bash
set -euo pipefail
arm=${1:?expected baseline or profile}
case "$arm" in
  baseline) deploy=vllm_omni/deploy/minicpmo_4_5.yaml ;;
  profile) deploy=vllm_omni/deploy/minicpmo_4_5_duplex_l20x_c8.yaml ;;
  *) exit 2 ;;
esac
: "${MODEL_DIR:?set the pinned MiniCPM-o snapshot directory}"
: "${JUDGE_DIR:?set the pinned Qwen2.5-VL judge snapshot directory}"
: "${CUDA_VISIBLE_DEVICES:?select one booked GPU}"
helpers=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
out=$(mktemp -d "${TMPDIR:-/tmp}/minicpmo-c8-${arm}.XXXXXXXX")
echo "Writing results to $out"
export BENCHMARK_DIR="$out/perf" ACC_BENCH_RESULT_DIR="$out/quality" MINICPM_PR_AUDIO_DIR="$out/audio"
mkdir -p "$BENCHMARK_DIR" "$ACC_BENCH_RESULT_DIR" "$MINICPM_PR_AUDIO_DIR" "$out/bin"
export MINICPM_PR_HELPERS="$helpers"
cat > "$out/bin/vllm" <<'WRAPPER'
#!/usr/bin/env bash
if [[ "${1-}" == bench ]]; then exec python "$MINICPM_PR_HELPERS/save_outputs.py" "$@"; fi
exec python -c 'from vllm.entrypoints.cli.main import main; main()' "$@"
WRAPPER
chmod +x "$out/bin/vllm"
export PATH="$out/bin:$PATH"
jq --arg deploy "$deploy" --arg model "$MODEL_DIR" --arg judge "$JUDGE_DIR" --arg dest "$BENCHMARK_DIR" '
 .[0].mark[0].hardware_marks.num_cards=1 |
 .[0].server_params.model=$model |
 .[0].server_params.extra_cli_args[1]=$deploy |
 .[0].server_params.extra_cli_args+=["--stage-init-timeout","1200","--init-timeout","2350"] |
 .[0].benchmark_params |= map(select(.max_concurrency==[8])) |
 .[0].benchmark_params[0].dataset_path="Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6" |
 .[0].benchmark_params[0].duplex_eval_response_root=($dest+"/responses") |
 .[0].judge_server_params.model=$judge | .[0].judge_server_params.device_index="0" |
 .[0].judge_server_params.extra_cli_args[5]=$dest |
 .[0].judge_server_params.extra_cli_args+=["--served-model-name","Qwen/Qwen2.5-VL-7B-Instruct","--max-model-len","65536"]' \
 tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json > "$out/judge-case.json"
jq 'del(.[0].judge_server_params) | .[0].benchmark_params[0].duplex_eval_evaluate=false' "$out/judge-case.json" > "$out/case.json"
python -m pytest -c pyproject.toml --rootdir="$PWD" --confcutdir="$PWD" -s -v -p no:cacheprovider \
 tests/dfx/perf/scripts/run_benchmark.py --test-config-file="$out/case.json" -m 'full_model and cuda and cards_1' --run-level full_model
python "$helpers/judge.py"
