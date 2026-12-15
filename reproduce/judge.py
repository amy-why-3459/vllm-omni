"""Score the published responses through the same judge entry points as the in-process benchmark."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from tests.dfx.perf.scripts.run_benchmark import _start_judge_server
from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import load_samples
from vllm_omni.benchmarks.duplex.omni_duplex_eval_serving import DuplexEvalEvaluation, _evaluate_published_samples

arm = Path(os.environ["BENCHMARK_DIR"]).parent
case = json.loads((arm / "judge-case.json").read_text())[0]
bench = case["benchmark_params"][0]
(snap,) = list((arm / "perf/responses").glob("*/duplex_metrics.json"))
root = snap.parent
ids = bench["duplex_eval_ids"]
samples = load_samples(bench["dataset_path"], split=bench["duplex_eval_split"], family="all", ids=ids)
by_id = {str(s.id): s for s in samples}
assert len(ids) == len(set(ids)) == len(by_id) == 120
assert all((root / "PR_correction" / f"{id}.json").exists() for id in ids)
with _start_judge_server({**case["judge_server_params"], "device_index": "0"}) as server:
    options = DuplexEvalEvaluation(
        base_url=f"http://{server.host}:{server.port}",
        model=bench["duplex_eval_judge_model"],
        video_mode=bench["duplex_eval_judge_video_mode"],
        fps=bench["duplex_eval_judge_fps"],
        window_size=10.0,
        frame_max_side=1920,
        workers=bench["duplex_eval_eval_workers"],
        timeout_s=600.0,
    )
    result = _evaluate_published_samples(
        [SimpleNamespace(sample=by_id[id]) for id in ids], root, options, total=len(ids)
    )
assert result["status"] == "completed" and result["evaluated"] == 120
(arm / "quality/result_acc_PR_correction.json").write_text(json.dumps({"accuracy": result}, indent=2) + "\n")
