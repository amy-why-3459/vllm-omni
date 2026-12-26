# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Score completed FDB v3 recordings using the upstream evaluators and optional OpenAI-compatible judge."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np


def entries(output: Path, benchmark: dict) -> list[dict]:
    scenarios = {s["id"]: s for s in benchmark["scenarios"]}
    rows = []
    # A scenario can be spoken by several people. The manifest is keyed by recording, not scenario.
    for name in json.loads((output / "manifest.json").read_text())["recordings"]:
        result = json.loads((output / name / "result_vllm.json").read_text())
        if result["recording"] != name or result["status"] != "completed" or "asr_chunks" not in result:
            raise ValueError(f"Missing or incomplete ASR result for {name}")
        rows.append(
            {
                "scenario": scenarios[result["example_id"]],
                "calls": result["actual_tool_calls"],
                "transcript": result["transcript"],
                "result_data": result,
            }
        )
    if not rows:
        raise ValueError("Empty run")
    return rows


def word_errors(rows: list[dict]) -> dict:
    from jiwer import process_words

    def normalize(text):
        return " ".join(re.findall(r"[a-z0-9']+", text.lower()))

    stats = []
    for row in rows:
        ref = normalize(row["result_data"]["model_text"])
        if ref:
            stats.append(process_words(ref, normalize(row["transcript"])))
    words = sum(s.hits + s.substitutions + s.deletions for s in stats)
    errors = sum(s.substitutions + s.deletions + s.insertions for s in stats)
    return {
        "cases": len(stats),
        "words": words,
        "errors": errors,
        "micro": errors / words if words else None,
        "macro": mean(s.wer for s in stats) if stats else None,
    }


def performance(rows: list[dict]) -> dict:
    results = [r["result_data"] for r in rows]
    units = [u for r in results for u in r["units"]]
    wall = sum(r["wall_s"] for r in results)
    duration = sum(r["input_duration_s"] for r in results)

    def distribution(times):
        return {
            "count": len(times),
            **{f"p{p}": round(float(np.percentile(times, p)), 3) for p in (50, 90, 99) if times},
        }

    return {
        "recordings": len(rows),
        "input_s": duration,
        "session_wall_s": wall,
        "wall_over_input": wall / duration,
        "unit_ms": distribution([u["wall_ms"] for u in units]),
        "listen_ms": distribution([u["wall_ms"] for u in units if u["decision"] == "listen"]),
        "speak_ms": distribution([u["wall_ms"] for u in units if u["decision"] == "speak"]),
        "protocol_errors": sum(len(u.get("protocol_errors", [])) for u in units),
        "tool_calls": sum(len(r["actual_tool_calls"]) for r in results),
        "mock_errors": sum(c["result"].get("status") == "error" for r in results for c in r["actual_tool_calls"]),
    }


class Judge:
    """Keep the upstream prompts, share identical decisions, and surface exceptions hidden by upstream fallbacks."""

    def __init__(self, model: str):
        from openai import OpenAI

        self.client = OpenAI(timeout=120)
        self.model = model
        self.chat = SimpleNamespace(completions=self)
        self.cache = {}
        self.errors = []

    def create(self, **kwargs):
        kwargs["model"] = self.model
        kwargs["response_format"] = {"type": "json_object"}
        key = json.dumps(kwargs, sort_keys=True)
        if key not in self.cache:
            try:
                response = self.client.chat.completions.create(**kwargs)
                raw = response.choices[0].message.content.strip()
                obj = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw))
                if kwargs["messages"][0]["role"] == "user":
                    if not isinstance(obj.get("correct"), bool) or "explanation" not in obj:
                        raise ValueError("Invalid judge verdict")
                elif "key_info_start_time" not in obj:
                    raise ValueError("Invalid latency verdict")
                self.cache[key] = response
            except Exception as exc:
                self.errors.append(str(exc))
                raise
        return self.cache[key]


def main(args):
    import analyze_tool_latency as latency
    import evaluate_pass_rate as passing
    import evaluate_tool_calls as tools

    benchmark = json.loads(Path(tools.__file__).with_name("benchmark_data_v2.json").read_text())
    rows = entries(args.output, benchmark)
    judge = Judge(args.judge_model) if args.judge_model else None
    if judge:
        tools._openai_client = passing._openai_client = judge

    def extras(row):
        result = row["result_data"]
        scores = {"recording": result["recording"], "timing": latency.compute_latencies(result, judge)}
        if judge:
            # Populate the cache concurrently for the upstream aggregate functions.
            tools.evaluate_scenario(row["scenario"], row["calls"], row["transcript"], result, use_llm=True)
            passing.evaluate_scenario_pass(row["scenario"], row["calls"], use_llm=True)
            scores["backbone"] = tools.evaluate_response_quality(row["scenario"], result["model_text"], use_llm=True)
        return scores

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        details = list(pool.map(extras, rows))
    if judge and judge.errors:
        raise RuntimeError(f"{len(judge.errors)} judge failures, first: {judge.errors[0]}")
    metrics = tools.evaluate_all_v2(benchmark, rows, use_llm=bool(judge))
    passes = passing.evaluate_all_pass_rate(benchmark, rows, use_llm=bool(judge))
    timing = latency.aggregate_stats([d["timing"] for d in details if d["timing"] is not None])
    summary = {
        "judge": args.judge_model,
        "performance": performance(rows),
        "wer": word_errors(rows),
        "turn_taking": metrics["turn_taking"],
        "metrics": metrics["by_metric"],
        "pass_at_1": passes["overall_pass_rate"],
        "failures": passes["failure_breakdown"],
        "latency": metrics["latency"],
        "timing": timing,
    }
    if judge:
        summary["response_quality_backbone"] = mean(d["backbone"]["score"] for d in details)
        summary["pass_with_response"] = mean(
            int(p["passed"] and m["metrics"]["response_qual"]["score"] == 1)
            for p, m in zip(passes["scenario_results"], metrics["scenario_results"], strict=True)
        )
    out = args.output / ("judged" if judge else "exact")
    out.mkdir(exist_ok=True)
    for name, data in (("evaluation", metrics), ("pass_rate", passes), ("details", details), ("summary", summary)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-model", help="Use OPENAI_BASE_URL and OPENAI_API_KEY. Omit for offline exact scoring.")
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args())
