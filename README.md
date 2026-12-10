# Single-GPU MiniCPM-o 4.5 duplex encoder placement

The two directories hold C16 and C32 runs. Each compares the standard in-process encoder on the base revision with a separate encoder process sharing the physical GPU with the PD worker on the candidate revision. All stages run on the same NVIDIA L20X. The judge runs on that GPU after generation.

Each comparison.json records the server revisions, dataset revision, ordered sample IDs, aggregate metrics, measurement counts, peak concurrency and paired outcomes. Each paired.csv includes both judged transcripts. Each arm includes the following files.

| File | Contents |
|---|---|
| case.json and deployment.yaml | Model and dataset selection, WebSocket and judge options, effective deployment with the concurrency and KV overrides |
| benchmark.json.gz | Detailed serving result with portable checkpoint identifiers |
| duplex-metrics.json.gz | Per-response client timing, stage timing, token counts, busy time and per-session statistics |
| score.json and replies.json.gz | Judge summary and all 120 generated transcripts with correction outcomes |
| sample-0.wav and sample-0-events.json | The formal sample 0 output as received over the WebSocket and the client event timeline |
| audio-packets.json.gz | Raw arrival times and PCM packet sizes for voiced responses |
| gpu-samples.csv | One-second samples from the allocated GPU during warmup and generation, with timestamp, GPU UUID, used MiB and utilization percentage |
| encoder-placement.txt | The candidate's startup GPU UUID, consumer/producer process IDs and observed operations |

## Replay setup

Use the base and candidate commits recorded in each comparison. Install vLLM 0.35.0, PyTorch 2.14.0+cu130 and Transformers 5.20.2. Select one GPU and make the two pinned Hugging Face snapshots available. The case uses the repository's tests/dfx/perf/scripts/run_benchmark.py entry point. Set the model and judge paths to their local snapshots and set RESULT_DIRECTORY in the case to a writable directory.

For generation, remove judge_server_params and set benchmark_params[0].duplex_eval_evaluate to false. Run the following from the selected checkout.

~~~bash
python -m pytest -s tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file=<generation-case.json> \
  -m 'full_model and cuda and cards_1' --run-level full_model
~~~

For scoring, use the saved responses and the judge settings from case.json to evaluate the PR_correction split with vllm_omni.benchmarks.duplex.omni_duplex_eval_serving._evaluate_published_samples. The comparison uses four judge workers and video_url input at 2 fps. The complete 120-sample set enters the accuracy denominator.

Client first audio, client RTF and busy RTF are the repository's response-aggregated metrics. The accuracy columns report the fraction of clips where every required correction passed. The paired CSV also identifies clips that were silent or had empty judged text. GPU memory is the device-wide maximum sampled at one-second intervals. Audio continuity uses the repository's compute_continuity_stats on individual voiced responses with a 100 ms underrun threshold. Each arm was measured once.
