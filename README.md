# MiniMax-H3-Image on four Ascend 910B1 devices

## December 5 follow-up measurements

The [new independent measurements and full-resolution images](december-5-search/README.md) cover the row-sharded Ascend implementation.

## Earlier independent measurements

Distinct services on the same four physical Ascend 910B1 devices served three workloads with identical model weights, serving flags and input fixtures. Latencies are complete HTTP medians in seconds. Each arm used one warmup and three timed requests per workload with seed 42, plus held-out seeds 43 and 44. The candidate matched all 18 mainline RGB images after decoding. The independent measurements met 0 of the three 70% latency-reduction targets.

| Workload | Initial mainline | Independent mainline | Independent candidate | Reduction vs independent mainline | First measured output |
| --- | ---: | ---: | ---: | ---: | --- |
| 4736×3552 text to image | 19.158 | 19.019 | 13.632 | 28.32% | [Mainline](independent-mainline/W1.png) · [Candidate](independent-candidate/W1.png) |
| 1024×1024 text to image | 4.661 | 4.687 | 2.975 | 36.54% | [Mainline](independent-mainline/W2.png) · [Candidate](independent-candidate/W2.png) |
| 1024×1024 single-reference edit | 7.065 | 6.721 | 5.122 | 23.79% | [Mainline](independent-mainline/W3.png) · [Candidate](independent-candidate/W3.png) |

The measured engine source is `f0a837af1a48971ea5e92f3f195966fdaa7da262`. [Independent timings and decoded RGB hashes](reviewed-release-pair.json) · [Retained search implementation replay](final-pair.json) · [Search attempts and reference refreshes](search-attempts.json).

Stage profiling of the retained search candidate measured 11.293 s, 2.363 s and 3.695 s in denoising for W1, W2 and W3 respectively. Profiling used a separate instrumented service. [Stage and kernel timings](sixteen-tile-profile.json).

This branch contains search-round evidence for [InferRSI #1092](https://github.com/InferMatrixLab/InferRSI/issues/1092). The search galleries below hold the full-resolution PNGs from independent seed-42 requests. The first measured repetition is shown for each arm. The model release supplies the [generation request](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/492fd8c4eca666f1085f57e30738c1e0d86b3439/examples/request.t2i.json), [edit prompt](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/492fd8c4eca666f1085f57e30738c1e0d86b3439/examples/prompt.edit.txt) and [conditioning image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/492fd8c4eca666f1085f57e30738c1e0d86b3439/examples/reference1.png).

| Request | Mainline output | Candidate output |
| --- | --- | --- |
| 4736×3552 text to image | [W1](mainline/W1.png) | [W1](eager-tiles/W1.png) |
| 1024×1024 text to image | [W2](mainline/W2.png) | [W2](eager-tiles/W2.png) |
| 1024×1024 single-image edit | [W3](mainline/W3.png) | [W3](eager-tiles/W3.png) |

The [machine-readable receipts](measurements.json) hold launch flags, source and container revisions, fixture hashes, individual HTTP and server timings, peak device memory, and RGB hashes for every warmup, measured and held-out request on each arm. The [actual client](http_workload.py) prepares the HTTP request before timing and stops the timer on receipt of its entire response. To replay, fetch the three pinned fixture files into an adjacent `assets/` directory, verify with `check_assets()`, and call `render` once per workload for the warmup and each of three sequential measured repetitions. Use seeds 43 and 44 for the held-out checks.

| Workload | Mainline | CPU cache vote | CPU cache vote and eager tile groups |
| --- | ---: | ---: | ---: |
| W1 | 19.158 s | 18.387 s | 14.643 s |
| W2 | 4.661 s | 4.207 s | 3.270 s |
| W3 | 7.065 s | 6.744 s | 5.401 s |

All 18 expected decoded image pairs matched in each candidate run. The independent final assessment appears above.

## Sixteen-tile search candidate

The [sixteen-tile samples](group16/) come from runtime source `5484625da2b8b621802f7089b73d2e6d921bdf77`. All 18 decoded RGB outputs matched the original mainline. Fresh mainline and four-tile parent measurements preceded this round. The edit's first four-tile measurement was 5.401 s. Its refreshed four-tile measurement was 5.682 s, which served as the round's parent.

| Workload | Refreshed mainline | Refreshed four-tile parent | Sixteen-tile candidate | Reduction vs original mainline |
| --- | ---: | ---: | ---: | ---: |
| W1 | 18.825 s | 14.859 s | 13.867 s | 27.62% |
| W2 | 4.479 s | 3.399 s | 3.102 s | 33.46% |
| W3 | 7.068 s | 5.682 s | 5.498 s | 22.18% |

[December 6 matched four-device mainline, previous PR and repaired candidate](december-6-search/README.md)
