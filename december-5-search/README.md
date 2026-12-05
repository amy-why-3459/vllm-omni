# Independent December 5 measurements

Baseline `b78f2a1ae915c373ac44c0417bb32cf6e32f300f`, outgoing engine `98055b187fa9642fc3da8664ff6fb5b7af3b5355`.

Two fresh services used the same four Ascend 910B1 devices, frozen model weights and normalized serving arguments. Both used native BF16, eager execution, DiT TP4, text-encoder TP4, USP1, six steps, CFG 1 and a single in-flight request. Each workload had one warmup and three timed requests at seed 42. Seeds 43 and 44 were held out for pixel checks. The 1024px text-to-image workload used its default 2048×2048 generation canvas. The clock covers the request through the final byte of the PNG/base64 HTTP response.

| Workload | Independent mainline | Independent candidate | Reduction | 70% target latency |
| --- | ---: | ---: | ---: | ---: |
| 4736×3552 text to image | 19.298 s | 11.226 s | 41.83% | 5.789 s |
| 1024×1024 text to image | 4.753 s | 3.748 s | 21.15% | 1.426 s |
| 1024×1024 single-reference edit | 7.019 s | 5.199 s | 25.93% | 2.106 s |

All 18 decoded outputs matched byte for byte against both the initial and independently refreshed mainline. The candidate met 0 of the three 70% objectives.

The service-reported peak memory metric during these requests was 26,008 MB on mainline and 43,524 MB on the candidate. The candidate retains gathered weights to reduce communication.

Round 11 of the search used the validated transposed column weight view. The independent candidate adds a bound on replacement allocations when another request still holds the old weights. The independent medians above include that change.

[Individual timings, both evaluator decisions, source identity, fixed request settings and all 18 decoded RGB hashes](independent-pair.json) · [Search rounds 1–11](search-rounds.json) · [Reproduction client](../http_workload.py).

| Workload | Mainline | Candidate |
| --- | --- | --- |
| 4736×3552 text to image | [W1](mainline/W1.png) | [W1](candidate/W1.png) |
| 1024×1024 text to image | [W2](mainline/W2.png) | [W2](candidate/W2.png) |
| 1024×1024 single-reference edit | [W3](mainline/W3.png) | [W3](candidate/W3.png) |
