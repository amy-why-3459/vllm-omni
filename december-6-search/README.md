# December 6 four-device comparison

Baseline `b78f2a1ae915c373ac44c0417bb32cf6e32f300f`, previous PR `f0a837af1a48971ea5e92f3f195966fdaa7da262`, experimental candidate `ec4c5d82e7b6897f27b7af91238ffd853fac1210`.

| Workload | Mainline | Existing PR | Repaired candidate | Reduction vs mainline | 70% latency threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4736×3552 text to image | 18.876 s | 13.753 s | 10.766 s | 42.96% | 5.663 s |
| 1024×1024 text to image | 4.557 s | 3.090 s | 2.535 s | 44.37% | 1.367 s |
| 1024×1024 single-reference edit | 6.951 s | 5.614 s | 4.527 s | 34.87% | 2.085 s |

0 of three latency targets passed. All 18 candidate outputs matched both controls after RGB decoding, including held-out seeds 43 and 44.

The client sent one request at a time and stopped its clock after reading the complete HTTP response. Each scenario used one warmup and three timed seed-42 requests, six denoising steps and native precision. The smaller generation request retained its default 2048×2048 internal canvas. All services used the same four Ascend 910B1 devices, and the mainline measurement also served as the search reference for this window.

[Per-request clocks, service identities, RGB hashes and evaluator results](ordered-controls.json)
