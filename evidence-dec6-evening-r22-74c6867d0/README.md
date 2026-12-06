# Four-device MiniMax-H3-Image replay

Frozen mainline `b78f2a1ae915c373ac44c0417bb32cf6e32f300f`, previously posted PR `ec4c5d82e7b6897f27b7af91238ffd853fac1210`, candidate `74c6867d0dbfc652855a728c0b7347d7e9cc730d`.

| Workload | Mainline | Posted PR | Candidate | Reduction vs mainline | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4736×3552 text to image | 18.9270 s | 11.0435 s | 10.7310 s | 43.30% | 5.6781 s |
| 1024×1024 text to image | 4.5792 s | 2.5796 s | 2.4176 s | 47.20% | 1.3738 s |
| 1024×1024 single-reference edit | 7.3171 s | 4.6098 s | 4.3465 s | 40.60% | 2.1951 s |

0 of three latency targets passed. The decoded RGB bytes of all 18 candidate images matched both other revisions.

The three services ran under the same frozen protocol. Requests used native BF16, six denoising steps and concurrency one. Each workload used one warmup and three timed requests at seed 42, plus two quality runs at seeds 43 and 44. The 1024×1024 generation request retained the default 2048×2048 internal canvas.

[HTTP samples, RGB hashes, source revisions and evaluator results](ordered-controls.json)
