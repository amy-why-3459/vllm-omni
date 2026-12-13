# Five-step CFM, English Seed-TTS at concurrency 64

All revisions served the ordered 1,088 English examples on a single L20X using their committed MiniCPM-o 4.5 default deployment YAML, 25 codec frames per packet and three frames of left context. Seed was 42, with zero client warmup requests. One additional L20X scored the recorded audio. Each revision ran once. The service completed all requests and reached 64 concurrent requests in each run.

The summary reports the arithmetic mean of the time to the last audio packet divided by the generated duration for each request. The compressed files include the per-request components, arrival times relative to the first request, the UTMOS scores and the inference device memory trace sampled at about 100 ms. The reported maximum covers the interval from the first request start through the final request end. UTMOS used balacoon/utmos at b44d848644aa5d89a6e4f180ea50452d8c162db2.

The baseline server and candidate servers used isolated checkouts. A shared client checkout changed after the baseline process had loaded the request driver and started sending requests. Its dataset and scoring modules were byte-identical across the update. Subsequent client processes used a pinned checkout of the original client revision.

[Measurement summary](summary.json)
