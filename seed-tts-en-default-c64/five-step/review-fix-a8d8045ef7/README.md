# Corrected two-rate Conformer history and reference warmup

The timed server used revision `a8d8045ef7add81044d190aecf998dfb4a6dcdc4` and the committed default asynchronous MiniCPM-o 4.5 deploy YAML. One NVIDIA L20X served the ordered 1,088 English Seed-TTS requests. A second L20X scored their saved waveforms. The same inference device served the historical PR-free run. The model snapshot was `openbmb/MiniCPM-o-4_5@fb09628e98b1f55d8d5b863e0eccfcdd11bff499`, and the ordered manifest SHA-256 was `7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f`. Both runs used seed 42, concurrency 64, no client warmups, five Euler steps and 25 codec frames per packet with three frames of left context. Each revision ran once.

The pinned service environment used Python 3.12.13, vLLM 0.35.0, PyTorch 2.14.0+cu130, CUDA 13.0, Transformers 5.20.2 and step-audio2 1.0.0. The HTTP client revision, its package tree and the four initialized stage replicas are in [runtime.json](runtime.json).

| Record | Contents |
|---|---|
| [Summary](summary.json) | RTF, first packet, throughput, 100 ms underruns, stage means, WER, speaker similarity, UTMOS and request-window peak device memory |
| [Per-request data](request-metrics.json.gz) | Arrival relative to the first request, end-to-end latency, time to the last packet, audio duration, 100 ms device memory trace and individual UTMOS scores |
| [Playback traces](packet-traces.json.gz) | Every packet arrival and PCM byte count, per-request stage generation times and the repository's continuity measurements |
| [First request](first/record.json) | Exact synthesis text, returned text, reference, packet times and PCM hashes for the [complete WAV](first/utterance.wav) and each packet |
| [Longest generated utterance](longest/record.json) | Maximum generated duration in this workload, text and audio timings, RTF and packet records for the [complete WAV](longest/utterance.wav) |
| [PR-free baseline](../before.json.gz) | Corresponding baseline request metrics and the [paired first utterance](../samples/before/record.json) |
| [Previous F17 run](../f17.json.gz) | Corresponding F17 request metrics and the [paired first utterance](../samples/f17/record.json) |

Mean RTF is the arithmetic mean of time from request arrival to final audio packet divided by the generated audio duration for each request. Peak memory is the highest whole-device reading within the timed request window. WER and WavLM similarity use the benchmark's Seed-TTS evaluators. UTMOS uses `balacoon/utmos@b44d848644aa5d89a6e4f180ea50452d8c162db2` on the same saved 24 kHz PCM. Each packet WAV was reconstructed from the saved utterance at the byte boundary recorded by the client.

The [Conformer check](verify_conformer_history.py) builds one low-rate and one high-rate layer from CosyVoice2, trims a 100-token attention history, and feeds the next 25-token packet to the real encoder. It compares the previous flat trim and the corrected trim against independently selected frame indices at both rates. Run the script from the candidate checkout with its package on `PYTHONPATH`. [Recorded maximum absolute errors](conformer-history.json)

The final PR head `e2af8354326cf49e0ad2185165b67560ffd21940` adds a nightly metadata assertion update and documentation after the timed run. The measured and published versions share the entire `vllm_omni` Git tree `a89b79bf84c67219358b4e14e9021ae1bc2f444e`, including the deployment configuration.
