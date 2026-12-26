# MiniCPM-o 5.5 on Full-Duplex-Bench v3

One serial run covered all 100 recordings across 79 scenarios. The agent
completed 162 mock tool calls with no protocol or mock execution errors.
Both scoring methods used the same recorded sessions.

## Accuracy

| Metric | Result | Recordings |
| --- | ---: | ---: |
| Tool Pass@1, normalized exact arguments | 48% | 100 |
| Tool Pass@1, semantic arguments | 63% | 100 |
| Semantic tool pass with a correct spoken response | 59% | 100 |
| Tool selection F1 | 96.0% | 99 |
| Argument accuracy, normalized exact | 57.2% | 99 |
| Argument accuracy, semantic | 71.4% | 99 |
| Response quality, output ASR transcript | 89.9% | 99 |
| Response quality, model text | 89.0% | 100 |
| Turn taking | 99% | 100 |
| Interruption | 27.3% | 99 |
| Word error rate, macro / pooled | 19.05% / 19.14% | 100 |

The [upstream Pass@1 scorer](https://github.com/DanielLin94144/Full-Duplex-Bench/blob/35c6a95dfb0070341b148498d590b589e0f0ce55/v3/evaluate_pass_rate.py)
checks tools and arguments. With semantic scoring, 14 recordings failed tool
selection and 23 failed argument validation. Four of the 63 passing recordings
failed the additional spoken response check. The semantic tool pass rate was
46/66 for one expected call and 5/16 for three expected calls.

One recording had no recognized output words. Counting it as zero gives 95.0%
tool selection F1 and 70.7% semantic argument accuracy over all recordings.
WER compares the model's normalized output text with its synthesized speech
transcript (695 errors over 3,631 reference words).

## Timing

The 72 responses with recognized speech and no interruption contributed to
the following audio timeline metrics, measured from the end of the user turn.
Task completion marks the start of the answer's key information.

| Event | Mean (s) | Median (s) |
| --- | ---: | ---: |
| First spoken word | 1.884 | 1.28 |
| First tool call | 1.603 | 1.12 |
| Task completion | 6.598 | 5.60 |

The client processed 4,717.930 seconds of input audio in 652.274 seconds of
session wall time (ratio 0.138). The table shows elapsed time from sending
one second of input to receiving the server receipt, including transport.
This serial replay does not measure concurrent serving capacity.

| Decision | Units | P50 (ms) | P90 (ms) | P99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| All | 4,765 | 72.281 | 234.947 | 493.158 |
| Listen | 3,510 | 70.157 | 81.044 | 262.154 |
| Speak | 1,255 | 200.757 | 446.512 | 669.515 |

## Run configuration

- The server ran [revision 11aa1d6f83](https://github.com/amy-why-3459/vllm-omni/commit/11aa1d6f83c9c5da06c9cb4bb5df2c7ed259466d)
  with [the MiniCPM-o 5.5 deployment profile](../../../vllm_omni/deploy/minicpmo_5_5.yaml),
  BF16 and TP 1. Two NVIDIA L20X GPUs hosted the Thinker on one GPU and the
  Talker and Code2Wav on the other.
- The runtime used PyTorch 2.14.0+cu130 and vLLM 0.35.0 with local compatibility
  dependencies. The optional Mooncake EP and DeepGEMM libraries failed to load.
- The [recording defaults](README.md#record-and-score) used greedy decoding,
  one-second input units, a 1.7-second playback delay, no warm-up and
  `assets/ref_audio_en.wav`. The prompt and 12 instant mock tools came from
  [FDB v3 at 35c6a95](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v3).
- Parakeet TDT 0.6B v2 transcribed speech on CPU using the float ONNX export,
  `onnx-asr==0.13.0` and `onnxruntime==1.27.0`. The semantic judge was a local
  Qwen3.8-27B server with thinking disabled, temperature zero and upstream prompts.
