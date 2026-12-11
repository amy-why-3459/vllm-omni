# MiniCPM-o 4.5 colocated encoder output transfer at C32

Both revisions serve the full duplex model with a separate encoder and one combined prefill/decode worker. The baseline sends each batch through vLLM's tmpfs EC connector. The candidate negotiates a 16 MiB same-GPU CUDA IPC buffer at startup. The inference server uses one NVIDIA L20X, including two Code2Wav replicas. Both arms used the same physical GPU, vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.20.2, model checkpoint `fb09628e98` and 120 real-time audio/video clips from `Hothan/Omni-DuplexEval@de63329f76`. Each arm had two warmups and one timed pass. The judge was `Qwen/Qwen2.5-VL-7B-Instruct@cc59489813`.

The paired run used `0633fd15417e65e561c63f9ab12cc2706bb0ab18` for the baseline and `d3a8e6653824f1a4912f9eb5040763c471564e75` for the candidate. Both have the same encoder placement, language KV budgets, decoding settings and deployment YAML. The aggregate results, paired sample identifiers, timed audio packets, output transcripts, model scores and the generated WAV for sample 0 are in this directory. The per-response client first-audio metric uses the last client input append before the response was created as its origin.

| Single-L20X C32 | tmpfs EC | CUDA IPC |
|---|---:|---:|
| Sessions/s | 0.5741 | 0.5726 |
| Mean first audio (ms) | 540.8 | 523.8 |
| P99 first audio (ms) | 992.3 | 979.3 |
| Mean client RTF | 0.930 | 0.939 |
| Judged correct | 101/120 | 101/120 |

Four clips gained and four lost the all-corrections-success outcome. The single timed pass per configuration measures this workload and hardware.

## Replay

Check out the arm's code revision in vllm-omni. Replace the portable model identifier in `case.json` with the local snapshot and set `RESULT_DIRECTORY` to a writable directory. From that checkout run:

~~~sh
python -m pytest -s tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file=/path/to/case.json -m 'full_model and cuda and cards_1' --run-level full_model
~~~

The cases save responses for separate evaluation. The judge uses 2 fps video and four evaluation workers. Each `replies.json.gz` row pairs the sample ID and generated response with the judge's all-corrections-success decision.

## Transfer fixture

The fixture measures embedding transfer separately from model inference. Two processes share one GPU. The encoder has precomputed BF16 tensors with 4,096 columns and 13, 64, 208, 512 or 2,048 rows. Each arm verifies all five shapes exactly before one timed trace of 120 batches, totaling 559,349,760 bytes. Timing includes socket request/reply, packing the embedding batch, publishing, loading and synchronization. The candidate transfer trace preceded the final CUDA setup-error cleanup and test guard. The timed publish, consume and wire functions are identical to the reported candidate revision. Run the fixture from the corresponding checkout with `PYTHONPATH` pointing at that checkout.

~~~sh
python /path/to/transfer.py baseline
python /path/to/transfer.py candidate
~~~
