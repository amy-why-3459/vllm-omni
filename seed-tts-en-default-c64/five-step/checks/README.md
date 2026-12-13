# MiniCPM-o streaming flow encoder comparison

For the 75-frame acoustic windows used in these component comparisons, check out engine commit `7a0c2f908da8bd4fb4b4120a775c79980b630173`. The F16 HTTP run used the 50-frame CUDA setting recorded in the measurement summary.

The check loads the checkpoint and the repository default YAML, runs flow graph initialization, then decodes a 25-frame packet and four differently sized ending packets from four English reference voices. It compares the first observed eager packed invocation in each of the ten self-attention layers against the original CosyVoice2 attention on the same input. These observations can occur during graph warmup. The aggregate HTTP speech-quality scores are reported separately in the measurement summary.

The recorded run used checkpoint `openbmb/MiniCPM-o-4_5@fb09628e98b1f55d8d5b863e0eccfcdd11bff499`, a single NVIDIA L20X and FP16 autocast. All ten layers used the packed path. The largest relative L2 output difference was 0.00096201, and the largest absolute KV cache difference was zero. [Recorded layer measurements](conformer-native.json)

From the engine repository root with the MiniCPM-o dependencies installed and a reserved CUDA device visible, run the following command. Set `CHECKS` to this directory and supply a fresh output path.

```bash
python "$CHECKS/compare_conformer.py" --model "$MODEL" --seed-tts-en "$DATASET/en" --output "$OUTPUT"
```

## Singleton reference encoder

The first eight distinct English reference files were processed through both the separate reference path and the prewarmed joint CUDA frontend. Seven produced the same acoustic tokens at every position. One differed at one of 75 positions. The smallest speaker-embedding cosine was 0.999994 and the largest relative mel L2 difference was below 0.000027. Each timed path used one call per reference. The first two separate-path calls include initialization overhead. [Per-reference measurements](singleton-reference-native.json)

Run the comparison from the engine repository root with its dependencies installed and a reserved CUDA device.

```bash
python "$CHECKS/compare_singleton_reference.py" --model "$MODEL" --seed-tts-en "$DATASET/en" --output "$OUTPUT"
```

## Wider continuation graphs

CUDA event measurements compare the same checkpoint and cached inputs through four-row and eight-row Conformer graphs. All nine combinations of batch size (8, 12, 16) and cached frames (150, 200, 250) returned identical hidden states, convolution histories and attention histories. The time for each encoder call fell by 24.4% to 43.0%. Both configurations use four reference rows and identical reference conditioning. [CUDA measurements](continuation-rows.json)

Run the comparison from the engine checkout with a reserved CUDA device.

```bash
python "$CHECKS/compare_continuation_rows.py" --model "$MODEL" --output "$OUTPUT"
```
