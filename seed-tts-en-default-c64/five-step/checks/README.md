# MiniCPM-o streaming flow encoder comparison

The check loads the checkpoint and the repository default YAML, runs flow graph initialization, then decodes a 25-frame packet and four differently sized ending packets from four English reference voices. It compares the first observed eager packed invocation in each of the ten self-attention layers against the original CosyVoice2 attention on the same input. These observations can occur during graph warmup. The aggregate HTTP speech-quality scores are reported separately in the measurement summary.

The recorded run used checkpoint `openbmb/MiniCPM-o-4_5@fb09628e98b1f55d8d5b863e0eccfcdd11bff499`, a single NVIDIA L20X and FP16 autocast. All ten layers used the packed path. The largest relative L2 output difference was 0.00096201, and the largest absolute KV cache difference was zero. [Recorded layer measurements](conformer-native.json)

From the engine repository root with the MiniCPM-o dependencies installed and a reserved CUDA device visible, run the following command. Set `CHECKS` to this directory and supply a fresh output path.

```bash
python "$CHECKS/compare_conformer.py" --model "$MODEL" --seed-tts-en "$DATASET/en" --output "$OUTPUT"
```
