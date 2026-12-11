# MiniCPM-o 4.5 synchronous English Seed-TTS at C64

The compressed JSON files contain the benchmark client’s per-request records and aggregate results for one measured pass over all 1,088 English Seed-TTS rows. The model and tokenizer cache paths in the public records use the checkpoint’s repository ID and revision. All measurements and outputs retain their recorded values.

| Record | Server revision | vLLM | Configuration |
|---|---|---|---|
| baseline | `d4eeadee5000` | 0.34.0 | Original local baseline |
| upstream | `6cbbe636573a` | 0.35.0 | PR comparison base |
| terminal160 | `94655decadd5` | 0.35.0 | Wider terminal encoder alone |
| full224 | `9d307c645d41` | 0.35.0 | Terminal encoder, Whole-Euler and HiFT graph coverage for full payloads |

The same physical pair of NVIDIA L20X cards was dynamically allocated for these trials. One card ran inference and one scored WER and speaker similarity. The client used vLLM-Omni `d4eeadee5000` with vLLM 0.34.0. The run used zero request warmups and excluded server initialization. English Seed-TTS manifest SHA-256 is `7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f`.

The `samples` directories contain separate qualitative requests on the comparison base and candidate. Their manifests identify the exact public Seed-TTS input, request parameters, terminal response, sample rate, output frames and returned chunks. Sample runs supplied no timings to the performance comparison.
