# Omni-DuplexEval client prefetch A/B

| Client | Revision | Batch wall (s) | Output PCM (s) | Batch RTF | Correction |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | f0e6d4ec7b | 644.847 | 540.96 | 1.19204 | 99/120 |
| candidate | cb0a29255d | 629.754 | 555.28 | 1.13412 | 100/120 |

Both arms used a fresh server at `ad688ea3a72fea748c5df83088bcf65080575440` and client-parent judge code on the same L20X. Both used `openbmb/MiniCPM-o-4_5@fb09628e98b1f55d8d5b863e0eccfcdd11bff499`, `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6` (the repository's 120 PR_correction IDs, question mix, C8, 1 FPS real-time input) and judge `Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5` (video_url, 2 FPS). Each client was measured once. The seed was 0. The server used its checkpoint sampling defaults.

Each directory contains the raw benchmark record with local paths replaced by model/dataset identifiers or `$OUT`, the per-ID returned text, metadata and judge records, and a summary. The separate `audio-examples` files are generated model outputs for IDs 0 and 2 from an additional unscored C1 playback using the same checkpoints and service revision. The WAVs and received PCM chunk lengths illustrate the outputs. They were excluded from the C8 performance and correction comparison.

The public dataset contains the input audio/video for each ID. Both clients used the same ordered IDs from `tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json`.
