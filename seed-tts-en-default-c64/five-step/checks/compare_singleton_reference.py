"""Compare original singleton feature extraction and the warmed frontend on actual speakers."""

import argparse
import json
import time
from pathlib import Path
import soundfile as sf
import torch
import yaml
from vllm.config import ModelConfig, VllmConfig
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav, _stage_matmul_policy

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--seed-tts-en", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
model = args.model
cfg = yaml.safe_load(Path("vllm_omni/deploy/minicpmo_4_5.yaml").read_text())
key = "connector_of_shared_memory"
extra = {**cfg["connectors"][key]["extra"], **cfg["platforms"]["cuda"]["connectors"][key]["extra"]}
config = VllmConfig()
config.model_config = ModelConfig.__new__(ModelConfig)
config.model_config.model = model
config.model_config.multimodal_config = None
config.model_config.stage_connector_config = {"extra": extra}
config.scheduler_config.max_num_seqs = 64
stage = MiniCPMO45Code2Wav(vllm_config=config)
stage._build_backend()
backend = stage.backend
dataset = args.seed_tts_en
refs = list(dict.fromkeys(line.split("|")[2] for line in (dataset / "meta.lst").read_text().splitlines()))
rows = []
with torch.inference_mode(), _stage_matmul_policy(stage._tf32_mode):
    backend.warm_reference_tokenizer(samples=144000, max_rows=4)
    combined = backend._normalized_reference_graph
    for ref in refs[:8]:
        wave, rate = sf.read(dataset / ref, dtype="float32")
        _, entry = stage._materialize_runtime_prompt(wave, rate)
        tag, path = entry.cache_id, entry.path
        backend._normalized_reference_graph = None
        t = time.perf_counter()
        a = backend.prepare_prompt(tag, path)
        torch.cuda.synchronize()
        base_ms = (time.perf_counter() - t) * 1000
        backend._prompt_features.pop((tag, path))
        backend._normalized_reference_graph = combined
        hits = combined.graph.get_cumulative_stats()["graph_hits"]
        t = time.perf_counter()
        b = backend.prepare_prompt(tag, path)
        torch.cuda.synchronize()
        new_ms = (time.perf_counter() - t) * 1000
        assert combined.graph.get_cumulative_stats()["graph_hits"] == hits + 1
        assert a.speech_tokens.shape == b.speech_tokens.shape and a.mels.shape == b.mels.shape
        row = dict(
            reference=ref,
            original_ms=base_ms,
            joint_ms=new_ms,
            equal_token_fraction=float((a.speech_tokens == b.speech_tokens).float().mean()),
            relative_mel_l2=float((a.mels.float() - b.mels.float()).norm() / a.mels.float().norm()),
            speaker_cosine=float(
                torch.nn.functional.cosine_similarity(a.speaker_embedding.float(), b.speaker_embedding.float())
            ),
        )
        rows.append(row)
        print(row, flush=True)
args.output.write_text(json.dumps(rows, indent=2) + "\n")
