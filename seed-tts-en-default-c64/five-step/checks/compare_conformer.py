"""Compare the packed and native attention outputs in the MiniCPM-o flow encoder."""

import json
import argparse
from pathlib import Path
from types import SimpleNamespace

import soundfile
import torch
import yaml
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav, _stage_matmul_policy
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import _codec_tensor
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import PromptFeatures

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="Local MiniCPM-o 4.5 checkpoint directory")
parser.add_argument("--seed-tts-en", required=True, type=Path, help="English Seed-TTS directory containing meta.lst")
parser.add_argument("--output", required=True, type=Path, help="Path for the comparison JSON")
args = parser.parse_args()
model = args.model
profile_path = Path("vllm_omni/deploy/minicpmo_4_5.yaml")
deploy = yaml.safe_load(profile_path.read_text())
extra = {
    **deploy["connectors"]["connector_of_shared_memory"]["extra"],
    **deploy["platforms"]["cuda"]["connectors"]["connector_of_shared_memory"]["extra"],
}
# Prompt feature extraction precedes the profiled range. Its optional capture needs a vLLM platform worker.
extra.update(token2wav_s3_cuda_graph=False, token2wav_spk_cuda_graph=False)
config = SimpleNamespace(
    model_config=SimpleNamespace(model=model, stage_connector_config={"extra": extra}),
    scheduler_config=SimpleNamespace(max_num_seqs=64),
)
folder = args.seed_tts_en
references = list(dict.fromkeys(s.split("|")[2] for s in (folder / "meta.lst").read_text().splitlines()))[:4]
stage = MiniCPMO45Code2Wav(vllm_config=config)
stage._build_backend()
backend = stage.backend
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.flow_attention import CudaFlowSelfAttention
from cosyvoice2.transformer.attention import RelPositionMultiHeadedAttention
from unittest.mock import patch

layers = [m for m in backend.flow.encoder.modules() if isinstance(m, CudaFlowSelfAttention)]
assert len(layers) == 10, len(layers)
values = {}
observed = {}
impl = CudaFlowSelfAttention.forward


def checked(self, query, key, value, mask=None, pos_emb=None, cache=None):
    res = impl(self, query, key, value, mask, pos_emb, cache)
    if not torch.cuda.is_current_stream_capturing() and self not in observed:
        observed[self] = dict(
            dtype=str(query.dtype),
            same=query is key and query is value,
            inference=self.linear_q.weight.is_inference(),
            autocast=torch.is_autocast_enabled("cuda"),
            packed=hasattr(self, "_packed_flow_qkv"),
        )
        if observed[self]["packed"]:
            ref, kv = RelPositionMultiHeadedAttention.forward(
                self, query, key, value, mask=mask, pos_emb=pos_emb, cache=cache
            )
            error = float((ref.float() - res[0].float()).norm() / ref.float().norm().clamp_min(1e-6))
            cache_error = float((res[1].float() - kv.float()).abs().max())
            values[self] = dict(relative_l2=error, cache_max_error=cache_error)
    return res


with (
    patch.object(CudaFlowSelfAttention, "forward", checked),
    torch.inference_mode(),
    _stage_matmul_policy(stage._tf32_mode),
):
    stage.capture_auxiliary_graphs()
    features = []
    for ref in references:
        samples, rate = soundfile.read(folder / ref, dtype="float32")
        _, entry = stage._materialize_runtime_prompt(samples, rate)
        features.append(backend.prepare_prompt(entry.cache_id, entry.path))
    combined = PromptFeatures(
        cache_key=("", ""),
        speech_tokens=torch.cat([f.speech_tokens for f in features]),
        speaker_embedding=torch.cat([f.speaker_embedding for f in features]),
        mels=torch.cat([f.mels for f in features]),
    )
    tokens = combined.speech_tokens[:, :28].contiguous()
    tokens = torch.stack([_codec_tensor(row, row) for row in tokens])
    assert tokens.dtype == torch.long
    assert len(tokens) == 4 and tokens.shape[1] == 28
    assert combined.speech_tokens.size(1) == extra["flow_reference_max_codec_frames"] == 75
    assert combined.mels.size(1) == 150
    tail_tokens = [tokens[i, :n] for i, n in enumerate((8, 13, 19, 25))]

    def tail(states):
        return backend.decode_ragged_batch(tail_tokens, features, states, last_chunks=[True] * 4, discard_final=True)

    states = backend._create_initial_states(combined, 4)
    _, cont = backend.decode_batch(tokens, features, states, last_chunk=False)
    audios, _ = tail(cont)
    torch.cuda.synchronize()
    packed = sum(hasattr(m, "_packed_flow_qkv") for m in layers)
    report = dict(
        packed_layers=packed, observations=list(observed.values()), errors=list(values.values()), waveforms=len(audios)
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    assert packed == len(observed) == len(values) == 10, report
    assert (
        max(v["relative_l2"] for v in values.values()) < 0.01
        and max(v["cache_max_error"] for v in values.values()) < 0.05
    )
