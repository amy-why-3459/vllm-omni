"""Compare identical, checkpoint-backed Conformer CUDA replays for 4- and 8-row graph grids."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import (
    MiniCPMO45Code2Wav, _stage_matmul_policy,
)

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
model = args.model
cfg = yaml.safe_load(Path('vllm_omni/deploy/minicpmo_4_5.yaml').read_text())
key = 'connector_of_shared_memory'
extra = {**cfg['connectors'][key]['extra'], **cfg['platforms']['cuda']['connectors'][key]['extra']}
# This test targets the loaded flow encoder, independent of optional reference DSP/HiFT capture.
extra.update(token2wav_s3_cuda_graph=False, token2wav_spk_cuda_graph=False)
config = SimpleNamespace(model_config=SimpleNamespace(model=model, stage_connector_config={'extra': extra}),
                         scheduler_config=SimpleNamespace(max_num_seqs=64))
stage = MiniCPMO45Code2Wav(vllm_config=config)
stage._build_backend()
backend = stage.backend
torch.manual_seed(42)
report = []
with torch.inference_mode(), _stage_matmul_policy(stage._tf32_mode):
    path, tag = stage._normalized_default_prompt()
    features = backend.prepare_prompt(tag, path)
    assert backend.precapture_chunk_encoder(features, setup_batch_limit=4) >= 24
    graph = backend._chunk_encoder_graph
    full_grid = graph.graphs
    assert graph._prompt_capture_key is not None
    prompt = graph.exact_graphs[graph._prompt_capture_key][1][0]
    assert prompt.shape[0] == 4 and max(graph.rows) == 8
    smaller = {key:entry for key,entry in full_grid.items() if key[0] <= 4}
    for rows, length, history in sorted(key for key in full_grid if key[0] == 8):
        view = full_grid[rows,length,history][1]
        for count in (8, 12, 16):
            sample = view['tokens']
            tokens = torch.randint(0, 256, (count,length), device=sample.device, dtype=sample.dtype)
            shape = (1,*view['cnn'].shape[1:])
            cnns = [torch.randn(shape, device=sample.device, dtype=view['cnn'].dtype) for _ in range(count)]
            shape = (view['att'].shape[0],1,*view['att'].shape[2:])
            attns = [torch.randn(shape, device=sample.device, dtype=view['att'].dtype) for _ in range(count)]
            outputs = []
            times = []
            for grid in (smaller,full_grid):
                graph.graphs = grid
                with backend._autocast(sample.device):
                    assert graph.run(tokens, cnns, attns) is not None
                    torch.cuda.synchronize()
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    values = graph.run(tokens, cnns, attns)
                    end.record()
                    end.synchronize()
                    outputs.append([v.clone() for v in values])
                times.append(start.elapsed_time(end))
            errors = [
                float((left.float()-right.float()).norm()/left.float().norm().clamp_min(1e-6))
                for left,right in zip(*outputs,strict=True)
            ]
            assert all(e < .02 for e in errors), errors
            row = dict(rows=count,codec_frames=length,history=history,four_rows_ms=times[0],eight_rows_ms=times[1],
                       relative_l2_hidden_cnn_attention=errors)
            report.append(row)
            print(row,flush=True)
    graph.graphs = full_grid
assert report
args.output.write_text(json.dumps(report,indent=2)+'\n')
