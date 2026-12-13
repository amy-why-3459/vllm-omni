import json
from types import SimpleNamespace

import torch
from cosyvoice2.transformer.upsample_encoder_v2 import UpsampleConformerEncoderV2
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
    BatchedToken2Wav,
    _trim_streaming_cache,
    _undecorate_dynamo,
)

torch.manual_seed(2910)
encoder = UpsampleConformerEncoderV2(
    input_size=32,
    output_size=32,
    num_blocks=1,
    num_up_blocks=1,
    attention_heads=2,
    linear_units=64,
    dropout_rate=0.0,
    positional_dropout_rate=0.0,
    attention_dropout_rate=0.0,
).eval()
_undecorate_dynamo(encoder, "forward_chunk")
adapter = SimpleNamespace(flow=SimpleNamespace(encoder=encoder), _flow_cache_suffix=50)
with torch.inference_mode():
    lookahead = encoder.pre_lookahead_layer.pre_lookahead_len
    _, cnn, packed = encoder.forward_chunk(torch.randn(1, 100 + lookahead, 32))
    assert packed.size(-2) == 200
    keep_low = torch.cat((torch.arange(50), torch.arange(75, 100)))
    keep_high = torch.cat((torch.arange(100), torch.arange(150, 200)))
    expected = torch.cat(
        (packed[:1].index_select(-2, keep_low).repeat(1, 1, 1, 2, 1), packed[1:].index_select(-2, keep_high))
    )
    fixed = BatchedToken2Wav._trim_conformer_cache(adapter, packed, 100)
    previous = _trim_streaming_cache(packed, 100, 50)
    torch.testing.assert_close(fixed, expected, atol=0, rtol=0)
    next_packet = torch.randn(1, 25 + lookahead, 32)

    def step(cache):
        return encoder.forward_chunk(next_packet, cnn_cache=cnn, att_cache=cache)[0]

    golden = step(expected)
    old_delta = float((step(previous) - golden).abs().max())
    new_delta = float((step(fixed) - golden).abs().max())
    assert old_delta > 0 and new_delta == 0
    print(json.dumps(dict(old_next_hidden_max_abs_error=old_delta, corrected_next_hidden_max_abs_error=new_delta)))
