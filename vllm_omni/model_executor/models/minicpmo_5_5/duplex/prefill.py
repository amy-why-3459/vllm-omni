# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay short, uniform Qwen3.5 duplex prefills after Canvas and encoder preparation."""

from dataclasses import fields, replace

import torch
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from ..graphs import UnitGraphs


def _uniform_prefill(groups, tokens):
    flash = next((g for g in groups if isinstance(g, FlashAttentionMetadata)), None)
    if flash is None or not 1 < flash.max_query_len <= 192:
        return False
    # sum(lengths) == count * max(lengths) proves uniformity without a device read.
    batch = flash.seq_lens.numel()
    if batch * flash.max_query_len != tokens or batch > 8:
        return False
    has_gdn = False
    for group in groups:
        if getattr(group, "num_actual_tokens", None) != tokens:
            return False
        if isinstance(group, GDNAttentionMetadata):
            has_gdn = True
            if (
                group.num_prefills != batch
                or group.num_prefill_tokens != tokens
                or group.num_spec_decodes
                or group.checkpoint is not None
                or group.aiter_prefill_metadata is not None
                or group.write_pos_d is not None
            ):
                return False
        elif isinstance(group, FlashAttentionMetadata):
            if (
                group.causal is not True
                or group.max_query_len != flash.max_query_len
                or group.dcp_context_kv_lens is not None
                or group.mm_prefix_query_range_tensor is not None
            ):
                return False
        else:
            return False
    return has_gdn


class PrefillGraphs:
    """Specialize to a batch layout, never to a request, context length, or cache slot."""

    def __init__(self, max_model_len):
        self.max_model_len = max_model_len
        self.graphs = UnitGraphs("hybrid prefill", 12)

    def run(self, model, embeds, positions):
        if embeds is None or not embeds.is_cuda or len(embeds) <= 1 or torch.cuda.is_current_stream_capturing():
            return None
        ctx = get_forward_context()
        meta = ctx.attn_metadata
        slots = ctx.slot_mapping
        if (
            not isinstance(meta, dict)
            or not isinstance(slots, dict)
            or ctx.dp_metadata is not None
            or ctx.ubatch_slices is not None
        ):
            return None
        groups = list({id(g): g for g in meta.values()}.values())
        if not _uniform_prefill(groups, len(embeds)):
            return None

        # Different GDN cache groups can have different state indices. Keep
        # every group distinct, sharing only pointers already aliased by vLLM.
        buffers = {}

        def index(tensor):
            return buffers.setdefault(id(tensor), (len(buffers), tensor))[0]

        binding = []
        for group in groups:
            binding.append(
                {
                    f.name: index(t)
                    for f in fields(group)
                    if f.name != "scheduler_metadata" and isinstance(t := getattr(group, f.name), torch.Tensor)
                }
            )
        slot_ids = {name: index(t) for name, t in slots.items()}
        pad_id = index(ctx.is_padding) if ctx.is_padding is not None else None
        if any(not t.is_cuda for _, t in buffers.values()):
            return None
        layer_groups = {id(group): i for i, group in enumerate(groups)}
        layout = {name: layer_groups[id(group)] for name, group in meta.items()}
        key = (tuple(layout.items()), tuple(slot_ids.items()), tuple(tuple(b.items()) for b in binding))

        def forward(x, pos, *args):
            static = []
            for group, indices in zip(groups, binding, strict=True):
                updates = {name: args[i] for name, i in indices.items()}
                if isinstance(group, FlashAttentionMetadata):
                    # FA3's eager AOT schedule depends on the *current* KV
                    # lengths. Use its graph-safe single-split runtime schedule.
                    updates.update(max_seq_len=self.max_model_len, max_num_splits=1, scheduler_metadata=None)
                elif group.nums_dict is not None:
                    # Triton convolution also reads the two pointers from its
                    # launch metadata. The launch counts depend only on shape.
                    updates["nums_dict"] = {
                        n: dict(
                            info,
                            batch_ptr=updates["batch_ptr"],
                            token_chunk_offset_ptr=updates["token_chunk_offset_ptr"],
                        )
                        for n, info in group.nums_dict.items()
                    }
                static.append(replace(group, **updates))
            current = replace(
                ctx,
                attn_metadata={name: static[i] for name, i in layout.items()},
                slot_mapping={name: args[i] for name, i in slot_ids.items()},
                is_padding=args[pad_id] if pad_id is not None else None,
            )
            with override_forward_context(current):
                return (model(input_ids=None, positions=pos, inputs_embeds=x),)

        return self.graphs.run(key, forward, embeds, positions, *(t for _, t in buffers.values()))[0]
