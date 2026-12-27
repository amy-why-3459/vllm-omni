# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-way turn decisions and within-unit text sampling."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from vllm_omni.utils.device_copy import index_to_device

from ..graphs import UnitGraphs
from .config import DuplexOptions

_CONTROL_TOKENS = (
    "<|listen|>",
    "<|speak|>",
    "<|tts_bos|>",
    "<|tts_eos|>",
    "<|tts_pad|>",
    "<|chunk_eos|>",
    "<|chunk_tts_eos|>",
    "<|turn_eos|>",
    "<|interrupt|>",
    "<|draft|>",
    "<|spk_bos|>",
    "<unit>",
    "</unit>",
    "<user_video_slot>",
    "</user_video_slot>",
    "<user_audio_slot>",
    "</user_audio_slot>",
    "<ai_spoken_slot>",
    "</ai_spoken_slot>",
)


@lru_cache(maxsize=16)
def _control_index(ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Cache only immutable tokenizer masks, never session token histories."""
    return index_to_device(ids, device)


def _penalize(logits: torch.Tensor, history: list[int], options: DuplexOptions) -> None:
    if not history or not options.repetition_window_size or options.repetition_penalty == 1:
        return
    ids = index_to_device(sorted(set(history[-options.repetition_window_size :])), logits.device)
    values = logits.index_select(0, ids)
    factor = options.repetition_penalty
    logits.index_copy_(0, ids, torch.where(values > 0, values / factor, values * factor))


def _distribution(logits: torch.Tensor, options: DuplexOptions) -> torch.Tensor:
    values = logits / options.temperature
    if 0 < options.top_k < values.numel():
        cutoff = values.topk(options.top_k).values[-1]
        values.masked_fill_(values < cutoff, -torch.inf)
    if options.top_p < 1:
        sorted_values, indices = values.sort(descending=True)
        remove = sorted_values.softmax(-1).cumsum(-1) > options.top_p
        # Boolean indexing materializes a variable-length index on CUDA
        # and stalls the worker. Keep the original order for multinomial.
        sorted_values[1:].masked_fill_(remove[:-1], -torch.inf)
        values.scatter_(0, indices, sorted_values)
    return values.softmax(-1)


def _draw(
    logits: torch.Tensor,
    options: DuplexOptions,
    generator: torch.Generator | None,
    graphs: UnitGraphs | None = None,
) -> int:
    if not options.temperature or (options.sampling_dtype == "float32" and options.top_k == 1):
        return int(logits.argmax())
    if graphs is None:
        probs = _distribution(logits, options)
    else:
        # History penalties have already been applied to the current logits.
        # Keep both random draws outside capture, including the EOS shortcut.
        key = (options.temperature, options.top_k, options.top_p)
        (probs,) = graphs.run(key, lambda x: (_distribution(x, options),), logits)
    return int(torch.multinomial(probs, 1, generator=generator))


@dataclass(frozen=True)
class UnitSampler:
    listen: int
    speak: int
    chunk_eos: int
    turn_eos: int
    forbidden: tuple[int, ...]
    controls: frozenset[int]

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "UnitSampler":
        def token(name: str) -> int:
            value = tokenizer.convert_tokens_to_ids(f"<|{name}|>")
            if value is None or value == tokenizer.unk_token_id:
                raise ValueError(f"Missing duplex token {name}")
            return value

        controls = frozenset(
            token_id
            for name in _CONTROL_TOKENS
            if (token_id := tokenizer.convert_tokens_to_ids(name)) not in (None, tokenizer.unk_token_id)
        )
        return cls(
            token("listen"),
            token("speak"),
            token("chunk_eos"),
            token("turn_eos"),
            (token("tts_pad"), *(getattr(tokenizer, "bad_token_ids", None) or ())),
            controls,
        )

    def decision(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int],
        generator: torch.Generator | None,
    ) -> int:
        actions = (self.listen, self.speak)
        # Avoid uploading a two-element index tensor for each audio unit.
        pair = torch.stack((logits[self.listen], logits[self.speak])).float()
        if options.ls_decision_mode == "binary":
            # NaN, +inf or two -inf logits give a nonfinite probability.
            # Validate it on the same host read as the decision.
            probability = pair.softmax(-1)[1].item()
            threshold = options.ls_speak_threshold
            if options.sampling_dtype == "float32":
                # Match the original tensor comparison's scalar rounding.
                threshold = float(np.float32(threshold))
            if not math.isfinite(probability):
                raise FloatingPointError("Invalid listen/speak logits")
            return self.speak if probability > threshold else self.listen
        if not torch.isfinite(pair.max()):
            raise FloatingPointError("Invalid listen/speak logits")
        _penalize(pair, history, options)
        action = int(pair.argmax()) if options.top_k == 1 else _draw(pair, options, generator)
        history.append(action)
        del history[: max(0, len(history) - options.repetition_window_size)]
        return actions[action]

    def text(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int],
        slot_ids: tuple[int, ...],
        generator: torch.Generator | None,
        graphs: UnitGraphs | None = None,
    ) -> int:
        values = logits.to(torch.float32, copy=True) if options.sampling_dtype == "float32" else logits.clone()
        if options.length_penalty != 1:
            eos = values[self.turn_eos]
            values[self.turn_eos] = torch.where(eos > 0, eos / options.length_penalty, eos * options.length_penalty)
        values.index_fill_(0, _control_index((self.listen, self.speak, *slot_ids), values.device), -torch.inf)
        pre = (
            values.argmax()
            if not options.temperature
            else torch.multinomial(values.softmax(-1), 1, generator=generator)
        )
        if int(pre) == self.chunk_eos:
            return self.chunk_eos
        values.index_fill_(0, _control_index((self.chunk_eos, *self.forbidden), values.device), -torch.inf)
        _penalize(values, history, options)
        return _draw(values, options, generator, graphs)
