# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The two generation slots of a tool-enabled MiniCPM-o 5.5 unit."""

from dataclasses import dataclass

import torch

from .config import DuplexOptions
from .sampling import UnitSampler, _draw


@dataclass(frozen=True)
class SlotDecoder:
    spoken_end: int
    non_spoken_start: int
    non_spoken_end: int
    budget_reached: int
    terminators: frozenset[int]
    tool_end: int
    non_spoken_eos: int

    @classmethod
    def from_tokenizer(cls, tokenizer):
        token = tokenizer.convert_tokens_to_ids
        eos = token("<|non_spoken_eos|>")
        return cls(
            token("</ai_spoken_slot>"),
            token("<ai_non_spoken_slot>"),
            token("</ai_non_spoken_slot>"),
            token("<|non_spoken_budget_reached|>"),
            frozenset((token("<|no_action|>"), eos, token("<|non_spoken_abort|>"))),
            token("</tool_call>"),
            eos,
        )

    def sample(
        self,
        logits: torch.Tensor,
        generated: list[int],
        sampler: UnitSampler,
        options: DuplexOptions,
        generator: torch.Generator | None,
    ) -> int:
        last = generated[-1]
        if self.non_spoken_start not in generated:
            if last == self.spoken_end:
                return self.non_spoken_start
            if last in (sampler.listen, sampler.chunk_eos):
                return self.spoken_end
            if last == sampler.turn_eos or len(generated) >= options.max_new_speak_tokens_per_chunk:
                return sampler.chunk_eos
        else:
            if last in self.terminators or last == self.budget_reached:
                return self.non_spoken_end
            # A tool fragment can span units. Close only after its actual end token,
            # even when the end coincides with the slot budget.
            if options.single_tool_call_per_unit and last == self.tool_end:
                return self.non_spoken_eos
            budget = options.listening_budget if generated[0] == sampler.listen else options.speaking_budget
            if len(generated) - generated.index(self.non_spoken_start) - 1 >= budget:
                return self.budget_reached
        return _draw(logits.float(), options, generator)
