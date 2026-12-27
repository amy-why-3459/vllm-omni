# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Apply the bridge's final-answer abstraction to a settled natural language reply."""

import re

from openskydive_bridge.voice_numbers import one_form

_PLAN = re.compile(
    r"\b(?:will|going to|let me|need to|next step|about to|trying to|can't|cannot|"
    r"couldn't|unable to|not yet|failed|haven't|didn't)\b|'ll\b",
    re.I,
)
_STATEMENT = re.compile(
    r"\b(?:is|are|has|have|was|were|done|completed|finished|shows?|found|opened|selected|submitted|saved|sent|archived)\b",
    re.I,
)


def terminal_answer(text, view, *, settled):
    """Text is an answer only after a successful action and a settled factual statement.
    The external scorer still independently requires the requested desktop state.
    """
    if not settled or not view.performed or view.error:
        return None
    text = text.replace("’", "'").strip()
    # A streamed reply can begin mid-sentence after the action's result arrived.
    parts = re.split(r"(?<=[.!])\s+", text)
    if len(parts) > 1 and parts[0][:1].islower():
        parts = parts[1:]
    text = " ".join(parts)
    if not text.endswith((".", "!")) or _PLAN.search(text) or not _STATEMENT.search(text):
        return None
    if view.display is not None:
        digits = re.sub(r"[,\s\u202f]", "", view.display)
        if not digits or digits not in one_form(text):
            return None
    else:
        terms = {w for w in one_form(text) if len(w) >= 4}
        visible = {w for x in view.items for w in one_form(x.label + " " + x.value) if len(w) >= 4}
        if not terms.intersection(visible):
            return None
    return text
