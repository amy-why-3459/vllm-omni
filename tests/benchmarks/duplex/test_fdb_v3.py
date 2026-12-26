# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json

import pytest

from benchmarks.accuracy.fdb_v3.record import UNIT_BYTES, agent_spec, collect_unit, record
from benchmarks.accuracy.fdb_v3.score import entries, performance
from benchmarks.accuracy.fdb_v3.transcribe import first_turn_end, word_chunks
from vllm_omni.clients.duplex import DuplexEvent

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_agent_spec_without_livekit(tmp_path):
    source = tmp_path / "lk_agent_tool.py"
    source.write_text('''
raise RuntimeError("must not execute LiveKit")
class VoiceAgent:
    def __init__(self):
        super().__init__(instructions="Do " "tasks")
class AssistantFnc:
    @tool(description="Add a product")
    async def add(self, sku: str, count: int = 1):
        """Args:
            sku: Product id
            count: Item count
        """
''')
    prompt, tools, defaults = agent_spec(source)
    assert prompt == "Do tasks"
    assert defaults == {"add": {"count": 1}}
    assert tools[0]["parameters"]["required"] == ["sku"]
    assert tools[0]["parameters"]["properties"]["count"]["type"] == "integer"


class FakeDuplex:
    def __init__(self):
        self.queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        self.inputs = []
        self.outputs = []

    async def events(self):
        while True:
            yield DuplexEvent(await self.queue.get())

    async def append_audio(self, pcm):
        self.inputs.append(pcm)
        index = len(self.inputs)
        if index == 1:
            self.queue.put_nowait(
                {
                    "type": "response.output_item.done",
                    "item": {"type": "function_call", "name": "add", "arguments": '{"sku":"abc"}', "call_id": "call_1"},
                }
            )
        else:
            assert self.outputs == [("call_1", {"added": 1})]
            self.queue.put_nowait({"type": "response.output_audio.delta", "delta": "AQI="})
            self.queue.put_nowait({"type": "response.output_audio_transcript.delta", "delta": "Done"})
            self.queue.put_nowait({"type": "response.output_text.delta", "delta": "Done"})
        self.queue.put_nowait(
            {
                "type": "input_audio_buffer.processed",
                "input_index": index,
                "units": [{"end_ms": 1000 * index, "decision": "listen" if index == 1 else "speak"}],
            }
        )

    async def send_function_call_output(self, call_id, output):
        self.outputs.append((call_id, json.loads(output)))


@pytest.mark.asyncio
async def test_lockstep_and_playback_delay():
    client = FakeDuplex()
    result, pcm = await record(
        client, bytes(UNIT_BYTES + 2), {"add": lambda sku, count: {"added": count}}, {"add": {"count": 1}}, 1.7
    )
    assert [len(c) for c in client.inputs] == [UNIT_BYTES, UNIT_BYTES]
    assert result["model_text"] == "Done"
    assert result["actual_tool_calls"][0]["timestamp_start"] == 1
    assert pcm == bytes(2700 * 48) + b"\x01\x02"
    stats = performance([{"result_data": {**result, "wall_s": 1}}])
    assert stats["speak_ms"]["count"] == stats["listen_ms"]["count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "receipt",
    [
        {"type": "error", "error": "rejected"},
        {"type": "input_audio_buffer.processed", "input_index": 1, "units": []},
        {"type": "input_audio_buffer.processed", "input_index": 2, "units": [{"end_ms": 1000, "decision": "listen"}]},
    ],
)
async def test_invalid_receipts_are_not_silent_turns(receipt):
    async def events():
        yield DuplexEvent(receipt)

    with pytest.raises(RuntimeError):
        await collect_unit(events(), 1)


def test_word_timing_and_first_pause():
    chunks = word_chunks([" Call", "ing", " now", ".", " Next"], [0, 0.1, 2.2, 2.3, 4.5], [0.1, 0.2, 2.3, 2.4, 4.9])
    assert chunks[0] == {"text": "Calling", "timestamp": [0, 0.2]}
    assert first_turn_end(chunks) == 2.4
    assert first_turn_end([]) is None


def test_recordings_not_collapsed_and_incomplete_runs_not_scored(tmp_path):
    names = ["task_1_a", "task_1_b"]
    (tmp_path / "manifest.json").write_text(json.dumps({"recordings": names}))
    benchmark = {"scenarios": [{"id": "task_1"}]}
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / "result_vllm.json").write_text(
            json.dumps(
                {
                    "example_id": "task_1",
                    "recording": name,
                    "status": "completed",
                    "actual_tool_calls": [],
                    "transcript": "",
                    "asr_chunks": [],
                }
            )
        )
    assert len(entries(tmp_path, benchmark)) == 2
    (tmp_path / names[1] / "result_vllm.json").unlink()
    with pytest.raises(FileNotFoundError):
        entries(tmp_path, benchmark)


@pytest.mark.asyncio
async def test_malformed_model_call_is_counted_without_inventing_a_tool_result():
    async def events():
        yield DuplexEvent({"type": "error", "error": {"code": "invalid_tool_call"}})
        yield DuplexEvent(
            {
                "type": "input_audio_buffer.processed",
                "input_index": 1,
                "units": [{"end_ms": 1000, "decision": "listen"}],
            }
        )

    unit, audio, calls = await collect_unit(events(), 1)
    assert unit["protocol_errors"] == ["invalid_tool_call"]
    assert not audio and not calls
