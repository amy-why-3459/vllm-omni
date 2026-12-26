# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One bounded, input-clocked MiniCPM-o 5.5 tool session per spoken command."""

import asyncio
import json

import pybase64
from aiohttp import ClientSession

MODEL = "minicpmo-5.5"
UNIT = 32000
MAX_AUDIO = 9 * UNIT
TOOL = {
    "type": "function",
    "name": "jd_navigate",
    "description": "解析京东浏览指令，保留滑动方向、商品序号或搜索关键词。",
    "parameters": {
        "type": "object",
        "properties": {
            "spoken": {"type": "string", "description": "用户原话，必须保留否定词、动词和序号。"},
            "text": {
                "type": "string",
                "description": "规范成简短口令，如打开京东、搜索羽绒服、搜索男款羽绒服、打开第六件、向下滑、向上滑、回到顶部、滑到底部、返回列表、忽略。",
            },
        },
        "required": ["spoken", "text"],
    },
}


def config(audio_size: int):
    return {
        "model": MODEL,
        "modalities": ["text"],
        "instructions": (
            "你只负责记录用户的京东语音口令。听完必须调用 jd_navigate 一次，严禁用自然语言回应。"
            "先在 spoken 中原样逐字记录用户原话，保留否定词。再填写 text。要去京东首页，传打开京东。"
            "搜索羽绒服，传搜索羽绒服。不要添加品牌。用户说要看某一件商品时，必须保留原序号，"
            "例如看看第三件羽绒服的详情，传打开第三件。听到几就是几，不要乱猜。"
            "听到“向下滑”时，调用 jd_navigate，spoken 和 text 都填“向下滑”。下滑、往下翻、继续往下看也传向下滑。向上滑、往上翻都传向上滑。"
            "回到顶部传回到顶部，滑到底部传滑到底部。返回商品列表传返回列表。"
            "特别注意否定词，别打开、不要打开、取消都传忽略。无关、购买、下单、付款和听不清都传忽略。不需要回答。"
        ),
        "input_audio_format": "pcm16",
        "sample_rate_hz": 16000,
        "audio": {"input": {"sample_rate_hz": 16000}},
        "turn_detection": None,
        "temperature": 0,
        "tools": [TOOL],
        "extra_body": {
            "clock": "input",
            "auto_response": True,
            # The browser includes 600 ms of endpoint silence in each clip.
            "force_listen_count": max(0, (audio_size - UNIT // 2) // UNIT),
            "slot_protocol": True,
            "sliding_window_mode": "off",
            "listening_budget": 80,
        },
    }


def parse_call(item):
    if item.get("name") != TOOL["name"]:
        return None
    try:
        args = json.loads(item["arguments"])
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(args, dict) or set(args) != {"spoken", "text"}:
        return None
    if not all(isinstance(value, str) and value.strip() and len(value) <= 64 for value in args.values()):
        return None
    return args["spoken"].strip(), args["text"].strip()


async def recognize(client: ClientSession, port: int, pcm: bytes):
    url = f"ws://127.0.0.1:{port}/v1/realtime"
    params = {"model": MODEL, "duplex": "1", "autostart": "0"}
    # SpeechGate already retains onset audio. Extra leading silence can split a short
    # direction command at the one-second model boundary. Only pad the tail.
    data = pcm + bytes(12000)
    data += bytes(-len(data) % UNIT) + bytes(UNIT)
    commands = []
    async with asyncio.timeout(23), client.ws_connect(url, params=params) as ws:
        try:
            cfg = config(len(pcm))
            await ws.send_json({"type": "session.update", "session": cfg})
            for start in range(0, len(data) + UNIT, UNIT):
                if start:
                    await ws.send_json(
                        {
                            "type": "input_audio_buffer.append",
                            "format": "pcm16",
                            "sample_rate_hz": 16000,
                            "duration_ms": 1000,
                            "audio_end_ms": start // UNIT * 1000,
                            "audio": pybase64.b64encode(data[start - UNIT : start]).decode(),
                        }
                    )
                expected = "input_audio_buffer.processed" if start else "session.updated"
                while True:
                    event = await ws.receive_json()
                    kind = event["type"]
                    if kind == "error":
                        if event.get("error", {}).get("code") == "invalid_tool_call":
                            return {"text": "", "spoken": ""}
                        raise RuntimeError("Realtime recognition failed")
                    if kind == expected:
                        break
                    if kind != "response.output_item.done":
                        continue
                    item = event.get("item", {})
                    if item.get("type") != "function_call" or not item.get("call_id"):
                        continue
                    cmd = parse_call(item)
                    commands.append(cmd)
                    await ws.send_json(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "function_call_output",
                                "call_id": item["call_id"],
                                "output": json.dumps({"received": bool(cmd)}),
                            },
                        }
                    )
        finally:
            if not ws.closed:
                await ws.send_json({"type": "session.close"})
                async for message in ws:
                    if message.json().get("type") == "session.closed":
                        break
    # Reject ambiguous or conflicting calls instead of choosing an arbitrary item.
    if not commands or not commands[0] or len(set(commands)) != 1:
        return {"text": "", "spoken": ""}
    spoken, text = commands[0]
    return {"text": text, "spoken": spoken}
