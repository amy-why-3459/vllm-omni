# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline checks for the loopback HTTP API, voice tool and extension package."""

import json
import unittest
from contextlib import asynccontextmanager
from io import BytesIO
from unittest.mock import AsyncMock, patch
from zipfile import ZipFile

from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import AioHTTPTestCase, TestClient, TestServer
from server import create_app, save_note
from voice import MAX_AUDIO, TOOL, UNIT, JDSession, parse_call


class TestDemo(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def test_origin_and_audio(self):
        headers = {"Origin": str(self.client.make_url("/").origin())}
        clip = bytes(3200)
        async with self.client.post("/api/voice", data=clip, headers={"Origin": "https://example.com"}) as response:
            self.assertEqual(response.status, 403)
        async with self.client.get("/", headers={"Host": "other.example:7867"}) as response:
            self.assertEqual(response.status, 403)
        for body, status in [(b"short", 400), (bytes(3201), 400), (bytes(MAX_AUDIO + 2), 413), ("plain", 415)]:
            async with self.client.post("/api/voice", headers=headers, data=body) as response:
                self.assertEqual(response.status, status)
        cmd = {"spoken": "打开第二件", "text": "打开第二件"}
        with patch("server.recognize", new=AsyncMock(return_value=cmd)) as model:
            async with self.client.post("/api/voice", headers=headers, data=clip) as response:
                self.assertEqual(await response.json(), cmd)
            self.assertEqual(model.await_args.args[-1], clip)

    async def test_package(self):
        async with self.client.get("/jd-voice-bridge.zip") as response:
            with ZipFile(BytesIO(await response.read())) as archive:
                self.assertEqual(set(archive.namelist()), {"manifest.json", "search.js", "scroll.js"})
                manifest = json.loads(archive.read("manifest.json"))
                self.assertFalse(manifest.get("permissions"))
                self.assertFalse(manifest.get("host_permissions"))
                search, scroll = manifest["content_scripts"]
                self.assertEqual(scroll["js"], ["scroll.js"])
                self.assertEqual(
                    set(scroll["matches"]),
                    {
                        "https://www.jd.com/",
                        "https://global.jd.com/",
                        "https://search.jd.com/Search*",
                        "https://search.jd.com/search*",
                        "https://item.jd.com/*.html*",
                    },
                )
                self.assertEqual(manifest["version"], "2.0.0")
                self.assertEqual(
                    set(search["matches"]),
                    {"https://search.jd.com/Search*", "https://search.jd.com/search*", "https://item.jd.com/*.html*"},
                )

    def test_model_output(self):
        args = {"spoken": "打开第二个", "text": "打开第二件"}
        item = {"name": TOOL["name"], "arguments": json.dumps(args)}
        self.assertEqual(parse_call(item), ("打开第二个", "打开第二件"))
        self.assertIsNone(parse_call(dict(item, name="purchase")))
        for value in [
            None,
            "not json",
            "[]",
            "{}",
            json.dumps(dict(args, url="example")),
            json.dumps(dict(args, text=3)),
        ]:
            self.assertIsNone(parse_call(dict(item, arguments=value)))

    async def test_persistent_stream_requires_the_browser_result(self):
        origin = str(self.client.make_url("/").origin())
        with self.assertRaises(WSServerHandshakeError) as bad:
            await self.client.ws_connect("/api/session", origin="https://other.example")
        self.assertEqual(bad.exception.status, 403)
        session = AsyncMock()
        session.finish.return_value = {"spoken": "搜索相机", "text": "搜索相机"}

        @asynccontextmanager
        async def connect(client, port):
            yield session

        with patch("server.open_session", new=connect):
            async with self.client.ws_connect("/api/session", origin=origin) as socket:
                self.assertEqual(await socket.receive_json(), {"type": "ready"})
                for i in (1, 2):
                    await socket.send_bytes(bytes(3200))
                    await socket.send_json({"type": "end"})
                    command = await socket.receive_json()
                    self.assertEqual(command["turn"], i)
                    self.assertEqual(session.settle.await_count, i - 1)
                    await socket.send_json({"type": "result", "turn": i, "result": {"ok": True, "count": 8}})
                # A replayed receipt must not settle a subsequent tool call.
                await socket.send_json({"type": "result", "turn": 1, "result": {"ok": True}})
                await socket.receive()
                self.assertTrue(socket.closed)
                self.assertEqual(session.settle.await_count, 2)
                session.settle.assert_awaited_with({"ok": True, "count": 8})

    async def test_tool_output_is_correlated_and_consumed_before_more_speech(self):
        upstream = AsyncMock()
        processed = {"type": "input_audio_buffer.processed"}

        def call(key, text):
            return {
                "type": "response.output_item.done",
                "item": {
                    "name": TOOL["name"],
                    "type": "function_call",
                    "call_id": key,
                    "arguments": json.dumps({"spoken": text, "text": text}),
                },
            }

        upstream.receive_json.side_effect = [
            call("early", "打开第一件"),
            processed,
            *([processed] * 8),
            call("final", "搜索手机，打开第二件"),
            processed,
            processed,
            call("silence", "打开第三件"),
            processed,
        ]
        session = JDSession(upstream)
        await session.append(bytes(10 * UNIT))
        self.assertEqual(session.units, 10)
        result = await session.finish()
        self.assertEqual(result["spoken"], "搜索手机，打开第二件")
        self.assertEqual(session.pending, ["final"])
        await session.settle({"ok": True, "steps": ["search_loaded", "detail_loaded"], "count": 1})
        events = [c.args[0] for c in upstream.send_json.await_args_list]
        receipts = [e["item"] for e in events if e["type"] == "conversation.item.create"]
        self.assertEqual([r["call_id"] for r in receipts], ["early", "final", "silence"])
        self.assertEqual([json.loads(r["output"])["ok"] for r in receipts], [False, True, False])
        self.assertEqual(events[-2]["audio_end_ms"], 12000)
        self.assertFalse(session.pending or session.calls)
        with self.assertRaises(ValueError):
            await session.append(bytes(MAX_AUDIO + 2))

    async def test_notes_are_opt_in_and_plain_text_only(self):
        text = "京东选购清单 · 手机\n<example> & test"
        hdr = {"Origin": str(self.client.make_url("/").origin())}
        async with self.client.post("/api/notes", data=text, headers=hdr) as response:
            self.assertEqual(response.status, 404)
        async with TestClient(TestServer(create_app(apple_notes=True))) as client:
            hdr = {"Origin": str(client.make_url("/").origin())}
            with patch("server.save_note", new=AsyncMock(return_value=True)) as save:
                async with client.post("/api/notes", data=text) as response:
                    self.assertEqual(response.status, 403)
                async with client.post("/api/notes", data="bad", headers=hdr) as response:
                    self.assertEqual(response.status, 400)
                async with client.post("/api/notes", data=text, headers=hdr) as response:
                    self.assertEqual(await response.json(), {"saved": True})
                save.assert_awaited_once_with(text)
        process = AsyncMock()
        process.returncode = process.wait.return_value = 0
        with patch("server.asyncio.create_subprocess_exec", new=AsyncMock(return_value=process)) as start:
            self.assertTrue(await save_note(text))
            args = start.await_args.args
            self.assertNotIn("example", args[2])
            self.assertIn("&lt;example&gt; &amp; test", args[3])


if __name__ == "__main__":
    unittest.main()
