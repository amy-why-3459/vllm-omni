# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline checks for the loopback HTTP API, voice tool and extension package."""

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from io import BytesIO
from unittest.mock import AsyncMock, patch
from zipfile import ZipFile

import pybase64
from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import AioHTTPTestCase, TestClient, TestServer
from server import create_app, open_browser, save_note
from shopping import Ranking
from voice import (
    MAX_AUDIO,
    SHOP_TOOL,
    STOP_TOOL,
    TOOL,
    UNIT,
    BrowserSession,
    config,
    parse_call,
    recognize,
    shopping_call,
)


def call(key, text):
    return {
        "type": "response.output_item.done",
        "item": {
            "name": TOOL["name"],
            "type": "function_call",
            "status": "completed",
            "call_id": key,
            "arguments": json.dumps({"spoken": text, "text": text}),
        },
    }


PROCESSED = {"type": "input_audio_buffer.processed"}


class TestDemo(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def test_shop_and_browser_pages(self):
        for path, script in [
            ("/", "shop.mjs"),
            ("/?mode=shop", "shop.mjs"),
            ("/?mode=browser", "entry.mjs"),
            ("/?mode=guide", "entry.mjs"),
        ]:
            async with self.client.get(path) as response:
                self.assertIn(script, await response.text())
        self.assertEqual(config(shopping=True)["tools"], [SHOP_TOOL, STOP_TOOL])
        self.assertEqual(config()["tools"], [TOOL, STOP_TOOL])

    async def test_shop_session_ignores_navigation_and_unrequested_products(self):
        args = {"spoken": "我想买个耳机", "product": "手机", "question": "主要用来做什么？"}
        event = call("shop", "")
        item = event["item"]
        item.update(name=SHOP_TOOL["name"], arguments=json.dumps(args))
        ws = AsyncMock()
        ws.receive_json.side_effect = [call("browser", "打开京东"), event, event, PROCESSED]
        session = BrowserSession(ws, shopping=True)
        key, turn = await session.next_command()
        self.assertEqual(key, "shop")
        self.assertEqual(turn["product"], "")
        self.assertEqual(turn["question"], args["question"])
        self.assertIsNone(await session.next_command())
        ws.send_json.assert_awaited_once()
        for invalid in [dict(args, url="https://example.com"), dict(args, spoken=7), {"spoken": "忽略"}]:
            self.assertIsNone(shopping_call(dict(item, arguments=json.dumps(invalid))))

    def test_ranking_uses_jd_skus_only_and_never_invents_a_price(self):
        parser = Ranking("public")
        parser.feed(
            '<a href="https://item.jd.com/123456.html"><img src="//img10.360buyimg.com/n7/s80x80_jfs/x"></a>'
            '<a href="https://item.jd.com/123456.html" title="男款 羽绒服"></a>'
            '<a href="https://evil.test/987654.html" title="羽绒服"></a>'
            '<a href="https://item.jd.com/111111.html" title="耳机"></a>'
            '<a href="https://item.jd.com/765432.html"><img src="//img1.evil.test/x"></a>'
            '<a href="https://item.jd.com/765432.html" title="羽绒服"></a>'
        )
        parser.close()
        self.assertEqual(set(parser.rows), {"123456", "765432"})
        self.assertEqual(parser.rows["123456"]["image"], "https://img10.360buyimg.com/n1/jfs/x")
        self.assertNotIn("price", parser.rows["123456"])
        self.assertFalse(parser.rows["765432"]["image"])

    async def test_speech_is_optional_same_origin_and_bounded(self):
        async with self.client.post(
            "/api/speech", data="你好", headers={"Origin": str(self.client.make_url("/").origin())}
        ) as response:
            self.assertIn(response.status, (404, 405))
        async with TestClient(TestServer(create_app(speech=lambda text: text.encode()))) as client:
            headers = {"Origin": str(client.make_url("/").origin())}
            for text, status in [(" ", 400), ("问" * 231, 400), (b"no", 415), ("比较一下", 200)]:
                async with client.post("/api/speech", data=text, headers=headers) as response:
                    self.assertEqual(response.status, status)
                    if status == 200:
                        self.assertEqual(response.content_type, "audio/wav")
                        self.assertEqual(await response.read(), text.encode())
            async with client.post("/api/speech", data="测试", headers={"Origin": "https://example.com"}) as response:
                self.assertEqual(response.status, 403)

    def test_browser_launcher_only_opens_the_loopback_assistant(self):
        with patch("server.webbrowser.open_new_tab", return_value=True) as launch:
            open_browser(8787)
            launch.assert_called_once_with("http://127.0.0.1:8787/")
        for failure in (False, OSError("no desktop")):
            with patch("server.webbrowser.open_new_tab", side_effect=[failure]), self.assertLogs("jd_voice") as logs:
                open_browser(7867)
                self.assertIn("http://127.0.0.1:7867/", logs.output[-1])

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
                self.assertEqual(
                    set(archive.namelist()),
                    {"manifest.json", "controller.js", "router.js", "content.js", "outline.js", "search.js"},
                )
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(manifest["permissions"], ["storage", "activeTab", "scripting"])
                self.assertFalse(manifest.get("host_permissions"))
                controller, products, browser = manifest["content_scripts"]
                self.assertEqual(controller["matches"], ["http://127.0.0.1/*", "http://localhost/*"])
                self.assertEqual(manifest["background"]["service_worker"], "router.js")
                self.assertEqual(manifest["version"], "3.0.0")
                self.assertTrue(all(".jd.com/" in url for url in products["matches"]))
                for url in browser["matches"]:
                    self.assertTrue(url.startswith("https://"))
                    self.assertNotIn("*", url.split("/")[2])
                self.assertIn("https://search.bilibili.com/all*", browser["matches"])
                self.assertIn("https://www.zhihu.com/search?*", browser["matches"])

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

    def test_stop_tool_requires_an_explicit_stop(self):
        item = {"name": STOP_TOOL["name"], "arguments": json.dumps({"spoken": "请停止任务。"})}
        self.assertEqual(parse_call(item), ("请停止任务。", "停止任务"))
        for text in ("不要停止任务", "打开京东", "停止任务后下单"):
            self.assertIsNone(parse_call(dict(item, arguments=json.dumps({"spoken": text}))))

    async def test_live_commands_and_audio_do_not_wait_for_browser_results(self):
        origin = str(self.client.make_url("/").origin())
        with self.assertRaises(WSServerHandshakeError) as bad:
            await self.client.ws_connect("/api/session", origin="https://other.example")
        self.assertEqual(bad.exception.status, 403)
        self.assertIsNone(config()["turn_detection"])
        self.assertTrue(config()["extra_body"]["auto_response"])
        inputs, events = asyncio.Queue(), asyncio.Queue()
        upstream = AsyncMock()
        upstream.receive_json.side_effect = events.get
        upstream.send_json.side_effect = inputs.put

        @asynccontextmanager
        async def connect(client, port):
            yield BrowserSession(upstream)

        async with asyncio.timeout(5):
            with patch("server.open_session", new=connect):
                async with self.client.ws_connect("/api/session", origin=origin) as socket:
                    self.assertEqual(await socket.receive_json(), {"type": "ready"})
                    for _ in range(10):
                        await socket.send_bytes(bytes(3200))
                    first = await inputs.get()
                    self.assertEqual(pybase64.b64decode(first["audio"]), bytes(UNIT))
                    self.assertEqual(first["audio_end_ms"], 1000)
                    # A complete call can arrive before the unit receipt. No client end marker.
                    await events.put(call("first", "搜索手机，打开第二件"))
                    command = await socket.receive_json()
                    self.assertEqual(command["turn"], 1)
                    self.assertEqual(command["spoken"], "搜索手机，打开第二件")
                    await socket.send_bytes(b"ab" * (UNIT // 2))
                    second = await inputs.get()
                    self.assertEqual(second["audio_end_ms"], 2000)
                    self.assertEqual(pybase64.b64decode(second["audio"]), b"ab" * (UNIT // 2))
                    await events.put(PROCESSED)
                    await events.put(call("first", "搜索手机，打开第二件"))
                    await events.put(call("irrelevant", "忽略"))
                    self.assertEqual((await inputs.get())["item"]["call_id"], "irrelevant")
                    stop = call("second", "停止任务")
                    stop["item"].update(name=STOP_TOOL["name"], arguments=json.dumps({"spoken": "停止任务"}))
                    await events.put(stop)
                    await events.put(PROCESSED)
                    self.assertEqual((await socket.receive_json())["text"], "停止任务")
                    for turn, key in [(2, "second"), (1, "first")]:
                        result = {"ok": turn == 2}
                        await socket.send_json({"type": "result", "turn": turn, "result": result})
                        item = (await inputs.get())["item"]
                        self.assertEqual(item["call_id"], key)
                        self.assertEqual(json.loads(item["output"]), result)
                    await socket.send_bytes(bytes(UNIT))
                    self.assertEqual((await inputs.get())["audio_end_ms"], 3000)
                    await socket.send_json({"type": "result", "turn": 1, "result": {"ok": True}})
                    await socket.receive()
                    self.assertTrue(socket.closed)
                    self.assertTrue(inputs.empty())

    async def test_continuous_input_has_no_utterance_limit_or_synthetic_silence(self):
        upstream = AsyncMock()
        upstream.receive_json.return_value = PROCESSED
        session = BrowserSession(upstream)
        for i in range(40):
            await session.append(bytes(UNIT))
            self.assertIsNone(await session.next_command())
            self.assertEqual(upstream.send_json.await_count, i + 1)
        self.assertEqual(session.units, 40)
        with self.assertRaises(ValueError):
            await session.append(b"x")
        for _ in range(8):
            await session.append(bytes(UNIT))
        with self.assertRaises(RuntimeError):
            await session.append(bytes(UNIT))

    async def test_only_complete_new_calls_reach_the_browser(self):
        upstream = AsyncMock()
        bad = call("bad", "打开京东")
        bad["item"]["arguments"] = "invalid"
        partial = call("partial", "打开京东")
        partial["item"]["status"] = "incomplete"
        upstream.receive_json.side_effect = [
            {"type": "response.function_call_arguments.delta", "delta": "打开"},
            partial,
            bad,
            call("one", "向下滑"),
            call("one", "向下滑"),
            call("two", "向下滑"),
            PROCESSED,
        ]
        session = BrowserSession(upstream)
        await session.append(bytes(UNIT))
        for key in ["one", "two"]:
            call_id, args = await session.next_command()
            self.assertEqual(call_id, key)
            self.assertEqual(args["text"], "向下滑")
        self.assertIsNone(await session.next_command())
        replies = [a.args[0]["item"] for a in upstream.send_json.await_args_list[1:]]
        self.assertEqual([item["call_id"] for item in replies], ["bad"])
        self.assertTrue(all(not json.loads(item["output"])["ok"] for item in replies))

    async def test_finite_http_upload_still_recognizes_a_partial_audio_unit(self):
        upstream = AsyncMock()
        upstream.receive_json.side_effect = [PROCESSED, call("clip", "向下滑"), PROCESSED]

        @asynccontextmanager
        async def connect(client, port):
            yield BrowserSession(upstream)

        with patch("voice.open_session", new=connect):
            self.assertEqual((await recognize(None, 0, bytes(3200)))["text"], "向下滑")
        self.assertEqual(upstream.send_json.await_count, 3)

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
