# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline checks for the loopback HTTP API, voice tool and extension package."""

import json
import unittest
from io import BytesIO
from unittest.mock import AsyncMock, patch
from zipfile import ZipFile

from aiohttp.test_utils import AioHTTPTestCase
from server import create_app
from voice import MAX_AUDIO, TOOL, parse_call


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
                for match in search["matches"]:
                    self.assertTrue(match.startswith("https://search.jd.com/"))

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


if __name__ == "__main__":
    unittest.main()
