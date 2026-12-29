# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional local speech and a read-only source for JD's public down jacket listings."""

import asyncio
import wave
from html.parser import HTMLParser
from io import BytesIO
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, web

# These are the same two public rankings cited in web/products.json. A client
# never supplies an outbound URL, personal credentials, or cookies.
RANKINGS = (
    "https://www.jd.com/phb/key_13159fe23d1a9df8f168.html",
    "https://www.jd.com/phb/key_13150a54fe5ad81dbac1.html",
)


class Ranking(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.rows = {}
        self.images = {}
        self.sku = ""

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "a":
            self.sku = ""
            href = fields.get("href") or ""
            sku = href.removeprefix("https://item.jd.com/").removesuffix(".html")
            if not (
                5 <= len(sku) <= 18 and sku.isascii() and sku.isdigit() and href == f"https://item.jd.com/{sku}.html"
            ):
                return
            self.sku = sku
            title = " ".join((fields.get("title") or "").split())
            if "羽绒服" in title and len(self.rows) < 30:
                self.rows[sku] = {
                    "sku": sku,
                    "title": title[:120],
                    "source": self.source,
                    "image": self.images.get(sku, ""),
                }
        if tag == "img" and self.sku:
            src = fields.get("src") or ""
            if src.startswith("//"):
                src = "https:" + src
            if not src.startswith("https://img") or len(src) > 600:
                return
            url = urlsplit(src)
            if url.netloc.endswith(".360buyimg.com") and url.netloc[3 : -len(".360buyimg.com")].isdigit():
                self.images[self.sku] = src.replace("/n7/s80x80_jfs/", "/n1/jfs/")

    def handle_endtag(self, tag):
        if tag == "a":
            self.sku = ""


async def _ranking(client, url):
    try:
        async with client.get(url, allow_redirects=False) as response:
            if response.status != 200:
                return []
            doc = bytearray()
            async for chunk in response.content.iter_chunked(16384):
                if len(doc) + len(chunk) > 1_000_000:
                    return []
                doc.extend(chunk)
            parser = Ranking(url)
            parser.feed(doc.decode("utf-8"))
            parser.close()
            return list(parser.rows.values())
    except (ClientError, TimeoutError, ValueError):
        return []


async def public_ranking(_request):
    async with ClientSession(timeout=ClientTimeout(total=6)) as client:
        lists = await asyncio.gather(*(_ranking(client, url) for url in RANKINGS))
    rows = [row for group in lists for row in group]
    return web.json_response({"items": rows}, status=200 if rows else 503)


def local_voice(directory):
    """Optional offline TTS. Keep model loading out of the browser-only path."""
    import numpy as np
    import sherpa_onnx as sx

    voice = sx.OfflineTtsVitsModelConfig(
        model=str(directory / "model.onnx"),
        tokens=str(directory / "tokens.txt"),
        lexicon=str(directory / "lexicon.txt"),
        dict_dir=str(directory / "dict"),
    )
    model = sx.OfflineTts(
        sx.OfflineTtsConfig(model=sx.OfflineTtsModelConfig(vits=voice, num_threads=3, provider="cpu"))
    )

    def speak(text):
        audio = model.generate(text, sid=0, speed=1.08)
        buf = BytesIO()
        with wave.open(buf, "wb") as out:
            out.setparams((1, 2, audio.sample_rate, 0, "NONE", ""))
            out.writeframes((np.clip(audio.samples, -1, 1) * 32767).astype("<i2").tobytes())
        return buf.getvalue()

    return speak


def speech_handler(speak):
    lock = asyncio.Lock()

    async def synthesize(request):
        if request.content_type != "text/plain":
            raise web.HTTPUnsupportedMediaType()
        text = (await request.text()).strip()
        if not text or len(text) > 230:
            raise web.HTTPBadRequest()
        if lock.locked():
            raise web.HTTPTooManyRequests()
        async with lock:
            data = await asyncio.to_thread(speak, text)
        return web.Response(body=data, content_type="audio/wav")

    return synthesize
