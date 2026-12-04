"""One fixed-shape Images API request. Only client send through last response byte is timed."""
import base64
import hashlib
import io
import json
import time
from pathlib import Path

from PIL import Image
import requests

ASSETS = Path(__file__).resolve().parent / "assets"
MODEL = "MiniMaxAI/MiniMax-H3-Image"
SIZES = {"W1": "4736x3552", "W2": "1024x1024", "W3": "1024x1024"}
HASHES = {"request.t2i.json": "8666560c55a0c8b0340eb1b654820c5dbfbab2c4f5b0cf1d6f3953d10e745993",
          "prompt.edit.txt": "0ee16b68bbf40172416da46ecd45582e0178a2edfbfe16e2d3e55937c8a4c2a4",
          "reference1.png": "e3ef31ce2bf5f9a6f45c13f65b4728a87cc767cbcc8f0313aa1a4c8014dae85d"}

def check_assets():
    for name, expected in HASHES.items():
        if hashlib.sha256((ASSETS/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed release asset " + name)

def render(client, url, key, seed, output, *, profile=False):
    edit = key == "W3"
    prompt = ((ASSETS/"prompt.edit.txt").read_text() if edit
              else json.loads((ASSETS/"request.t2i.json").read_text())["prompt"])
    fields = {"model": MODEL, "prompt": prompt, "size": SIZES[key], "seed": seed,
              "generator_device": "cpu", "num_inference_steps": 6, "response_format": "b64_json",
              "output_format": "png", "output_compression": 100}
    if profile:
        fields["return_stage_metrics"] = True
    if edit:
        args = {"data": {k: str(v).lower() if isinstance(v,bool) else str(v) for k,v in fields.items()},
                "files": {"image": ("reference1.png", (ASSETS/"reference1.png").read_bytes(), "image/png")}}
    else:
        args = {"json": fields}
    path = "/v1/images/edits" if edit else "/v1/images/generations"
    request = client.prepare_request(requests.Request("POST", url + path, **args))
    start = time.perf_counter()
    with client.send(request, stream=True, timeout=240) as response:
        payload = response.content
        seconds = time.perf_counter() - start
        response.raise_for_status()
    data = json.loads(payload)
    if len(data["data"]) != 1:
        raise ValueError("Expected one image")
    png = base64.b64decode(data["data"][0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(png)) as image:
        size = tuple(map(int, SIZES[key].split("x")))
        if image.format != "PNG" or image.size != size:
            raise ValueError("Image dimensions or format changed")
        rgb = image.convert("RGB")
        if all(a == b for a,b in rgb.getextrema()):
            raise ValueError("Constant image")
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    output.write_bytes(png)
    return {"latency_s": seconds, "bytes": len(payload), "rgb_sha256": digest, "seed": seed,
            "workload": key, "image": output.name, "metrics": data.get("metrics")}
