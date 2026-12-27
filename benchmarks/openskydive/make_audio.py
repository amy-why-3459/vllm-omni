# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import io
import json
import pathlib
import wave

import numpy as np
from piper_tts import PiperVoice
from scipy.signal import resample_poly
from spoken_tasks import SENTENCES

voice = PiperVoice.load("data/en_US-lessac-medium.onnx", use_cuda=False)
words = {k: SENTENCES[k].words for k in ("browse", "switch", "sum", "late-number", "dont-open", "side-talk", "form")}
words.update(
    mail="In the mail window in Google Chrome, open the Newsletters label, then archive all the newsletters.",
    correction="Open the inbox and archive all the newsletters. No, keep the one from Garden Notes.",
    smoke="Open Calculator and calculate two plus five.",
)
for k, sp in words.items():
    sp = (
        sp.replace("129312", "one hundred twenty nine thousand three hundred twelve")
        .replace("1231", "one thousand two hundred thirty one")
        .replace("1232", "one thousand two hundred thirty two")
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        voice.synthesize_wav(sp, f)
    buf.seek(0)
    with wave.open(buf, "rb") as r:
        a = resample_poly(
            np.frombuffer(r.readframes(r.getnframes()), dtype="<i2").astype(float), 16000, r.getframerate()
        )
    a = a[: np.where(abs(a) > 200)[0][-1] + 960].clip(-32768, 32767).astype("<i2")
    with wave.open(f"data/{k}.wav", "wb") as f:
        f.setnchannels(1)
        f.setframerate(16000)
        f.setsampwidth(2)
        f.writeframes(a.tobytes())
    print(k, len(a) / 16000, sp, flush=True)
pathlib.Path("data/prompts.json").write_text(json.dumps(words, indent=2))
