import base64, json, wave, io, hashlib, pathlib, urllib.request
import numpy as np
base = "http://127.0.0.1:" + str(__import__("os").environ["PORT"]) + ""
def request(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(base+path, data=data, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=180) as resp:
        print(path,resp.status)
        return json.load(resp)
print(request("/health"))
model = request("/v1/models")["data"][0]["id"]
args = dict(model=model, messages=[{"role":"user","content":"Say only the words 'Good morning. The sky is blue.'"}], modalities=["text","audio"], chat_template_kwargs={"use_tts_template":True,"enable_thinking":False},temperature=0,seed=42,max_tokens=128,stream=False)
r=request("/v1/chat/completions",args)
pathlib.Path("unfiltered.json").write_text(json.dumps(r))
text = [c["message"].get("content") for c in r["choices"] if c["message"].get("content")]
samples = [c["message"]["audio"]["data"] for c in r["choices"] if c["message"].get("audio")]
print("id",r["id"],"choices",len(r["choices"]),[c["finish_reason"] for c in r["choices"]],"text",str(text)[:160],"audio",len(samples))
assert text and len(samples)==1
buf=base64.b64decode(samples[0])
with wave.open(io.BytesIO(buf)) as f:
    print(f.getparams())
    assert f.getframerate()==24000 and f.getnchannels()==1 and f.getnframes()>0 and f.getsampwidth()==2
    y=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')
    assert y.size==f.getnframes() and np.max(abs(y))>20
    print("seconds",y.size/24000,"peak",np.max(abs(y)),"sha256",hashlib.sha256(buf).hexdigest())
pathlib.Path("reply.wav").write_bytes(buf)
