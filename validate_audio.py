"""Check file and signal properties separately from the performance and ASR scores."""
import argparse,json, hashlib
from pathlib import Path
import numpy as np, soundfile as sf
parser=argparse.ArgumentParser()
parser.add_argument('run',type=Path)
a=parser.parse_args()
rows=[json.loads(x) for x in (a.run/'requests.jsonl').read_text().splitlines()]
valid=[r for r in rows if r['ok']]
rms=[];clip=[];blank=[];digests=set();channels=set();rates=set()
for r in valid:
    p=a.run/'audio'/('%04d.wav'%r['idx'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['audio_sha256']
    y,sr=sf.read(p,always_2d=True,dtype='float32')
    assert np.isfinite(y).all() and len(y)>0 and abs(len(y)/sr-r['audio_s'])<1e-5
    channels.add(y.shape[1]);rates.add(sr);digests.add(r['audio_sha256'])
    if np.abs(y).max()<.0001: blank.append(r['idx'])
    rms.append(float(np.sqrt(np.mean(y*y))))
    clip.append(float(np.mean(np.abs(y)>=.9999)))
result=dict(requests=len(rows),audio_files=len(valid),unique_waveforms=len(digests),silent_idx=blank,
    sample_rates=sorted(rates),channels=sorted(channels),min_rms=min(rms,default=None),
    median_rms=float(np.median(rms)) if rms else None,max_clip_fraction=max(clip,default=None))
(a.run/'signal.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
if blank or len(rows)!=len(valid) or not valid:raise SystemExit(1)
