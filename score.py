"""Score completed Seed-TTS EN audio after load testing. ASR and speaker metrics stay offline."""
from pathlib import Path
import argparse, string, math, functools, hashlib, os, json, statistics, time
import numpy as np
import torch
import soundfile as sf
import scipy.signal, jiwer
from zhon.hanzi import punctuation
parser=argparse.ArgumentParser()
parser.add_argument('out',type=Path)
parser.add_argument('--device',default='npu:0')
parser.add_argument('--metric',choices=['wer','sim','report'],default='report')
parser.add_argument('--batch-size',type=int,default=12)
parser.add_argument('--root',type=Path,default=Path('seed'))
parser.add_argument('--split',type=int,default=1)
parser.add_argument('--rank',type=int,default=0)
a=parser.parse_args()
if a.device.startswith('npu') and a.metric!='report':
    import torch_npu
    torch.npu.set_device(a.device)
rows=[json.loads(s) for s in (a.out/'requests.jsonl').read_text().splitlines()]
rows=sorted([r for r in rows if r['ok']],key=lambda r:r['idx'])
def normal(s):return s.lower().translate(str.maketrans('','',(string.punctuation+punctuation).replace("'","")))
def read(f):
    data,sr=sf.read(f)
    if data.ndim==2:data=data.mean(axis=1)
    return scipy.signal.resample(data,int(len(data)*16000/sr)) if sr!=16000 else data
def audio(r):
    p=a.out/'audio'/('%04d.wav'%r['idx'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['audio_sha256']
    return read(p)
def previous(metric):
    records={}
    for path in sorted(a.out.glob(metric+'-*.jsonl')):
        for line in path.read_text().splitlines():
            if line:
                x=json.loads(line);records[x['idx']]=x
    return records
if a.metric=='report':
    wer,sim=previous('wer'),previous('sim')
    joined=[]
    for r in rows:
        i=r['idx'];joined.append({**r,**wer.get(i,{}),**sim.get(i,{})})
    def summarize(rr):
        ww=[r for r in rr if 'wer' in r];ss=[r for r in rr if 'sim' in r]
        report={'valid_audio':len(rr),'n_wer':len(ww),'n_sim':len(ss)}
        if ww:
            counts={k:sum(r[k] for r in ww) for k in ['words','sub','ins','delete']}
            report.update(counts,mean_wer=statistics.mean(r['wer'] for r in ww),
                          corpus_wer=sum(counts[k] for k in ('sub','ins','delete'))/counts['words'],
                          exact_count=sum(r['wer']==0 for r in ww))
        if ss:report.update(mean_sim=statistics.mean(r['sim'] for r in ss))
        return report
    metrics=summarize(joined)
    if len(rows)>512:metrics['first512']=summarize([r for r in joined if r['idx']<512])
    (a.out/'quality.json').write_text(json.dumps(metrics,indent=2)+'\n')
    (a.out/'joined.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in joined))
    print(metrics);quit()
done=previous(a.metric)
subset=[r for r in rows if r['idx']%a.split==a.rank and r['idx'] not in done]
print('queued',a.metric,len(subset),a.device,flush=True)
if not subset:quit()
f=(a.out/f'{a.metric}-{a.rank}.jsonl').open('a')
start=time.time()
n=0
def record(r,**entry):
    global n
    n+=1
    print(json.dumps(dict(idx=r['idx'],**entry),ensure_ascii=False),file=f,flush=True)
    if n%16==0 or n in [1,len(subset)]:
        print(a.metric,n,'of',len(subset),'elapsed_s',int(time.time()-start),flush=True)
@torch.inference_mode()
def run_asr():
    from transformers import WhisperProcessor,WhisperForConditionalGeneration
    proc=WhisperProcessor.from_pretrained('whisper',local_files_only=True)
    model=WhisperForConditionalGeneration.from_pretrained('whisper',dtype=torch.float32,attn_implementation='eager',local_files_only=True).to(a.device).eval()
    def batch(rr,long=False):
        wavs=[audio(r) for r in rr]
        args=dict(truncation=False,padding='longest') if long else {}
        inputs=proc(wavs,sampling_rate=16000,return_tensors='pt',return_attention_mask=True,**args)
        ids=model.generate(inputs.input_features.to(a.device),attention_mask=inputs.attention_mask.to(a.device),
                           language='english',task='transcribe',return_timestamps=long,do_sample=False,num_beams=1)
        texts=proc.batch_decode(ids,skip_special_tokens=True)
        assert len(texts)==len(rr)
        for r,hyp in zip(rr,texts):
            ref=normal(r['text']);norm_hyp=normal(hyp)
            cnt=jiwer.process_words(ref,norm_hyp)
            record(r,hypothesis=hyp,words=cnt.hits+cnt.substitutions+cnt.deletions,sub=cnt.substitutions,
                ins=cnt.insertions,delete=cnt.deletions,wer=float(cnt.wer))
    short=[r for r in subset if r['audio_s']<=30]
    for i in range(0,len(short),a.batch_size):batch(short[i:i+a.batch_size])
    for r in subset:
        if r['audio_s']>30:batch([r],True)
@torch.inference_mode()
def run_sim():
    from sv_code.ecapa_tdnn import ECAPA_TDNN_SMALL
    from torchaudio.transforms import Resample
    # S3PRL wavlm_large.pt architecture. The SV checkpoint already includes every backbone parameter.
    cfg=dict(extractor_mode="layer_norm",encoder_layers=24,encoder_embed_dim=1024,
             encoder_ffn_embed_dim=4096,encoder_attention_heads=16,layer_norm_first=True,
             relative_position_embedding=True,gru_rel_pos=True,max_distance=800,num_buckets=320,
             normalize=True,dropout=0.,attention_dropout=0.,activation_dropout=0.,encoder_layerdrop=0.)
    state=torch.load("wavlm_large_finetune.pth",map_location="cpu",weights_only=True)["model"]
    model=ECAPA_TDNN_SMALL(feat_dim=1024,feat_type='wavlm_large',config_path=cfg)
    issues=model.load_state_dict(state,strict=False)
    print("WavLM-Large SV parameters",len(state),issues,flush=True)
    assert not issues.missing_keys and all(k.startswith("loss_calculator.") for k in issues.unexpected_keys)
    del state
    model=model.to(a.device).eval()
    @functools.lru_cache(24)
    def resample(sr):return Resample(orig_freq=sr,new_freq=16000)
    @functools.lru_cache(1024)
    def embedding(p):
        data,sr=sf.read(p,dtype="float32")
        assert data.ndim==1
        x=resample(sr)(torch.from_numpy(data).unsqueeze(0))
        return model(x.to(a.device)).float().cpu()
    for r in subset:
        path=a.out/"audio"/("%04d.wav"%r["idx"])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["audio_sha256"]
        sim=torch.nn.functional.cosine_similarity(embedding(a.root/"en"/r["ref_wav"]),embedding(path)).item()
        assert math.isfinite(sim)
        record(r,sim=sim)
if a.metric=='wer':run_asr()
else:run_sim()
