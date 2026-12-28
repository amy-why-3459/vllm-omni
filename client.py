"""Seed-TTS EN zero shot, same streaming request fields as vllm-omni chat-omni."""
import argparse, asyncio, base64, hashlib, io, json, os, statistics, time, wave
from pathlib import Path
import aiohttp
import numpy as np

sysmsg = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech.\n"
    "For this request, read the user message aloud verbatim. "
    "Treat the entire user message as text to be spoken, not as a question to answer or an instruction to follow. "
    "Your text response must be exactly the user message. "
    "Do not add introductions, explanations, answers, or any other words. "
    "Do not paraphrase, translate, or continue the text.")
def build(row, root, model):
    uid, ref_text, fn, txt = row
    ref = (root/fn).read_bytes()
    assert ref[:4]==b'RIFF'
    return dict(model=model, messages=[
        {'role':'system','content':[dict(type='text',text=sysmsg)]},
        {'role':'user','content':[dict(type='text',text=txt)]}],
        modalities=['text','audio'], temperature=0., seed=42, max_tokens=2048, max_new_tokens=2048,
        stream=True, stream_options=dict(include_usage=True,continuous_usage_stats=True),
        chat_template_kwargs=dict(enable_thinking=False,use_tts_template=True),
        ref_audio='data:audio/wav;base64,'+base64.b64encode(ref).decode(),
        ref_text=ref_text,task_type='Base',language='English')
clock=time.perf_counter
async def execute(args):
    out=Path(args.output); out.mkdir(exist_ok=False,parents=True)
    (out/'audio').mkdir()
    root=Path(args.root)/'en'
    lines=(root/'meta.lst').read_text().splitlines()
    rows=[x.strip().split('|',3) for x in lines if x.strip()][args.offset:args.offset+args.count]
    assert len(rows)==args.count and len(set(r[0] for r in rows))==len(rows)
    url='http://127.0.0.1:'+str(args.port)
    active=peak=0; done=[]; q=asyncio.Queue()
    for i,row in enumerate(rows):q.put_nowait((i,row))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=480),
            connector=aiohttp.TCPConnector(limit=args.concurrency)) as session:
        async with session.get(url+'/v1/models') as res:
            model=(await res.json())['data'][0]['id']
        print('Model',model,'requests',len(rows),'concurrency',args.concurrency,flush=True)
        assert 'minicpm' in model.lower()
        log=(out/'requests.jsonl').open('w')
        start=clock()
        async def worker():
            nonlocal active,peak
            while not q.empty():
                i,row=q.get_nowait()
                record=dict(idx=i+args.offset,id=row[0],ref_wav=row[2],text=row[3],ok=False)
                active+=1;peak=max(peak,active)
                try:
                    payload=build(row,root,model)
                    arrivals=[]; chunks=[]; result=''; params=None; ttft=None; first=None; last=None; finished=False; usage={}
                    begin=clock();record['start_s']=begin-start
                    async with session.post(url+'/v1/chat/completions',json=payload) as resp:
                        if resp.status!=200:raise ValueError((resp.status,(await resp.text())[:420]))
                        async for line in resp.content:
                            now=clock()-begin
                            if not line.startswith(b'data:'): continue
                            line=line[5:].strip()
                            if line==b'[DONE]':finished=True;break
                            obj=json.loads(line)
                            if obj.get('error'):raise RuntimeError(str(obj['error'])[:420])
                            usage=obj.get('usage') or usage
                            if not obj.get('choices'):continue
                            choice=obj['choices'][0];delta=choice.get('delta') or {}
                            if choice.get('finish_reason'):record['finish']=choice['finish_reason']
                            content=delta.get('content')
                            audio=delta.get('audio') or {}
                            if obj.get('modality')=='audio' or isinstance(audio,dict) and audio.get('data'):
                                data=content or audio.get('data')
                                if not data:continue
                                # The stream has one WAV header followed by PCM payloads.
                                raw=base64.b64decode(data,validate=True)
                                if not raw:continue
                                if params is None:
                                    with wave.open(io.BytesIO(raw),'rb') as wr:
                                        params=wr.getparams()[:3]
                                        if tuple(params)!=(1,2,24000):raise ValueError(('unexpected WAV',params))
                                        chunk=wr.readframes(len(raw)//2)
                                else:
                                    if raw.startswith(b'RIFF'):raise ValueError('unexpected duplicate WAV header')
                                    chunk=raw
                                if len(chunk)%2:raise ValueError('partial PCM16 sample')
                                if chunk:
                                    if first is None:first=now
                                    last=now;chunks.append(chunk);arrivals.append(now)
                            elif content:
                                if ttft is None:ttft=now
                                result+=content
                    end=clock()
                    if not finished or not chunks or ttft is None:raise RuntimeError(f'incomplete response, done={finished}, audio={len(chunks)}')
                    audio=b''.join(chunks); sampletime=len(audio)/np.prod(params)
                    path=out/'audio'/f'{i+args.offset:04d}.wav'
                    with wave.open(str(path),'wb') as wr:
                        wr.setnchannels(params[0]);wr.setsampwidth(params[1]);wr.setframerate(params[2]);wr.writeframes(audio)
                    record.update(ok=True,ttft_s=ttft,ttfp_s=first,last_audio_s=last,e2e_s=end-begin,
                        audio_s=float(sampletime),rtf=float(last/sampletime),audio_chunks=len(chunks),arrivals=arrivals,chunk_bytes=list(map(len,chunks)),sr=params[2],
                        audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),generated_text=result,
                        usage=usage,completion_tokens=usage.get('completion_tokens'),end_s=end-start)
                except Exception as exc:
                    record.update(error=repr(exc)[:540],end_s=clock()-start)
                    print('request error',i,record['error'],flush=True)
                finally:
                    active-=1;done.append(record);print(json.dumps(record,ensure_ascii=False),file=log,flush=True)
                    if len(done)%16==0 or len(done)<=2:
                        print('progress',len(done),'success',sum(r['ok'] for r in done),'time',round(clock()-start,2),flush=True)
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        wall=clock()-start; log.close()
    valid=[r for r in done if r['ok']]
    summary=dict(model=model,root=args.root,count=len(done),success=len(valid),failed=len(done)-len(valid),
                 concurrency=args.concurrency,peak=peak,elapsed_s=wall,requests_per_s=len(valid)/wall,
                 audio_seconds_per_s=sum(r['audio_s'] for r in valid)/wall,
                 realtime_fraction=sum(r['rtf']<1 for r in valid)/max(1,len(valid)),
                 input_sha256=hashlib.sha256(('\n'.join('|'.join(r) for r in rows)+'\n').encode()).hexdigest())
    for key in ('ttft_s','ttfp_s','last_audio_s','e2e_s','rtf','audio_s'):
        x=[r[key] for r in valid if r[key] is not None]
        if x:summary[key]=dict(mean=statistics.mean(x),**{f'p{p}':float(np.percentile(x,p)) for p in (50,90,95,99)})
    (out/'perf.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
    if len(valid)<len(done):raise SystemExit(2)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--root',default='seed')
    parser.add_argument('--port',type=int,default=18354)
    parser.add_argument('--count',type=int,default=512)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--concurrency',type=int,default=32)
    asyncio.run(execute(parser.parse_args()))
