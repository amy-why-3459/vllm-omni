"""Recompute request-weighted metrics for exported runs (standard library, Python >=3.10)."""
from pathlib import Path
import json, statistics as st, re, sys, runpy, math
continuity=runpy.run_path(str(Path(sys.argv[1])/'vllm_omni/benchmarks/audio_continuity.py'))['compute_continuity_stats']
def agg(values):
    x=sorted(values)
    def percentile(p):
        i=p*(len(x)-1)
        return x[math.floor(i)]+(x[math.ceil(i)]-x[math.floor(i)])*(i-math.floor(i))
    return {k:round(float(v),7) for k,v in dict(mean=st.mean(x),p50=percentile(.50),p95=percentile(.95),p99=percentile(.99),p100=max(x)).items()}
def calc(path):
    peak=max(json.loads((path/'hbm.json').read_text()))
    timing=(path/'timing.txt').read_text().splitlines()
    long_run='long' in path.name
    assert len(timing)==(7 if long_run else 580),len(timing)
    result=dict(peak_sampled_MiB=peak,smoke=timing[0])
    i=4 if long_run else 76
    groups={}
    for r in range(1,4):
        for c in ([1] if long_run else [1,8,32]):
            name=f'c{c}r{r}'
            folder=path/name
            perf=json.loads((folder/'perf.json').read_text())
            assert perf['count']==perf['success'] and perf['peak']==c
            items=[json.loads(v) for v in (folder/'requests.jsonl').read_text().splitlines()]
            stats=groups.setdefault(c,dict(requests=[],traces=[],rounds=[]))
            stats['traces']+=timing[i:i+len(items)]
            i+=len(items)
            stats['rounds'].append([perf['ttfp_s']['mean'],perf['rtf']['mean'],perf['requests_per_s']])
            for row in items:
                assert row['ok'] and row['finish']=='stop' and row['sr']==24000
                assert sum(row['chunk_bytes'])==round(row['audio_s']*48000)
                assert row['ttfp_s']==row['arrivals'][0] and row['last_audio_s']==row['arrivals'][-1]
                cs=continuity(row['arrivals'],row['chunk_bytes'],row['sr'])
                row['audio_underrun_s']=cs.max_underrun_s
                row['audio_continuity_ok']=cs.is_continuous
                row['text_match']=row.get('text_match',row.get('text')==row.get('generated_text'))
            stats['requests']+=items
    assert i==len(timing)
    for c,run in groups.items():
        rows=run['requests']
        summary=dict(n=len(rows),round_means_ttfp_rtf_rps=run['rounds'],mean_rps=st.mean(a[-1] for a in run['rounds']))
        for k in ('ttft_s','ttfp_s','last_audio_s','e2e_s','rtf','audio_s','audio_chunks','audio_underrun_s','completion_tokens'):
            summary[k]=agg([v[k] for v in rows])
        for k in ('audio_continuity_ok','text_match'):
            summary[k]=sum(v[k] for v in rows)
        for k,expr in dict(total='total=([.0-9]+)s',preprocess='preprocess=([.0-9]+)s',engine='engine=([.0-9]+)s',
                           stage0='0:([.0-9]+)s',stage1='1:([.0-9]+)s',stage2='2:([.0-9]+)s',
                           transfer01_ms='0->1=([.0-9]+)ms',transfer12_ms='1->2=([.0-9]+)ms').items():
            x=[float(m[1]) for v in run['traces'] if (m:=re.search(expr,v))]
            if x:summary[k]=dict(observations=len(x),**agg(x))
        result[f'c{c}']=summary
    return result
if __name__=='__main__':
    for p in sys.argv[2:]:
        d=Path(p)
        report=calc(d)
        (d/'stats.json').write_text(json.dumps(report,indent=2)+'\n')
        print(d,report['peak_sampled_MiB'])
        for k,v in report.items():
            if k.startswith('c'):
                print(k,'mean ttft ttfp e2e rtf audio rps, p95 ttfp, continuity, max gap, exact, n')
                print(*[round(v[j]['mean'],5) for j in ['ttft_s','ttfp_s','e2e_s','rtf','audio_s']],round(v['mean_rps'],3),v['ttfp_s']['p95'],v['audio_continuity_ok'],v['audio_underrun_s']['p100'],v['text_match'],v['n'])
