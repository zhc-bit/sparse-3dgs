"""Single card 46G benchmark. This parent is CUDA-free and never estimates speed
from concurrent workers. The second device may be serving the other timing matrix.
"""
import os,sys,subprocess,time,pathlib,json,csv,hashlib,statistics as st,argparse
from pathlib import Path
R=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
BASE=Path(os.environ['W46'])/'results/46G-runtime'
PIN='183be24ad9aedb2bea518d105c021158cd7c79ff3a9ed6ede71e99ca178a27d4'
SIX=(55,63,65,69,83,97)
MODES=('Dense','Direct')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(v,sort_keys=True,indent=2));tmp.replace(p)
def read(p):return json.loads(p.read_bytes())
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def store(p,rows):
    with p.open('w') as f:
        a=csv.DictWriter(f,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
def gpu():
    a=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=15)
    return [int(x.strip()) for x in a.splitlines() if x.strip()]
def mode_order(n):
    m=MODES if SIX.index(n)%2==0 else MODES[::-1]
    return (*m,'Paired')
def path(t,n,m):return BASE/t/f'{n}-{m}'
def child(n,m,t):
    d=path(t,n,m);p=d/'verified.json'
    req=dict(input=PIN,scan=n,mode=m,worker=sha(Path(__file__).with_name('r46_livetime.py')),
             watch=sha(Path(__file__)),tag=t,source=Path('source-commit.txt').read_text().strip())
    if p.is_file():
        q=read(p);assert q['request']==req and all(sha(d/k)==h for k,h in q['files'].items())
        return
    assert not d.exists() and d.resolve()==d
    deadline=time.monotonic()+900.
    while gpu():
        assert time.monotonic()<deadline,'GPU0 is still occupied'
        time.sleep(2.)
    d.mkdir(parents=True);write(d/'request.json',req)
    trace=[];seen=set()
    print('BENCHMARK',n,m,time.strftime('%T'),flush=True)
    with (d/'worker.log').open('xb') as f:
        launch=time.monotonic()
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','experiments.r46_livetime',str(d),str(launch),PIN,str(n),m],stdout=f,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            ids=gpu();seen.update(ids);trace.append(dict(t=time.monotonic()-launch,processes=' '.join(map(str,ids))))
            try:proc.wait(timeout=.28)
            except subprocess.TimeoutExpired:pass
    store(d/'gpu.csv',trace)
    if proc.returncode:
        print((d/'worker.log').read_text()[-1300:],flush=True)
        raise RuntimeError((n,m,proc.returncode))
    a=read(d/'identity.json')
    assert a['process']==proc.pid and seen=={a['driver']} and all(len(x['processes'].split())<=1 for x in trace)
    assert 320<=a['challenge']-a['prefree']<=336 and abs(a['prefree']-a['post'])<=2
    rows=table(d/'records.csv')
    if m=='Paired':
        assert len(rows)==300 and len(set((r['view'],r['arm'],r['round']) for r in rows))==300
        for k in MODES:
            assert sum(r['arm']==k and r['which']=='0' for r in rows)==75
    else:assert len(rows)==1 and rows[0]['arm']==m
    for r in rows:assert int(r['scan'])==n
    files={v:sha(d/v) for v in ['request.json','worker.log','gpu.csv','identity.json','records.csv']}
    write(p,dict(request=req,num=len(rows),files=files,identity=a,exclusive=True))
def summary(t):
    seals={};items=[];per=[];cold=[];final=[]
    for n in SIX:
        for m in mode_order(n):
            d=path(t,n,m);p=d/'verified.json';q=read(p)
            assert q['exclusive'] and q['request']['input']==PIN and q['request']['scan']==n and q['request']['mode']==m
            assert all(sha(d/k)==h for k,h in q['files'].items())
            seals[d.name]=sha(p)
            r=table(d/'records.csv')
            if m!='Paired':cold+=r;continue
            items+=r
            views=sorted(set(int(x['view']) for x in r));assert len(views)==25
            stats=('us_shade','ms_frame','ms_wall')
            for i in views:
                out=dict(scan=n,view=i)
                for k in MODES:
                    a=[v for v in r if int(v['view'])==i and v['arm']==k]
                    assert len(a)==6 and len(set(x['rgb'] for x in a))==1
                    for s in stats:out[k+s]=st.median(float(v[s]) for v in a)
                for s in stats:out['speed_'+s]=out['Dense'+s]/out['Direct'+s]
                per.append(out)
            y=[a for a in per if a['scan']==n];row=dict(scan=n)
            for k in MODES:
                ctrl,=[v for v in cold if int(v['scan'])==n and v['arm']==k]
                row[k+'cold']=float(ctrl['total']);row[k+'read']=float(ctrl['read'])
                row[k+'peak']=int(ctrl['allocated'])
                for s in stats:row[k+s]=st.median(a[k+s] for a in y)
            for s in stats:
                row['ratio_'+s]=row['Dense'+s]/row['Direct'+s]
                row['med_ratio_'+s]=st.median(a['speed_'+s] for a in y)
                row['wins_'+s]=sum(a['speed_'+s]>1. for a in y)
            final.append(row);print('BENCH_RESULT',n,*[round(row['ratio_'+k],5) for k in stats],flush=True)
    assert [len(x) for x in (seals,items,per,cold,final)]==[18,1800,150,12,6]
    d=BASE/t/'all';d.mkdir(parents=True,exist_ok=True);files={}
    for k,r in [('cold',cold),('trials',items),('views',per),('scenes',final)]:
        p=d/(k+'.csv');store(p,r);files[p.name]=sha(p)
    write(d/'verified.json',dict(children=seals,input=PIN,files=files,watch=sha(Path(__file__))))
    print('BENCH_LOCK',sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--tag',default='direct1');k=a.parse_args();t=k.tag
    assert t.isalnum() and __debug__ and R in BASE.parents and BASE==BASE.resolve() and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert sha(BASE/'inputs1/seal/verified.json')==PIN
    for n in SIX:
        for m in mode_order(n):child(n,m,t)
    summary(t)
