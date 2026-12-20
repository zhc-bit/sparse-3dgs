"""46I controller: one clean process per scene on an exclusive physical card."""
from . import r46_oncewatch as M,r46_checkmem as G
from .r46_oncewatch import ROOT,GPU,pids,query,sha,read,Path,hashlib,time,csv,subprocess,sys,os,json,argparse
import itertools,statistics
ROOT46=Path(os.environ['W46'])/'results/46I-fit-time'
assert __debug__ and ROOT in ROOT46.parents and ROOT46==ROOT46.resolve()
DEV=(24,37,40,106)
ARMS=('Dense','Post','Kernel')
def write(f,q):
    assert ROOT46 in f.parents and f==f.resolve() and not f.exists()
    with f.open('x') as w:json.dump(q,w,sort_keys=True)
def table(f,rows):
    assert ROOT46 in f.parents and f==f.resolve() and rows and not f.exists()
    with f.open('x') as w:
        a=csv.DictWriter(w,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
def seal(d,q,files):
    a=dict(request=q,files={key:sha(d/key) for key in files})
    write(d/'verified.json',a)
def check(d,q):
    a=read(d/'verified.json')
    assert a['request']==q
    for k,h in a['files'].items():assert (d/k).parent==d and sha(d/k)==h
def code():
    return dict(source=Path('source-commit.txt').read_text().strip(),
          scripts={k:sha(Path(__file__).with_name('r46_'+k+'.py'))
          for k in ('kernel','kerneltrain','kerneltime','kernelwatch','checkmem','oncewatch','dualcodec','directcuda')})
def analyze(d,q):
    check(d,q)
    a=read(d/'identity.json');assert G.verify(a,259) and a['gpu']==q['gpu']
    with (d/'gpu.csv').open() as f:tr=list(csv.DictReader(f))
    assert {int(r['driver']) for r in tr if r['driver']}=={a['driver']}
    assert sum(bool(r['driver']) for r in tr)>5 and {int(r['process']) for r in tr}=={a['process']}
    with (d/'raw.csv').open() as f:rows=list(csv.DictReader(f))
    r=[x for x in rows if int(x['repeat'])>0]
    assert len(rows)==21 and len(r)==18 and len(set(x['init'] for x in r))==1
    orders=[tuple(x['arm'] for x in r if x['repeat']==str(k)) for k in range(1,7)]
    assert set(orders)==set(itertools.permutations(ARMS))
    out=[]
    for m in ARMS:
        a=[x for x in r if x['arm']==m]
        assert len(a)==6 and {int(x['scan']) for x in a}=={q['scan']}
        assert all(len(x['digest'])==64 and int(x['over'])>=int(x['over2'])>=0 for x in a)
        t=dict(scan=q['scan'],arm=m,hashes=len(set(x['digest'] for x in a)))
        for k in a[0]:
            if k in ('scan','arm','repeat','position','digest'):continue
            seq=[float(x[k]) for x in a]
            t[k]=max(seq) if k in ('fit_extra','through_extra','read_extra','over','over2','dc','worst','fallback') else sum(seq) if k in ('old','same') else statistics.median(seq)
        t['fastest']=min(float(x['durable']) for x in a)
        t['slowest']=max(float(x['durable']) for x in a)
        out.append(t)
    return out
def run(n,t,model,h):
    d=ROOT46/t/f'scan{n}'
    q=dict(scan=n,tag=t,model=model,seal=h,gpu=GPU,card=query('gpu','uuid,name,memory.total,driver_version'),**code())
    if (d/'verified.json').exists():return analyze(d,q)
    assert d==d.resolve() and not d.exists()
    d.mkdir(parents=True);write(d/'request.json',q)
    limit=time.monotonic()+1800
    while pids():
        if time.monotonic()>limit:raise TimeoutError('no exclusive device')
        time.sleep(3)
    trace=[];start=time.monotonic()
    with (d/'worker.log').open('xb') as out:
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','experiments.r46_kerneltime',str(n),model,h,str(d)],
            stdout=out,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            seen=pids()
            trace.append(dict(seconds=time.monotonic()-start,process=proc.pid,driver=' '.join(map(str,seen))))
            try:proc.wait(timeout=.31)
            except subprocess.TimeoutExpired:pass
    table(d/'gpu.csv',trace)
    if proc.returncode:
        print('\n'.join((d/'worker.log').read_text().splitlines()[-5:])[-600:],flush=True)
        raise RuntimeError((n,proc.returncode))
    assert all(len(r['driver'].split())<=1 for r in trace)
    seal(d,q,('worker.log','raw.csv','identity.json','gpu.csv','request.json'))
    out=analyze(d,q)
    print('KERNEL_DURABLE',n,*[round(a['durable'],4) for a in out],flush=True)
    return out
def main(t,m,h):
    assert GPU in ('0','1') and t.isalnum() and m.isalnum() and len(h)==64
    rows=[];pins={}
    for n in DEV:
        rows+=run(n,t,m,h)
        pins[str(n)]=sha(ROOT46/t/f'scan{n}/verified.json')
    dst=ROOT46/t/'all';out=[]
    for k in ARMS:
        seq=[r for r in rows if r['arm']==k]
        out.append(dict(arm=k,**{n:statistics.mean(x[n] for x in seq) for n in seq[0] if n not in ('scan','arm')}))
    req=dict(tag=t,model=m,seal=h,pins=pins,**code())
    if not (dst/'verified.json').exists():
        dst.mkdir(parents=True);table(dst/'scenes.csv',rows);table(dst/'means.csv',out)
        seal(dst,req,('scenes.csv','means.csv'))
    check(dst,req);print('DURABLE_LOCK',sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('model');p.add_argument('pin')
    a=p.parse_args()
    if a.pin=='test':print(code()['source'])
    else:main(a.tag,a.model,a.pin)
