"""Finite matrix of paired cold and resident timing trials. Never starts a worker on
an occupied GPU. Store full-device memory samples separately from per-process peaks.
"""
import os,sys,subprocess,time,json,hashlib,argparse,csv
from pathlib import Path

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
LAB=Path(os.environ['W'])/'results/42D/paired';DEVICE=os.environ['CUDA_VISIBLE_DEVICES']
assert __debug__ and ROOT in LAB.resolve().parents and LAB==LAB.resolve() and DEVICE in ('0','1')

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def put(f,data):
    temp=f.with_suffix('.pending')
    temp.write_text(json.dumps(data,ensure_ascii=True,indent=2))
    temp.replace(f)

def query(what,keys):
    a=['nvidia-smi','-i',DEVICE,'--query-'+what+'='+keys,'--format=csv,noheader,nounits']
    return subprocess.check_output(a,text=True,stderr=subprocess.DEVNULL,timeout=10).strip()
def pids():
    return [int(x.strip()) for x in query('compute-apps','pid').splitlines() if x.strip()]

def run(a,n,arm,repeat):
    tag=f'{a.tag}-{n}-{arm}-c{repeat}'
    target=LAB/tag;warm=3 if repeat==3 else 0
    ident=dict(tag=tag,scan=n,arm=arm,cold=repeat,warm=warm,gpu=DEVICE,
        hardware=query('gpu','name,uuid,driver_version,memory.total'),worker=sha(Path(__file__).with_name('r42_pclock.py')),
        monitor=sha(Path(__file__)),commit=Path('source-commit.txt').read_text().strip())
    seal=target/'monitor.json'
    if seal.exists():
        info=read(seal);assert info['request']==ident and info['exclusive']
        for f,h in info['receipts'].items():assert sha(target/f)==h
        print('REUSE42',tag,flush=True);return
    assert not target.exists(),tag
    start=time.monotonic()
    while pids():
        if time.monotonic()-start>a.wait:raise TimeoutError('GPU occupied. No timed work launched.')
        if int(time.monotonic()-start)%60<3:print('OCCUPIED42',tag,int(time.monotonic()-start),flush=True)
        time.sleep(3)
    target.mkdir(parents=True);put(target/'launch.json',ident)
    log=target/'pipeline.log';trace=target/'gpu.csv'
    cmd=[sys.executable,'-B','-u','-m','experiments.r42_pclock',arm,str(n),tag,'--warm',str(warm),'--start']
    print('TIMING42',tag,time.strftime('%Y-%m-%dT%H:%M:%S%z'),flush=True)
    seen=set();errors=0;samples=[]
    with log.open('xb') as f,trace.open('x',newline='') as g:
        w=csv.writer(g);w.writerow(['mono','memory_MiB','gpu_percent','power_W','processes'])
        t0=time.monotonic()
        p=subprocess.Popen(cmd+[str(t0)],stdout=f,stderr=subprocess.STDOUT)
        while p.poll() is None:
            try:
                fields=query('gpu','memory.used,utilization.gpu,power.draw').split(',')
                ps=pids();ts=time.monotonic();seen.update(ps)
                w.writerow([ts,*fields,' '.join(map(str,ps))]);g.flush()
                samples.append((ts,int(fields[0]),int(fields[1]),ps))
            except (subprocess.SubprocessError,ValueError) as err:
                errors+=1;print('SAMPLE_ERROR',repr(err),flush=True)
            try:p.wait(timeout=.75)
            except subprocess.TimeoutExpired:pass
        wall=time.monotonic()-t0
    if p.returncode:
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-1600));print(f.read().decode('utf8','replace'),flush=True)
        raise RuntimeError((tag,p.returncode))
    details=[];receipts={}
    # Worker remains resident across all its trials. Refine/mesh use distinct children.
    maximum=1+(2*(warm+1) if arm in ('M0','M1') else 0)
    limit=2 if arm in ('M0','M1') else 1
    exclusive=bool(samples and seen and len(seen)<=maximum and errors==0 and max(len(x[3]) for x in samples)<=limit)
    for rep in range(1+warm):
        part='warm'+str(rep) if rep else 'cold'
        f=target/part/'verified.json';r=read(f);receipts[str(f.relative_to(target))]=sha(f)
        assert r['request']['scan']==n and r['request']['arm']==arm and r['request']['repeat']==rep
        assert r['request']['module']==ident['worker']
        proof=r['result']['phase_audit']
        assert proof['phase']==dict(sfm=True,align=True,grid=False)
        assert proof['variant']=='quality' and proof['base']==sha(Path(__file__).with_name('r42_clock.py'))
        for k in ('sfm','chart'):
            rel=part+'/'+k+'-artifacts.json'
            receipts[rel]=sha(target/rel)
            assert receipts[rel]==proof[k if k=='sfm' else 'charts']
        t=r['mono_start'];ts=t+r['elapsed']
        sub=[x for x in samples if t<=x[0]<=ts]
        assert sub and r['result']['points']>0
        ev=r['events'];metrics=dict(part=part,field=ev['field']['elapsed'],common=ev['common']['elapsed'],
            official=r['result'].get('official_s'),end=r['elapsed'],points=r['result']['points'],
            vertices=r['result']['vertices'],torch_MiB=r['result']['peak_b']/1048576,device_MiB=max(x[1] for x in sub),
            util=sum(x[2] for x in sub)/len(sub),samples=len(sub),exclusive=exclusive)
        details.append(metrics)
        print('RECORD42',tag,part,*(round(metrics[k],4) for k in ('field','common','points','device_MiB')),exclusive,flush=True)
    receipts.update({'gpu.csv':sha(trace),'pipeline.log':sha(log)})
    put(seal,dict(request=ident,records=details,process_wall=wall,pids=sorted(seen),errors=errors,
        exclusive=exclusive,receipts=receipts))
    assert exclusive,(tag,seen,errors)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--scan',type=int,nargs='+',choices=(24,37,40,106),required=True)
    p.add_argument('--arms',nargs='+',required=True,choices=('M0','M1'))
    p.add_argument('--repeats',type=int,nargs='+',choices=(1,2,3),default=[1,2,3])
    p.add_argument('--wait',type=int,default=1800)
    o=p.parse_args();assert o.tag.isalnum()
    for n in o.scan:
        for r in o.repeats:
            for arm in (o.arms if r!=2 else o.arms[::-1]):run(o,n,arm,r)
