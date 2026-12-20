"""Finite matrix of paired cold and resident timing trials. Never starts a worker on
an occupied GPU. Store full-device memory samples separately from per-process peaks.
"""
import os,sys,subprocess,time,json,hashlib,argparse,csv
from pathlib import Path

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
LAB=Path(os.environ['W46'])/'results/46D-clock';DEVICE=os.environ['CUDA_VISIBLE_DEVICES']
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
    ident=dict(tag=tag,scan=n,arm=arm,cold=repeat,warm=warm,gpu=DEVICE,extension=sha(Path(__file__).with_name('r46_timecast.py')),
        hardware=query('gpu','name,uuid,driver_version,memory.total'),worker=sha(Path(__file__).with_name('r46_postclock.py')),
        monitor=sha(Path(__file__)),commit=Path('source-commit.txt').read_text().strip())
    seal=target/'monitor.json'
    if seal.exists():
        info=read(seal);assert info['request']==ident and info['exclusive']
        for f,h in info['receipts'].items():assert sha(target/f)==h
        print('REUSE46',tag,flush=True);return
    assert not target.exists(),tag
    start=time.monotonic()
    while pids():
        if time.monotonic()-start>a.wait:raise TimeoutError('GPU occupied. No timed work launched.')
        if int(time.monotonic()-start)%60<3:print('OCCUPIED42',tag,int(time.monotonic()-start),flush=True)
        time.sleep(3)
    target.mkdir(parents=True);put(target/'launch.json',ident)
    log=target/'pipeline.log';trace=target/'gpu.csv'
    cmd=[sys.executable,'-B','-u','-m','experiments.r46_postclock',arm,str(n),tag,'--warm',str(warm),'--start']
    print('TIMING46',tag,time.strftime('%Y-%m-%dT%H:%M:%S%z'),flush=True)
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
            try:p.wait(timeout=.35)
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
    ids={int((target/'worker-pid.txt').read_text())}
    if (target/'child-pids.txt').is_file():
        ids.update(int(x.split()[0]) for x in (target/'child-pids.txt').read_text().splitlines())
    assert int((target/'worker-pid.txt').read_text())==p.pid
    own,index,m0,m1,m2=map(int,(target/'driver-check.txt').read_text().split())
    assert own==p.pid and 252<=m1-m0<=268 and abs(m2-m0)<=2
    receipts['driver-check.txt']=sha(target/'driver-check.txt')
    from . import r46_checkmem as guard
    mem=read(target/'driver-memory.json')
    assert guard.verify(mem,259) and mem['gpu']==DEVICE
    assert (own,index,m0,m1,m2)==tuple(mem[k] for k in ('process','driver','prefree','challenge','post'))
    receipts['driver-memory.json']=sha(target/'driver-memory.json')
    apps={index};intervals=[]
    if arm in ('M0','M1'):
        path=target/'gpu-intervals.txt';receipts[path.name]=sha(path)
        records=path.read_text().splitlines()
        assert len(records)==2*(warm+1)
        for line in records:
            pid,lo,hi,rc=line.split();lo=float(lo);hi=float(hi)
            assert int(pid) in ids and int(rc)==0 and hi>lo
            inside=[x for x in samples if lo<=x[0]<=hi]
            guests={i for row in inside for i in row[3] if i!=index}
            assert len(guests)==1 and not guests&apps,(line,guests,apps)
            guest=next(iter(guests));apps.add(guest)
            guest_times=[r[0] for r in samples if guest in r[3]]
            assert len(guest_times)>=2 and min(guest_times)>=lo-.5 and max(guest_times)<=hi+.5
            assert all(index in r[3] for r in inside if guest in r[3])
            intervals.append(dict(pid=int(pid),driver=guest,lo=lo,hi=hi,samples=len(guest_times)))
    exclusive=bool(seen==apps and index in seen and samples and len(seen)==maximum and errors==0 and max(len(x[3]) for x in samples)<=limit)
    for rep in range(1+warm):
        part='warm'+str(rep) if rep else 'cold'
        f=target/part/'verified.json';r=read(f);receipts[str(f.relative_to(target))]=sha(f)
        assert r['request']['scan']==n and r['request']['arm']==arm and r['request']['repeat']==rep
        assert r['request']['module']==ident['worker']
        assert r['request']['source']==ident['commit']
        if arm in ('M0','M1'):
            proof=r['result']['phase_audit']
            assert proof['phase']==dict(sfm=True,align=True,grid=False)
            assert proof['variant']=='quality' and proof['base']==sha(Path(__file__).with_name('r42_clock.py'))
            for k in ('sfm','chart'):
                rel=part+'/'+k+'-artifacts.json'
                receipts[rel]=sha(target/rel)
                assert receipts[rel]==proof[k if k=='sfm' else 'charts']
        else:
            assert r['result']['points']==1016064 and r['result']['extension']['volume']['source_same']
            assert 1016064<=r['result']['extension']['count']<=1041465
        assert r['result']['model_bytes']>0 and not list(f.parent.glob('replicate-*'))
        if repeat==1:
            saved=f.parent/'retained.json';proof=read(saved)
            assert proof['measurement']==sha(f) and proof['post']>=proof['end']-1.e-5
            assert proof['end']==r['mono_start']+r['elapsed']
            receipts[str(saved.relative_to(target))]=sha(saved)
            for name,item in proof['products'].items():
                g=f.parent/'products'/name;assert Path(name).name==name and g==g.resolve()
                assert sha(g)==item['sha'] and g.stat().st_size==item['size']
                receipts[str(g.relative_to(target))]=item['sha']
        else:assert not (f.parent/'retained.json').exists()
        t=r['mono_start'];ts=t+r['elapsed']
        sub=[x for x in samples if t<=x[0]<=ts]
        assert sub and r['result']['points']>0
        ev=r['events'];metrics=dict(part=part,field=ev['field']['elapsed'],common=ev['common']['elapsed'],
            official=r['result'].get('official_s'),end=r['elapsed'],points=r['result']['points'],
            vertices=r['result']['vertices'],torch_MiB=r['result']['peak_b']/1048576,device_MiB=max(x[1] for x in sub),
            util=sum(x[2] for x in sub)/len(sub),samples=len(sub),exclusive=exclusive)
        sequence=sorted(ev.values(),key=lambda item:item['mono'])
        assert [v['stage'] for v in sequence][0]=='runtime'
        spans=[];u=t
        # Use the time between sample midpoints as the weight of the sampled utilization.
        for phase in sequence+[dict(stage='receipt_check',mono=ts)]:
            v=phase['mono'];assert v>=u
            busy=0.;covered=0.;cnt=0
            for i,(mid,mem,util,pids0) in enumerate(sub):
                left=(mid+sub[i-1][0])*.5 if i else t
                right=(mid+sub[i+1][0])*.5 if i+1<len(sub) else ts
                sec=max(0.,min(right,v)-max(left,u))
                assert 0<=util<=100
                if sec:
                    busy+=sec*util/100.;covered+=sec
                    cnt+=int(u<mid<=v)
            assert abs(covered-(v-u))<.0001 and busy<=v-u+.0001
            spans.append(dict(stage=phase['stage'],wall=v-u,busy_estimate=busy,centres=cnt))
            u=v
        assert abs(sum(x['wall'] for x in spans)-r['elapsed'])<.0001
        metrics.update(model_bytes=r['result']['model_bytes'],busy_estimate=sum(x['busy_estimate'] for x in spans),stages=spans)
        details.append(metrics)
        print('RECORD46',tag,part,*(round(metrics[k],4) for k in ('field','common','points','device_MiB')),exclusive,flush=True)
    for f in ('worker-pid.txt','child-pids.txt'):
        if (target/f).exists():receipts[f]=sha(target/f)
    receipts.update({'gpu.csv':sha(trace),'pipeline.log':sha(log)})
    put(seal,dict(request=ident,records=details,process_wall=wall,pids=sorted(seen),driver_worker=index,children=intervals,errors=errors,
        exclusive=exclusive,receipts=receipts))
    assert exclusive,(tag,seen,errors)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--scan',type=int,nargs='+',choices=(55,63,65,69,83,97),required=True)
    p.add_argument('--arms',nargs='+',required=True,choices=('M0','M1','K','Native'))
    p.add_argument('--repeats',nargs='+',type=int,choices=(1,2,3),default=[1,2,3])
    p.add_argument('--wait',type=int,default=18000)
    o=p.parse_args();assert o.tag.isalnum()
    assert set(o.scan)<=set({'0':(55,65,83),'1':(63,69,97)}[DEVICE])
    for n in o.scan:
        for r in o.repeats:
            for arm in (o.arms if r!=2 else o.arms[::-1]):run(o,n,arm,r)
