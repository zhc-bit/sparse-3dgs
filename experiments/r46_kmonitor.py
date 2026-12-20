"""46K5. Finite paired GPU trials. This parent never initializes a CUDA context."""
import os,sys,subprocess,time,hashlib,csv,argparse,json
from pathlib import Path
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
BASE=Path(os.environ['W46'])/'results/46K5-rebuild'
SIX=(55,63,65,69,83,97)
PART={'0':(55,65,83),'1':(63,69,97)}
GPU=os.environ.get('CUDA_VISIBLE_DEVICES','')
assert __debug__ and ROOT in BASE.parents and BASE.resolve()==BASE
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8*1048576),b''):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,x):
    assert p==p.resolve() and BASE in p.parents and not p.exists()
    tmp=p.with_suffix('.pending')
    with tmp.open('x') as t:json.dump(x,t,sort_keys=True,indent=2)
    tmp.replace(p)
def query(group,keys):
    return subprocess.check_output(['nvidia-smi','-i',GPU,'--query-'+group+'='+keys,
          '--format=csv,noheader,nounits'],text=True,timeout=12).strip()
def pids():
    return [int(x.strip()) for x in query('compute-apps','pid').splitlines() if x.strip()]
def code():
    return {k:sha(Path(__file__).with_name(k+'.py')) for k in
         ('r46_kmonitor','r46_checkmem','r46_sparseop','r46_kclock','r46_singlesh','r46_rowengine','r46_kernel','r46_dualcodec','r46_directcuda','r42_clock','r41_triplet','r42_native','r43_fitter','r43_points')}
def folder(t,n,i):return BASE/f'{t}-{n}-c{i}'
def recheck(d,req=None):
    assert d==d.resolve() and d.parent==BASE
    v=read(d/'monitor.json')
    if req is not None:assert req==v['request']
    assert v['exclusive'] and v['errors']==0 and v['request']['files']==code()
    assert all((d/f).resolve()==d/f and d in (d/f).resolve().parents and sha(d/f)==h for f,h in v['receipts'].items())
    return v
def check_data(d,part,n,rep,req,receipts):
    z=d/part;q=read(z/'verified.json');ident=q['request'];res=q['result']
    assert ident==read(z/'request.json') and q['events']==read(z/'events.json')
    assert ident['repeat']==rep and ident['scan']==n and ident['arm']=='Native'
    assert ident['source']==req['commit'] and ident['module']==req['files']['r46_kclock']
    assert ident['device']==req['gpu'] and ident['upstream']==req['files']['r42_clock']
    assert res['points']==1016064 and res['degree']==3 and res['steps']==24 and res['profile']['solver']==req['files']['r46_rowengine']
    assert res['vertices']>0 and res['peak_b']>0 and 1016064*60<=res['model_bytes']<1016064*110
    assert q['elapsed']>=res['grid_s'] and not list(z.glob('replicate-*'))
    a=read(z/'retained.json');assert a['measurement']==sha(z/'verified.json') and a['end']<=a['post']+1.e-5
    assert a['all']==(req['cold']==1 and rep==0)
    prod=z/a['folder'];assert prod.resolve()==prod and prod.parent==z
    if a['all']:
        data=a['products']
        assert data['field.json']['sha']==res['model'] and data['surface.ply']['sha']==res['mesh']
        assert sum(data[k]['bytes'] for k in ('field.json','geometry.npz','angles.bin'))==res['model_bytes']
        q1=read(prod/'field.json')
        assert q1['geometry']==res['geometry'] and q1['stat']['literal']==0
        assert set(q1['files'])=={'geometry.npz','angles.bin'} and all(data[k]['sha']==v for k,v in q1['files'].items())
    q0=read(prod/'complete.json')
    assert q0['field']['degree']==3 and q0['field']['geometry']==res['geometry'] and q0['video']==0
    assert q0['identity']['arm']=='Native' and res['profile']==read(prod/'profile.json')
    for f in ('verified.json','events.json','request.json','retained.json','field-receipt.json'):
        receipts[part+'/'+f]=sha(z/f)
    for f,t in a['products'].items():
        p=prod/f;assert p.resolve()==p and p.parent==prod and p.stat().st_size==t['bytes'] and sha(p)==t['sha']
        receipts[str(p.relative_to(d))]=t['sha']
def run(t,n,i):
    assert n in PART[GPU] and i in (1,2,3)
    d=folder(t,n,i);warm=3 if i==3 else 0
    assert d==d.resolve() and d.parent==BASE
    req=dict(scan=n,tag=t,gpu=GPU,cold=i,warm=warm,files=code(),
        hardware=query('gpu','name,uuid,driver_version,memory.total'),commit=Path('source-commit.txt').read_text().strip())
    if (d/'monitor.json').is_file():recheck(d,req);print('RECHECK',d.name,flush=True);return
    assert not d.exists(),d
    deadline=time.monotonic()+1200.
    while pids():
        assert time.monotonic()<deadline,'Device occupied'
        time.sleep(3)
    d.mkdir(parents=True);put(d/'launch.json',req)
    print('ONCE46',d.name,time.strftime('%FT%T%z'),flush=True)
    cmd=[sys.executable,'-B','-u','-m','experiments.r46_kclock',str(n),d.name,'--warm',str(warm),'--start']
    samples=[];seen=set();errors=0
    with (d/'pipeline.log').open('xb') as f,(d/'gpu.csv').open('x',newline='') as g:
        w=csv.writer(g);w.writerow(['mono','memory_MiB','gpu_percent','power_W','processes'])
        begin=time.monotonic();proc=subprocess.Popen(cmd+[str(begin)],stdout=f,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            try:
                val=query('gpu','memory.used,utilization.gpu,power.draw').split(',')
                ids=pids();seen.update(ids);s=time.monotonic()
                w.writerow([s,*val,' '.join(map(str,ids))]);g.flush()
                samples.append((s,int(val[0]),int(val[1]),ids))
            except (subprocess.SubprocessError,ValueError) as exc:
                errors+=1;print('SAMPLE_FAILURE',str(exc),flush=True)
            try:proc.wait(timeout=.35)
            except subprocess.TimeoutExpired:pass
        elapsed=time.monotonic()-begin
    if proc.returncode:
        print((d/'pipeline.log').read_text(errors='replace')[-1280:],flush=True)
        raise RuntimeError((d.name,proc.returncode))
    a=read(d/'identity.json')
    from . import r46_checkmem as guard
    assert guard.verify(a,325) and a['gpu']==GPU
    assert errors==0 and a['process']==proc.pid and seen=={a['driver']} and len(samples)>8
    assert 320<=a['challenge']-a['prefree']<=336 and abs(a['post']-a['prefree'])<=2
    assert all(len(s[-1])<=1 for s in samples)
    receipts={k:sha(d/k) for k in ('launch.json','identity.json','pipeline.log','gpu.csv')}
    for j in range(warm+1):check_data(d,'warm'+str(j) if j else 'cold',n,j,req,receipts)
    put(d/'monitor.json',dict(request=req,exclusive=True,identity=a,errors=errors,
        receipts=receipts,seconds=elapsed,samples=len(samples),peak=max(x[1] for x in samples)))
    recheck(d,req)
    print('ONCE_VALID',d.name,round(elapsed,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    p.add_argument('--scan',type=int,choices=SIX,nargs='+',required=True)
    p.add_argument('--repeat',type=int,nargs='+',choices=(1,2,3),default=[1,2,3])
    q=p.parse_args();assert q.tag.isalnum() and GPU in PART and set(q.scan)<=set(PART[GPU])
    for i in q.repeat:
        for n in q.scan:run(q.tag,n,i)
