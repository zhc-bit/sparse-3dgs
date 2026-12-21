"""46K16. All six permutations of K, R and Z per development scene. This parent never initializes a CUDA context."""
import os,sys,subprocess,time,hashlib,csv,argparse,json
from pathlib import Path
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
BASE=Path(os.environ['W46'])/'results/46K16-time'
SIX=(24,37,40,106)
PART={'0':(24,40),'1':(37,106)}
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
         ('r46_trimonitorb','r46_warp','r46_pairlock','r46_pairmonitor','r46_pairclock','r46_zerowholeb','r46_checkmem','r46_sparseop','r46_triclock','r46_singlesh','r46_bundle','r46_gradrepeat','r46_exactvjp','r46_riskfixed','r34_risk','r46_gradprobe','r46_rowengine','r46_kernel','r46_dualcodec','r46_directcuda','r42_clock','r41_triplet','r42_native','r43_fitter','r43_points')}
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
    assert ident['source']==req['commit'] and ident['module']==req['files']['r46_triclock']
    assert ident['device']==req['gpu'] and ident['upstream']==req['files']['r42_clock']
    assert res['points']==1016064 and res['degree']==3 and res['steps']==24 and res['profile']['solver']==req['files']['r46_rowengine']
    assert res['vertices']>0 and res['peak_b']>0 and 1016064*60<=res['model_bytes']<1016064*110
    assert q['elapsed']>=res['grid_s'] and not list(z.glob('replicate-*'))
    a=read(z/'retained.json');assert a['measurement']==sha(z/'verified.json') and a['end']<=a['post']+1.e-5
    assert a["all"]==(req["version"]=="K" and req["cold"]==1 and rep==0)
    if req["version"]=="K":assert not a["prior"]
    else:
        prior=a["prior"]
        assert prior["pin"]=="f296bb72300338de2dcdb83c67d2dd9960682eb8fd13fa8ba77d8ef705acfb21"
        assert prior["current"]==prior["reference"] and prior["geometry"]==res["geometry"]
        assert prior["current"]["field.json"]==res["model"] and prior["current"]["surface.ply"]==res["mesh"]
        assert len(prior["current"])==5
    assert ident["reduction"]==req["version"] in ("K","R","Z") and len(ident["vjp"])==(0 if req["version"]=="K" else 64)
    assert not req["trace"] and res["method"].endswith("-"+req["version"])
    if req['trace']:
        assert len(read(z/'probe-hashes.json'))>=15
        receipts[part+'/probe-hashes.json']=sha(z/'probe-hashes.json')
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
def run(prefix,n,i,version,period,trace=False):
    t=prefix+('Probe' if trace else 'Time')+version
    assert n in PART[GPU] and i in (1,2,3,4,5,6)
    assert not trace and order(n,i)[period-1]==version
    d=folder(t,n,i);warm=1
    assert d==d.resolve() and d.parent==BASE
    req=dict(scan=n,tag=t,gpu=GPU,cold=i,trace=trace,qualification=qualification(),version=version,period=period,warm=warm,files=code(),
        hardware=query('gpu','name,uuid,driver_version,memory.total'),commit=Path('source-commit.txt').read_text().strip())
    if (d/'monitor.json').is_file():recheck(d,req);print('RECHECK',d.name,flush=True);return
    assert not d.exists(),d
    deadline=time.monotonic()+1200.
    while pids():
        assert time.monotonic()<deadline,'Device occupied'
        time.sleep(3)
    d.mkdir(parents=True);put(d/'launch.json',req)
    print('ONCE46',d.name,time.strftime('%FT%T%z'),flush=True)
    cmd=[sys.executable,'-B','-u','-m','experiments.r46_triclock',str(n),d.name,'--version',version,'--warm',str(warm)]+(['--trace'] if trace else [])+['--start']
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
PERMS=("KRZ","ZRK","RZK","KZR","ZKR","RKZ")
def order(n,i):
    assert n in SIX and 1<=i<=6
    return PERMS[(i-1+SIX.index(n))%6]
def hardware():
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,uuid,driver_version,memory.total","--format=csv,noheader,nounits"],text=True)
    h=dict(x.strip().split(", ",1) for x in raw.splitlines())
    assert set(h)==set(PART) and len(set(h.values()))==2
    for v in h.values():
        name,uid,driver,mem=v.split(", ")
        assert (name,driver,mem)==("NVIDIA A100 80GB PCIe","525.105.17","81920") and uid.startswith("GPU-")
    return h
def qualification():
    root=BASE.parent/"46K15-whole2/cross3"
    assert root==root.resolve(strict=True)
    seals={};hw=hardware()
    for n in SIX:
        p=root/f"scan{n}"
        assert p.resolve()==p
        m=read(p/"verified.json");r=m["request"]
        assert r["scan"]==n and r["tag"]=="cross3" and r["device"]!=r["original"]
        assert set(r["physical"])==set(hw)
        for i,x in r["physical"].items():
            index,uid,name,bus=x.split(", ")
            assert index==i and (name,uid)==tuple(hw[i].split(", ")[:2])
        assert r["code"]==code()["r46_zerowholeb"]
        assert m["divergent"]==[] and set(m["same"])=={"bank","series","final"} and all(m["same"].values())
        assert m["err"]<.00002
        for k,h in m["files"].items():
            assert k in ("request.json","stages.csv") and sha(p/k)==h
        assert r==read(p/"request.json")
        with (p/"stages.csv").open() as f:rows=list(csv.DictReader(f))
        assert len({z["stage"] for z in rows})==len(rows)==41
        assert all(z["original"]==z["cold"]==z["resident"] and z["distinct"]=="1" for z in rows)
        d=root.parent/f"cross3-{n}-p1"
        assert d==d.resolve() and sha(d/"verified.json")==r["pin"]
        seals[str(n)]=sha(p/"verified.json")
    return seals
def design():
    import itertools
    for n in SIX:
        assert {tuple(order(n,i)) for i in range(1,7)}==set(itertools.permutations("KRZ"))
        for arm in ("K","R","Z"):
            counts=[sum(order(n,i)[j]==arm for i in range(1,7)) for j in range(3)]
            assert counts==[2,2,2]
    return True
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("--design",action="store_true")
    a=p.parse_args();assert a.tag.isalnum() and design()
    if a.design:
        print("ORDER_CHECK",len(SIX),len(PERMS),len(code()),flush=True)
    else:
        assert GPU in PART
        print("QUALIFIED_K15",json.dumps(qualification(),sort_keys=True),flush=True)
        for i in range(1,7):
            for n in PART[GPU]:
                for period,version in enumerate(order(n,i),1):
                    run(a.tag,n,i,version,period)
        print("TRI_DONE",GPU,a.tag,flush=True)
