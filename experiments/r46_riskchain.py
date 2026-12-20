"""46K11 complete pipeline including checked extinction. Reuse frozen R42's timing boundaries. Fit only native SH3."""
import time,os,sys,argparse,gc,subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from . import r42_clock as C,r46_rowengine as K5,r46_bundle as J,r42_camera as cal
from .r42_clock import k,native,io,torch
from .r46_singlesh import rec
SIX=(24,37,40,106)
D=None
HERE=Path(__file__).resolve()
BASE=rec.checked(Path(os.environ['W46'])/'results/46K11-chain')
GPU=os.environ['CUDA_VISIBLE_DEVICES']
assert BASE.parent.parent==HERE.parents[3] and __debug__
OLD=C.ktime
STAMP=C.stamp
def verify():
    from . import r46_checkmem as guard
    a=guard.challenge(325)
    assert guard.verify(a,325)
    return a
def measured(a,m,d,b,start,ev):
    def mark(label):C.mark(start,ev,d,label)
    def hook(group,method,label):
        original=getattr(group,method)
        def step(*args,**kw):
            value=original(*args,**kw);mark(label)
            return value
        return patch.object(group,method,step)
    assert a.arm=='Native'
    with ExitStack() as ctx:
        for args in ((cal,'input42','load_native'),(k,'measure39','measure'),(k,'refine39','remeasure')):
            ctx.enter_context(hook(*args))
        ctx.enter_context(D.trajectory(mark));ctx.enter_context(D.points())
        value=OLD(a,m,d,b,start,ev)
    target=b/'Native'/f'scan{a.scan}/K'
    q=io.read(target/'complete.json')
    assert q['field']['degree']==3 and q['field']['count']==1016064 and q['video']==0
    assert io.read(target/'profile.json')==D.identity()
    order=('runtime','weights','load_native','depth_flow','position','measure','remeasure','graph',
        'extinction','geometry_checks','appearance_input','colour','field_verify','field','common','receipts')
    assert tuple(ev)==order and all(ev[i]['mono']<=ev[j]['mono'] for i,j in zip(order,order[1:]))
    value.update(method='K-Native-SH3-Direct-Rows' if D is K5 else 'K-Native-SH3-Direct',profile=D.identity(),geometry=q['field']['geometry'],
        base_complete=io.sha(target/'complete.json'),model_bytes=sum((target/k).stat().st_size for k in D.PRODUCT),
        mesh_bytes=(target/'surface.ply').stat().st_size,source=q['inputs'],degree=3,steps=24)
    return value
def record(d,name,obj):
    if name=='request':
        obj.update(config=D.identity(),upstream=io.sha(Path(C.__file__)),overrides=signatures())
    STAMP(d,name,obj)
    if name!='verified':return
    r=obj['request'];o=obj['result'];n=r['scan']
    assert r['arm']=='Native' and d.parent==LOG and o['profile']==r['config']
    end=obj['mono_start']+obj['elapsed'];assert time.monotonic()>=end-1.e-5
    b,=d.glob('replicate-*')
    assert b==b.resolve() and b.parent==d and b.is_dir()
    src=b/'Native'/f'scan{n}/K'
    meta=rec.read(src/'complete.json',o['base_complete'])
    assert meta['field']['sha']==o['model'] and meta['mesh']['sha']==o['mesh']
    save=LOG.name.endswith('-p0') and d.name=='cold'
    out=d/('products' if save else 'diagnostics');out.mkdir()
    names=['complete.json','profile.json','color.csv','source.csv','solver_diagnostic.csv','solver.csv','probe.csv',
           'trace.csv','checks.csv','rates.csv','triplet.json']
    if save:names+=[*D.PRODUCT,'median.npz','surface.ply']
    info={}
    for key in names:
        f=src/key;assert f==f.resolve(strict=True) and b in f.parents and f.is_file()
        h=o['base_complete'] if key=='complete.json' else meta['files'][key]
        rec.match(f,h);dest=out/key
        os.link(f,dest);assert os.path.samefile(f,dest)
        info[key]=dict(sha=h,bytes=f.stat().st_size)
    STAMP(d,'retained',dict(measurement=rec.sha(d/'verified.json'),products=info,all=save,
                end=end,post=time.monotonic(),folder=out.name))
def start(a):
    global LOG,D
    assert a.version in ('J','K')
    D=J if a.version=='J' else K5
    LOG=rec.checked(BASE/a.tag)
    assert a.tag.replace('-','').isalnum() and LOG.parent==BASE and LOG.is_dir()
    assert not any(LOG.glob('warm*')) and not (LOG/'cold').exists()
    assert GPU==('0' if a.scan in (24,40) else '1') and torch.cuda.get_device_name().startswith('NVIDIA A100')
    a.arm='Native';a.front=False
    with ExitStack() as ctx:
        for mod in (C,cal,native):
            ctx.enter_context(patch.object(mod,'DEV',SIX))
        for attr,what in (('LAB',BASE),('SCRIPT',HERE),('ktime',measured),('stamp',record)):
            ctx.enter_context(patch.object(C,attr,what))
        ctx.enter_context(fixed(a.scan))
        diag=ctx.enter_context(Risk.activate())
        ctx.enter_context(capture())
        C.run(a)
        assert len(diag)==1+a.warm
        for i,z in enumerate(diag):rec.put(LOG/("warm"+str(i) if i else "cold")/"risk.json",z)
    rec.put(LOG/'identity.json',verify())
from contextlib import contextmanager
import numpy as np
@contextmanager
def capture():
    # Probe jobs only. Do not compare their times with normal jobs.
    measurements=[]
    def dig(name,val):
        if torch.is_tensor(val):val=val.detach().cpu().numpy()
        if isinstance(val,np.ndarray):
            if val.dtype.hasobject:raise ValueError(name)
            measurements.append(dict(stage=name,shape=list(val.shape),dtype=str(val.dtype),hash=k.rawsha(val)))
        elif isinstance(val,dict):
            for i,item in sorted(val.items(),key=lambda x:str(x[0])):dig(f'{name}.{i}',item)
        elif isinstance(val,(tuple,list)):
            for i,item in enumerate(val):dig(f'{name}.{i}',item)
    def hook(module,key,fn):
        old=getattr(module,key)
        def wrap(*a,**kw):
            out=old(*a,**kw);dig(key,fn(out))
            return out
        return patch.object(module,key,wrap)
    def snapshot(d,name,obj):
        if name=='request':measurements.clear()
        if name=='verified':
            assert {z['stage'].split('.')[0] for z in measurements}=={'estimate','movement','measure39','refine39','build','fit_w'}
            STAMP(d,'probe-hashes',measurements)
        return record(d,name,obj)
    with ExitStack() as ctx:
        for group,key,fn in [(native,'estimate',lambda r:r[0]),(k,'movement',lambda r:r),(k,'measure39',lambda r:r),
                              (k,'refine39',lambda r:r[:3]),(J.core.F,'build',lambda r:r[:3]),(J.core.F,'fit_w',lambda r:r[0])]:
            ctx.enter_context(hook(group,key,fn))
        ctx.enter_context(patch.object(C,'stamp',snapshot))
        yield
from . import r46_fixedrun as U,r46_riskfixed as Risk
from .r46_fixedrun import F,P,G
PINS={"24":"e7d1ecd739bfe866c1f881c78ce422513f6311934c5cd122fdd0f17b9ea2885b","37":"73c1268f48ad1986b7c4139a3496bbc1e62cbce30849848e4bfaf2250c182a30","40":"12b3f63f368f8455fad86d996da856aa90cac4ba189eff1713a25a969326f6e3","106":"7df58acbdd593dc225a3fe8e25b03a5932024533d9e3b236c0ab251fdc750e2c"}
def signatures():
    return {Path(m.__file__).name:rec.sha(Path(m.__file__)) for m in (U,F,P,G,U.A,C,D or K5,J.core,k,cal,native,Risk,Risk.Old)}
def previous(n):
    r=F.BASE/"full1";d=r/"compared"/f"scan{n}"
    rec.match(d/"verified.json",PINS[str(n)]);proof=rec.verify(d)
    assert proof["first"]==181 and proof["depth"]==proof["rgb"]==1 and proof["request"]["source"]==rec.sha(Path(U.__file__))
    p=r/"p0"/f"scan{n}"
    h=proof["request"]["pins"]["0"];rec.match(p/"verified.json",h)
    v=rec.verify(p)
    return dict(z=v["z"],rgb=v["rgb"])
@contextmanager
def fixed(n):
    expect=previous(n);lib,proof=U.verify()
    old=k.movement
    def run(*args,**kw):
        with P.linear() as up,F.active(lib) as v:
            state=old(*args,**kw)
        assert len(v)==180 and len(up)==360
        marks={key:k.rawsha(state[key]) for key in ("z","rgb")}
        assert marks==expect,(marks,expect)
        return state
    with patch.object(k,"movement",run):yield
def check(n,t,i):
    d=BASE/f"{t}-{n}-p{i}";q=rec.read(d/"identity.json")
    from . import r46_checkmem as guard
    assert guard.verify(q,325) and q["gpu"]==GPU
    req=dict(scan=n,stage=i,tag=t,device=GPU,code=rec.sha(HERE),parent=PINS[str(n)])
    files=[d/"identity.json"]
    for mode in (("cold","warm1") if i else ("cold",)):
        z=d/mode
        info=rec.read(z/"verified.json");proof=rec.read(z/"retained.json")
        assert info["request"]==rec.read(z/"request.json") and info["request"]["overrides"]==signatures()
        assert info["request"]["module"]==rec.sha(HERE) and info["request"]["scan"]==n
        assert proof["measurement"]==rec.sha(z/"verified.json") and proof["all"]==(i==0)
        assert not list(z.glob("replicate-*"))
        files.extend(z/(name+".json") for name in ("verified","retained","events","probe-hashes","field-receipt","request","risk"))
        for name,u in proof["products"].items():
            f=z/proof["folder"]/name;rec.match(f,u["sha"]);files.append(f)
        a=rec.read(z/"probe-hashes.json")
        assert len(a)==35
        rec0=rec.read(z/"field-receipt.json")
        assert rec0["field"]["geometry"]==info["result"]["geometry"] and rec0["mesh"]["sha"]==info["result"]["mesh"]
    return d,req,files
def run(n,t,i):
    a=argparse.Namespace(scan=n,tag=f"{t}-{n}-p{i}",version="K",warm=i,start=None)
    d=BASE/a.tag;d.mkdir(parents=True,exist_ok=False)
    start(a)
    e,q,files=check(n,t,i);assert d==e
    rec.seal(d,q,files);rec.verify(d,q)
    print("CHAIN_VALID",n,i,rec.sha(d/"verified.json"),flush=True)
def compare(n,t):
    sequence=[];pids=[];pins={};risks=[]
    for i in (0,1):
        d,q,files=check(n,t,i)
        z=rec.verify(d,q);assert set(z["files"])=={str(f.relative_to(d)) for f in files}
        pins[str(i)]=rec.sha(d/"verified.json");pids.append(rec.read(d/"identity.json")["process"])
        for mode in (("cold","warm1") if i else ("cold",)):
            x=d/mode
            r={item["stage"]:item["hash"] for item in rec.read(x/"probe-hashes.json")}
            u=rec.read(x/"field-receipt.json");b=u["field"]
            r.update(geometry=b["geometry"],structure=b["files"]["geometry.npz"],angles=b["files"]["angles.bin"],
                field=b["sha"],median=u["files"]["median.npz"],mesh=u["mesh"]["sha"])
            sequence.append(r);risks.append(rec.read(x/"risk.json"))
    assert pids[0]!=pids[1] and len(sequence)==3 and all(list(z)==list(sequence[0]) for z in sequence)
    d=BASE/t/f"scan{n}"
    q=dict(tag=t,pins=pins,scan=n,code=rec.sha(HERE))
    rec.put(d/"request.json",q)
    z=[dict(stage=key,distinct=len({r[key] for r in sequence}),first=sequence[0][key],second=sequence[1][key],resident=sequence[2][key]) for key in sequence[0]]
    rec.table(d/"stages.csv",z)
    diff=[r["stage"] for r in z if r["distinct"]!=1]
    original=rec.checked(BASE.parent/"46K10-chain/chain1"/f"scan{n}")
    rec.match(original/"verified.json",TRACEPINS[str(n)]);rec.verify(original)
    import csv
    with (original/"stages.csv").open() as f:old=list(csv.DictReader(f))
    assert all(v["stage"]==z0["stage"] and v["first"]==z0["first"] and z0["distinct"]==1 for v,z0 in zip(old[:34],z[:34]))
    same={key:all(v[key]==risks[0][key] for v in risks) for key in ("bank","series","final")}
    assert all(len(v["series"])==49 for v in risks)
    rec.seal(d,q,[d/"request.json",d/"stages.csv"],divergent=diff,same=same,
        err=max(t["relative"] for v in risks for t in v["checks"]))
    print("CHAIN_FINAL",n,rec.sha(d/"verified.json"),len(diff),diff[:3],flush=True)
TRACEPINS={"24":"de57aa942e057c48be66fb49f35b59b641bf52e80fc6ea8663a602ed444fd6a3","37":"12db2318127b36781af42ea628b8554ab6dcf777163f003946a2a0f4753c745e","40":"46ac1bc469127b786b8ce715458362537a6fb277b8dde862eaf633658b7d882e","106":"d2b0b7955c9f5e7ea59483c2e927fc88a1c6c11dc1268e1591b989f16a2d6d7f"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("scan",type=int,choices=SIX);p.add_argument("stage",type=int,choices=(0,1,2))
    a=p.parse_args();assert a.tag.isalnum() and a.scan in G.SPLIT[GPU]
    if a.stage==2:compare(a.scan,a.tag)
    else:run(a.scan,a.tag,a.stage)
