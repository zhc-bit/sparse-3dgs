"""46K12 cross-device verification including checked extinction. Reuse frozen R42's timing boundaries. Fit only native SH3."""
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
BASE=rec.checked(Path(os.environ['W46'])/'results/46K12-swap')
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
    assert GPU==('1' if a.scan in (24,40) else '0') and torch.cuda.get_device_name().startswith('NVIDIA A100')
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
    req=dict(scan=n,stage=i,tag=t,device=GPU,physical=cards(),code=rec.sha(HERE),parent=PINS[str(n)])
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
PRIOR={"24":"3432cd379314d99926296ffb393ee4559201c4adf53e3896a7bb637ddc01c8e6","37":"15869d52dcccc9b41af06ecc502339e2465d4a5f3aadc39175de261a5b5282fc","40":"6154eadfbee7eda2fe28ba9732fef4c53c75e68898321c267c84736c8861ef3d","106":"cb6fb1a46a1d69a1a7ac3d4db0af56431dcf36d1107e6187b46fc6a8e8c2007c"}
def cards():
    s=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,pci.bus_id","--format=csv,noheader"],text=True)
    tab={t.split(",")[0].strip():t for t in s.strip().splitlines()}
    assert len(tab)==2 and set(tab)=={"0","1"} and all("A100" in x for x in tab.values())
    assert len({r.split(",")[1] for r in tab.values()})==2
    return tab
def compare(n,t):
    orig=BASE.parent/"46K11-chain";reader=orig/"chain1"/f"scan{n}"
    rec.match(reader/"verified.json",PRIOR[str(n)]);v=rec.verify(reader)
    assert not v["divergent"] and all(v["same"].values())
    source=orig/f"chain1-{n}-p0";rec.match(source/"verified.json",v["request"]["pins"]["0"])
    ver=rec.verify(source)
    assert ver["request"]["device"]!=GPU and ver["request"]["device"] in cards()
    risk=rec.read(source/"cold"/"risk.json")
    import csv
    with (reader/"stages.csv").open() as f:old=list(csv.DictReader(f))
    d,q,files=check(n,t,1)
    z=rec.verify(d,q);assert set(z["files"])=={str(f.relative_to(d)) for f in files}
    seq=[];risks=[]
    for mode in ("cold","warm1"):
        x=d/mode
        r={item["stage"]:item["hash"] for item in rec.read(x/"probe-hashes.json")}
        u=rec.read(x/"field-receipt.json");b=u["field"]
        r.update(geometry=b["geometry"],structure=b["files"]["geometry.npz"],angles=b["files"]["angles.bin"],
                 field=b["sha"],median=u["files"]["median.npz"],mesh=u["mesh"]["sha"])
        assert len(r)==41 and list(r)==[o["stage"] for o in old]
        seq.append(r);risks.append(rec.read(x/"risk.json"))
    rows=[]
    for e in old:
        key=e["stage"];a=e["first"];b=seq[0][key];c=seq[1][key]
        rows.append(dict(stage=key,distinct=len({a,b,c}),original=a,cold=b,resident=c))
    out=BASE/t/f"scan{n}"
    req=dict(tag=t,pin=rec.sha(d/"verified.json"),source=PRIOR[str(n)],device=GPU,original=ver["request"]["device"],physical=cards(),scan=n,code=rec.sha(HERE))
    rec.put(out/"request.json",req);rec.table(out/"stages.csv",rows)
    diff=[r["stage"] for r in rows if r["distinct"]!=1]
    same={k:risk[k]==risks[0][k]==risks[1][k] for k in ("bank","series","final")}
    rec.seal(out,req,[out/"request.json",out/"stages.csv"],divergent=diff,same=same,
         err=max(t["relative"] for u in risks for t in u["checks"]))
    print("SWAP_FINAL",n,rec.sha(out/"verified.json"),len(diff),int(all(same.values())),diff[:2],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("scan",type=int,choices=SIX)
    q=p.parse_args();assert q.tag.isalnum() and q.scan in G.SPLIT[str(1-int(GPU))]
    cards();run(q.scan,q.tag,1);compare(q.scan,q.tag)
