"""46K16. Cold and repeated full three-view reconstructions. K5 native, reproducible R and Z.
Each process solves one case. Record references only after checking the corresponding products."""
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
BASE=rec.checked(Path(os.environ['W46'])/'results/46K16-time')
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
    assert a.arm=='Native' and not a.trace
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
    value.update(method='K-Native-SH3-Direct-Rows-'+a.version,profile=D.identity(),geometry=q['field']['geometry'],
        base_complete=io.sha(target/'complete.json'),model_bytes=sum((target/k).stat().st_size for k in D.PRODUCT),
        mesh_bytes=(target/'surface.ply').stat().st_size,source=q['inputs'],degree=3,steps=24)
    return value
def record(d,name,obj):
    if name=='request':
        obj.update(reduction=VERSION,vjp=SIGN,config=D.identity(),upstream=io.sha(Path(C.__file__)))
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
    save=VERSION=='K' and LOG.name.endswith('-c1') and d.name=='cold'
    prior={}
    if VERSION in ('R','Z'):
        from . import r46_pairlock as ref
        pin="f296bb72300338de2dcdb83c67d2dd9960682eb8fd13fa8ba77d8ef705acfb21"
        arm=ref.locked("time1",pin)[str(n)]["R"]
        assert arm["scan"]==n and arm["gpu"]==GPU and r["input"]==arm["source"]
        names0=[*D.PRODUCT,'median.npz','surface.ply']
        proof={k:arm["files"][k]["sha"] for k in names0}
        for f in names0:ref.artifact(n,"R",arm,f)
        new={k:rec.sha(src/k) for k in names0}
        prior=dict(pin=pin,tag=arm["tag"],geometry=arm["geometry"],reference=proof,current=new)
        equal=(o["geometry"]==arm["geometry"] and proof==new)
        if not equal:
            preserve=d/"mismatch"
            preserve.mkdir()
            for k in names0:os.link(src/k,preserve/k)
            rec.put(preserve/"inspection.json",prior)
            raise ValueError("R or Z differs from the original reproducible model")
        assert o["model"]==proof["field.json"] and o["mesh"]==proof["surface.ply"]
        assert all(meta["files"][f]==new[f] for f in names0)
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
    STAMP(d,'retained',dict(measurement=rec.sha(d/'verified.json'),products=info,all=save,prior=prior,
                end=end,post=time.monotonic(),folder=out.name))
def start(a):
    global LOG,D,VERSION,SIGN
    assert a.version in ('K','R','Z')
    D=K5;VERSION=a.version;SIGN=''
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
        if a.version in ("R","Z"):
            from . import r46_riskfixed as Risk,r46_exactvjp as F,r46_gradrepeat as P
            from . import r46_warp as W
            lib,SIGN=W.lib(a.version)
            old=k.movement
            def move(*args,**kw):
                with P.linear() as up,F.active(lib) as v:state=old(*args,**kw)
                assert len(v)==180 and len(up)==360
                return state
            ctx.enter_context(patch.object(k,"movement",move))
            ctx.enter_context(Risk.activate(trace=False))
        C.run(a)
    rec.put(LOG/'identity.json',verify())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scan',type=int,choices=SIX);p.add_argument('tag')
    p.add_argument('--version',required=True,choices=('K','R','Z'));p.add_argument('--trace',action='store_true')
    p.add_argument('--warm',type=int,choices=(1,),required=True)
    p.add_argument('--start',type=float,required=True);start(p.parse_args())
