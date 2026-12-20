"""46K6 development crossover, isolated process. Reuse frozen R42's timing boundaries. Fit only native SH3."""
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
BASE=rec.checked(Path(os.environ['W46'])/'results/46K6-cross')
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
        obj.update(config=D.identity(),upstream=io.sha(Path(C.__file__)))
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
    save=False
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
        if a.trace:
            ctx.enter_context(capture())
        C.run(a)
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
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scan',type=int,choices=SIX);p.add_argument('tag')
    p.add_argument('--version',required=True,choices=('J','K'));p.add_argument('--trace',action='store_true')
    p.add_argument('--warm',type=int,choices=(0,3),required=True)
    p.add_argument('--start',type=float,required=True);start(p.parse_args())
