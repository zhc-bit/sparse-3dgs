"""46K5 compact fresh-process timer. Reuse frozen R42's timing boundaries. Fit only native SH3."""
import time,os,sys,argparse,gc,subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from . import r42_clock as C,r46_rowengine as D,r42_camera as cal
from .r42_clock import k,native,io,torch
from .r46_singlesh import rec
SIX=(55,63,65,69,83,97)
HERE=Path(__file__).resolve()
BASE=rec.checked(Path(os.environ['W46'])/'results/46K5-rebuild')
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
    value.update(method='K-Native-SH3-Direct-Rows',profile=D.identity(),geometry=q['field']['geometry'],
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
    save=LOG.name.endswith('-c1') and d.name=='cold'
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
    global LOG
    LOG=rec.checked(BASE/a.tag)
    assert a.tag.replace('-','').isalnum() and LOG.parent==BASE and LOG.is_dir()
    assert not any(LOG.glob('warm*')) and not (LOG/'cold').exists()
    assert GPU==('0' if a.scan in (55,65,83) else '1') and torch.cuda.get_device_name().startswith('NVIDIA A100')
    a.arm='Native';a.front=False
    with ExitStack() as ctx:
        for mod in (C,cal,native):
            ctx.enter_context(patch.object(mod,'DEV',SIX))
        for attr,what in (('LAB',BASE),('SCRIPT',HERE),('ktime',measured),('stamp',record)):
            ctx.enter_context(patch.object(C,attr,what))
        C.run(a)
    rec.put(LOG/'identity.json',verify())
def unit():
    from . import r46_default as contract,r46_kmonitor as watch
    import tempfile,inspect
    assert GPU=='' and not torch.cuda.is_available()
    prof=contract.profile();q=D.identity()
    assert q['traj']==prof['colour_steps'] and prof['sh_degree']==q['sh_degree']==3
    assert q['sources']==prof['dtu']['views'] and q['native']==prof['dtu']['resolution']
    assert tuple(watch.SIX)==tuple(contract.SIX)==tuple(SIX)
    assert watch.code()['r46_rowengine']==q['solver']
    old=k.solve39;view=k.export
    with D.trajectory(None),D.points():
        assert len(inspect.signature(k.solve39).parameters)==8 and k.export is D.grid
        try:D.sh.design(None,3)
        except AssertionError as e:assert 'Dense SH3' in str(e)
        else:raise AssertionError('no dense guard')
    assert k.solve39 is old and k.export is view
    n=77;arr=lambda *s:torch.ones(n,*s)
    a=dict(xyz=arr(3),quat=arr(4)*.5,scale=arr(2),axis=arr(2)*.7,reference=arr())
    code=torch.tensor(([0,3,5,6,7]*16)[:n],dtype=torch.uint8)
    b=dict(code=code,dc=arr(3)*.3,coef=arr(2,3)*.4)
    BASE.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BASE,prefix='unit-') as d:
        path=Path(d);src=torch.eye(3)
        with D.strict():
            r=D.package(path,a,b,src);v,c=D.arrays(path,r['sha'])
            prm=D.U.stream(path/'angles.bin',n,r['geometry'],device='cpu')
            assert D.replay(D.NS(params=prm),b,src)
            assert all(torch.equal(torch.from_numpy(v[k]),x) for k,x in a.items())
            assert c['count']==n and c['degree']==3 and c['stat']['literal']==0
            assert sum((path/k).stat().st_size for k in D.PRODUCT)==r['nbytes']
            wrong=dict(b,dc=b['dc']+.01)
            try:D.replay(D.NS(params=prm),wrong,src)
            except AssertionError:pass
            else:raise AssertionError('mutant passed')
    D.U.load();D.Rows.load()
    print('K_COMPACT_CHECK',q['solver'],len(watch.code()),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unit();sys.exit(0)
    p=argparse.ArgumentParser();p.add_argument('scan',type=int,choices=SIX);p.add_argument('tag')
    p.add_argument('--warm',type=int,choices=(0,3),required=True)
    p.add_argument('--start',type=float,required=True);start(p.parse_args())
