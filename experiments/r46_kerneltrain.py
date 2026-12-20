"""43G4 source side: fit directly to an independently renderable camera-difference file.
The held-camera images, validation masks, and old SH3 output are never opened here.
"""
from . import r46_degree as D,r46_kernel as W
from .r46_degree import K,C,R,sh,rec,la,opt,DEV,np,torch,Path,gc,argparse,patch
from .r46_kernel import Z
import os
def root(t):
    assert tuple(rec.DEV)==DEV and t.isalnum()
    return rec.checked(rec.base(46)/'results/43G-kernel'/t)
def signature(*more):
    return D.signature(__file__,W.__file__,Z.__file__,*more)
def request(n,t):
    assert n in DEV
    p,q=rec.parent(n,K.NATIVE)
    return dict(scan=n,tag=t,config=K.profile(),id=rec.sha(p/'complete.json'),parent=q['field']['sha'],
           method='unit-kernel',step=W.STEP,lam=W.LAMBDA,**signature())
def centers(S,x):
    c=torch.stack([m['cam'].raster_settings.campos for m in S[0][:3]])
    d=Z.directions(x,c)
    assert all(torch.equal(m['d'],d[:,i%3]) for i,m in enumerate(S[0]))
    return c
def refuse(*args,**kwargs):raise RuntimeError('dense coefficient path called during streamed training')
def fit(S,c0):
    with patch.object(sh,'design',refuse),patch.object(la,'prepare',refuse),patch.object(la,'recover',refuse),patch.object(Z,'choose',refuse),patch.object(Z,'decode',refuse):
        return W.solve(S,c0,C.op)
@torch.no_grad()
def run(n,t):
    p=root(t)/f'scan{n}';req=request(n,t)
    if (p/'verified.json').exists():rec.verify(p,req);return
    s=C.setup(n,K.NATIVE)
    assert len(s.c0)==1016064 and s.inputs['base_file']==req['parent']
    points={k:s.field[k] for k in sh.GEOMETRY}
    g=sh.geo_digest(points);assert g==s.inputs['geometry']
    center=centers(s.s,points['xyz'])
    rec.put(p/'request.json',req);rec.put(p/'front.json',s.inputs)
    m0=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    payload,h,y,diag=fit(s.s,s.c0)
    m1=torch.cuda.max_memory_allocated()
    t0=R.now()
    with rec.produce(p/'angles.bin') as file:stat=W.store(file,payload,center,g)
    t1=R.now()
    with rec.produce(p/'geometry.npz') as f:np.savez(f,**{k:sh.numpy(points[k]) for k in sh.GEOMETRY})
    t2=R.now()
    assert stat['size']==(p/'angles.bin').stat().st_size and stat['size']<len(s.c0)*48
    assert len(h)==6 and len(y)==36 and h[-1]['step']==24 and diag['step']==24
    data=dict(scan=n,geometry=g,centers=C.hash_tensor(center),geo_bytes=(p/'geometry.npz').stat().st_size,
         init=m0,peak=m1,extra=m1-m0,angular_write=t1-t0,geometry_write=t2-t1,
         obj=h[-1]['obj'],train=h[-1]['full'],std=h[-1]['std'],**stat,**diag)
    rec.table(p/'trace.csv',h);rec.table(p/'sources.csv',y);rec.table(p/'summary.csv',[data])
    files=[p/i for i in ('angles.bin','geometry.npz','request.json','front.json','trace.csv','sources.csv','summary.csv')]
    rec.seal(p,req,files,summary=data);rec.verify(p,req)
    print('KERNEL_FIT',n,stat['size'],round(data['train'],7),round(data['total'],3),flush=True)
def seal(t):
    pins={};rows=[]
    for n in DEV:
        d=root(t)/f'scan{n}';a=rec.verify(d,request(n,t));s=a['summary']
        assert s['step']==24 and s['scan']==n and not s['literal'] and s['flat']+s['rank1']+s['rank2']==1016064
        assert s['size']==(d/'angles.bin').stat().st_size
        pins[str(n)]=rec.sha(d/'verified.json');rows.append(s)
    p=root(t)/'sealed'
    req=dict(tag=t,config=K.profile(),pins=pins,**signature())
    rec.table(p/'fit.csv',rows);rec.seal(p,req,[p/'fit.csv'])
    rec.verify(p,req);print('KERNEL_LOCK',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    pl=argparse.ArgumentParser();pl.add_argument('action',choices=['test','fit','seal'])
    pl.add_argument('--scan',nargs='+',choices=DEV,type=int,default=list(DEV));pl.add_argument('--tag',default='basis1')
    a=pl.parse_args();assert __debug__ and tuple(DEV)==(24,37,40,106)
    if a.action=='test':
        assert Path(os.environ['TMPDIR']).resolve().is_relative_to(rec.ROOT)
        W.test()
        for n in DEV:print('SOURCE_ID',n,request(n,a.tag)['parent'][:12],flush=True)
    elif a.action=='seal':seal(a.tag)
    else:
        R.setup()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
