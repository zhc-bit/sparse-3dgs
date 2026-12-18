"""R43B geometric invariance and source-only preflight.
The CPU group measures analytic equality on actual frozen fields. It never
loads a target image. The GPU group reopens both file formats independently.
"""
from pathlib import Path
import os,sys,json,math,argparse,csv,time
import numpy as np
import torch
from torch.nn.functional import normalize
from . import r43_points as sh,r43_record as rec,r34_points as old

def state(n,a):
    d,q=rec.parent(n,a)
    inputs=dict(field=q['field']['sha'],median=q['files']['median.npz'],rgb=q['inputs']['rgb'])
    for k,f in [('field','field.npz'),('median','median.npz')]:rec.match(d/f,inputs[k])
    with np.load(d/'median.npz',allow_pickle=False) as fp:
        K,E,Z=[fp[k] for k in ('K','E','z')]
    assert K.shape==(3,3,3) and E.shape==(3,4,4) and Z.shape==(3,504,672)
    return d,q,inputs,K,E,Z
def lowres(n,a,q):
    # In matched K only the source lattice RGB digest was stored. The corrected
    # camera calibration trial archived the same processed images. Read no
    # predictions from it and REQUIRE a byte-for-byte match to the original.
    if a=='Native':root=rec.locator(n,a)
    else:root=rec.base(42)/'results/42B/main/Corrected'/f'scan{n}/K'
    check=rec.read(root/'complete.json')
    assert check['name']==f'scan{n}' and check['inputs']['rgb']==q['inputs']['rgb']
    p=rec.match(root/'sensor.npz',check['files']['sensor.npz'])
    with np.load(p,allow_pickle=False) as f:rgb=f['rgb']
    import hashlib
    assert rgb.dtype==np.uint8 and rgb.shape==(3,504,672,3)
    assert hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()==q['inputs']['rgb']
    return rgb
def gettrip(n,a):
    from . import r41_triplet as k
    d,q=rec.parent(n,a)
    if a=='K':p=rec.match(Path(os.environ['R41'])/'handoff/inputs'/f'scan{n}.json',q['identity']['manifest'])
    else:p=rec.match(d/'triplet.json',q['files']['triplet.json'])
    name,trip,ident=k.read_inputs(p)
    assert name==f'scan{n}' and ident['aperture']==('matched' if a=='K' else 'rectified')
    return trip
def cpu_path(n,a):
    return rec.path('43B-analytic',n,a)
def cpu_receipt(n,a,h):
    return dict(scan=n,arm=a,inputs=h,seed=43601,**rec.metadata(__file__,old.__file__,sh.__file__))
def fixed_dirs(X,E):
    for i in range(3):
        for sign in (-1.,1.):
            d=X.new_zeros(1,3);d[:,i]=sign
            yield 'axis'+str(i)+('-' if sign<0 else '+'),d.expand_as(X)
    for i,e in enumerate(E):
        center=X.new_tensor(-e[:3,3]@e[:3,:3])
        yield 'source'+str(rec.INPUTS[i]),normalize(center[None]-X,dim=1)
    rng=torch.Generator(device=X.device).manual_seed(43601)
    for i in range(4):
        yield 'random'+str(i),normalize(torch.randn(X.shape,device=X.device,generator=rng,dtype=X.dtype),dim=1)

@torch.no_grad()
def cpu(n,a):
    t=time.monotonic()
    src,q,h,K,E,Z=state(n,a);request=cpu_receipt(n,a,h)
    d=cpu_path(n,a)
    if (d/'verified.json').exists():
        rec.verify(d,request);print('REUSE43',n,a,'analytic');return
    rec.put(d/'request.json',request)
    lowres(n,a,q)
    orig=old.read(src/'field.npz');p=sh.tensors(orig,'cpu')
    readback=sh.tensors(sh.read(src/'field.npz'),'cpu')
    assert all(torch.equal(p[k],readback[k]) for k in p)
    folded=sh.fold(readback)
    with rec.produce(d/'folded.npz') as f:meta=sh.encode(f,folded,True)
    after=sh.tensors(sh.read(d/'folded.npz',orig),'cpu')
    assert all(torch.equal(folded[k],after[k]) for k in after)
    rows=[]
    for key,u in fixed_dirs(p['xyz'],E):
        y=p['color']+(p['coeff']*(u-p['origin'])[:,:,None]).sum(1)
        x=sh.raw(readback,u);new=sh.raw(after,u)
        same=torch.equal(y,x);assert same
        delta=(new-y).abs()
        row=dict(scan=n,arm=a,direction=key,points=len(u),centered_equal=same,
             raw_max=float(delta.max()),raw_mean=float(delta.double().mean()),
             clamped_max=float((y.clamp(0.,1.)-new.clamp(0.,1.)).abs().max()))
        assert max(row['raw_max'],row['clamped_max'])<=1.e-5
        rows.append(row)
    assert len(rows)==13
    rec.table(d/'direction.csv',rows)
    dt=time.monotonic()-t
    rec.seal(d,request,[d/s for s in ('request.json','folded.npz','direction.csv')],meta=meta,seconds=dt)
    rec.verify(d,request)
    print('ANALYTIC43',n,a,len(p['xyz']),len(rows),max(r['raw_max'] for r in rows),
        max(r['clamped_max'] for r in rows),round(dt,3),flush=True)

@torch.no_grad()
def gpu(n,a):
    from .r32_motion import precise
    from .r34_fov import msha
    import cv2
    precise();cv2.setNumThreads(1);torch.cuda.reset_peak_memory_stats()
    t=time.monotonic();src,q,h,K,E,Z=state(n,a)
    analytic=cpu_path(n,a);rec.verify(analytic,cpu_receipt(n,a,h))
    ident=dict(scan=n,arm=a,input=h,conversion=rec.sha(analytic/'verified.json'),
               **rec.metadata(__file__,old.__file__,sh.__file__))
    d=rec.path('43B-render',n,a)
    if (d/'verified.json').exists():
        rec.verify(d,ident);print('REUSE43',n,a,'render');return
    rec.put(d/'request.json',ident)
    hc,ee,ims,hs=gettrip(n,a)
    assert np.array_equal(E,ee)
    f=src/'field.npz';base=old.cuda(old.read(f))
    centered=sh.tensors(sh.read(f));folded=sh.tensors(sh.read(analytic/'folded.npz',f))
    rows=[]
    for size,ck,hw in [('std',K,(504,672)),('full',hc,ims[0].shape[:2])]:
        for j,(k,e) in enumerate(zip(ck,E)):
            b=old.rays(base,k,e,*hw)
            if size=='std':np.testing.assert_array_equal(sh.numpy(b['z']),Z[j])
            for arm,obj in [('centered',centered),('folded',folded)]:
                r=sh.rays(obj,k,e,*hw)
                for v in ['z','alpha']:assert torch.equal(b[v],r[v]),(n,a,j,v)
                assert torch.equal(b['z']>.01,r['z']>.01)
                dif=(r['rgb']-b['rgb']).abs()
                peak=float(dif.max());assert peak<=1.e-5,(n,a,j,arm,peak)
                if arm=='centered':assert torch.equal(r['rgb'],b['rgb'])
                rows.append(dict(scan=n,arm=a,representation=arm,source=rec.INPUTS[j],size=size,maximum=peak,
                    mean=float(dif.double().mean()),rgb=msha(r['rgb']),reference=msha(b['rgb']),
                    z=msha(r['z']),alpha=msha(r['alpha']),hits=int((r['z']>.01).sum())))
    assert len(rows)==12
    rec.table(d/'sources.csv',rows)
    rec.seal(d,ident,[d/'request.json',d/'sources.csv'],seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,ident)
    print('EQUIVALENT43',n,a,len(rows),max(r['maximum'] for r in rows),torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu','gpu'])
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,default=list(rec.DEV))
    p.add_argument('--arms',nargs='+',choices=['K','Native'],default=['K'])
    a=p.parse_args();torch.set_num_threads(2)
    for n in a.scan:
        for arm in a.arms:(cpu if a.mode=='cpu' else gpu)(n,arm)
