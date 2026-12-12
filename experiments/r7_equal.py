"""Control added physical area across three interventions with spatially paired subsampling.
No use of ground truth, scan masks, or held-out images.
"""
import argparse
from pathlib import Path
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import folder,NS,write_mesh,seal

ARMS=('rawadd','connected','noveto')
SEEDS=(401,409,419)
PITCH=.005
FRACTION=.8
def area(x,f):
    a,b,c=x[f].transpose((1,0,2))
    return .5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
def split(orig,p):
    import open3d as o
    m=o.io.read_triangle_mesh(p['path'])
    x=np.asarray(m.vertices);f=np.asarray(m.triangles)
    nx,nf=len(orig[0]),len(orig[1])
    assert np.array_equal(x[:nx],orig[0]) and np.array_equal(f[:nf],orig[1])
    assert f[nf:].min()>=nx
    return x[nx:].copy(),f[nf:].copy()-nx
def subset(x,f,pick):
    tri=f[pick]
    ids,rev=np.unique(tri.flatten(),return_inverse=True)
    return x[ids],rev.reshape(-1,3).astype('i4')
def select(parts,seed):
    zones=[];sizes=[];nseg=[]
    for v,t in parts:
        a=area(v,t)
        if (a<=0).any():raise ValueError('zero-area addition')
        zones.append(np.floor(v[t].mean(1)/PITCH).astype('i8'))
        sizes.append(a)
        nseg.append(len(a))
    boxes,ind=np.unique(np.vstack(zones),axis=0,return_inverse=True)
    ind=np.asarray(ind).ravel()
    rank=np.random.default_rng(seed).permutation(len(boxes))
    target=FRACTION*min(a.sum() for a in sizes)
    results=[];off=0
    for a in sizes:
        cell=ind[off:off+len(a)];off+=len(a)
        order=np.argsort(rank[cell],kind='stable')
        running=np.cumsum(a[order])
        stop=np.argmin(abs(running-target))+1
        pick=np.sort(order[:stop])
        err=float(abs(a[pick].sum()-target))
        assert err<=(a.max()+1e-12) and err/target<.001
        results.append((pick,dict(target_mm2=float(target*1e6),all_mm2=float(a.sum()*1e6),
                                  actual_mm2=float(a[pick].sum()*1e6),error_mm2=err*1e6,
                                  added_faces=len(pick),cells=len(np.unique(cell[pick])))))
    return results
def trial(n):
    import open3d as o
    root=folder('R7');key=f'scan{n}';dst=root/'7E'/key
    if (dst/'sealed.json').exists():raise FileExistsError(dst)
    old=root/'6F7D/frozen.json';prior=io.read(old)[key]
    for k in ['A0','clean',*ARMS]:
        p=prior[k];io.verified(Path(p['path']),p['sha'])
    bank={k:prior[k] for k in ('A0','clean')}
    parent=o.io.read_triangle_mesh(bank['clean']['path'])
    original=(np.asarray(parent.vertices),np.asarray(parent.triangles))
    parts=[split(original,prior[k]) for k in ARMS]
    log={}
    for seed in SEEDS:
        out=select(parts,seed)
        for (pick,rec),arm,p in zip(out,ARMS,parts):
            name=arm+str(seed)
            fn=dst/(name+'.npz');io.npz_atomic(fn,ids=pick)
            bank[name]=write_mesh(dst/(name+'.ply'),[original,subset(*p,pick)])
            log[name]=dict(**rec,subset_sha=io.sha(fn))
            print(n,name,'target actual err_mm2',*(round(rec[k],6) for k in ('target_mm2','actual_mm2','error_mm2')),flush=True)
    io.put(dst/'sealed.json',dict(scan=n,policy=dict(seeds=SEEDS,arms=ARMS,fraction=FRACTION,pitch=PITCH),
         code=io.sha(Path(__file__)),prior=io.sha(old),bank=bank,record=log))
def test():
    g=np.random.default_rng(1212)
    x=g.normal(size=(12000,3))*.1
    f=np.arange(len(x)).reshape(-1,3)
    parts=[(x,f),(x.copy(),f.copy()),(x,f[:3600])]
    a,b,c=select(parts,SEEDS[0])
    assert np.array_equal(a[0],b[0])
    for p,(i,r) in zip(parts,[a,b,c]):
        nx,nt=subset(*p,i)
        assert np.allclose(nx[nt],p[0][p[1][i]])
        assert abs(area(nx,nt).sum()*1e6-r['actual_mm2'])<1e-5
    print('PASS deterministic shared cells, triangle compaction, matched area')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['build','seal','check']);a.add_argument('--scan',type=int,choices=NS)
    p=a.parse_args()
    if p.mode=='check':test()
    if p.mode=='build':trial(p.scan)
    if p.mode=='seal':seal('7E')

