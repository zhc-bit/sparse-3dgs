"""11B. Independent tests for offsets and triangulation on three source charts."""
from pathlib import Path
import argparse,time
import torch
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,scoped,points,reproject,write_mesh,grid_mesh
from .r7_sweep import project,cross_model,sample
from .r9_photo import inputs
from .r10_mesh import parent10
from .r10_ring import prior10
from .r10_joint import post

def parent11(n):
    b=parent10(n)
    b.update(prior10(n,'10B2',['allcombined']))
    b.update(prior10(n,'10C2',['cross_flat','seam_all']))
    return b
def seal(stage):
    assert stage.isalnum()
    r=folder('R11');dest=r/('6F'+stage)/'frozen.json'
    if dest.exists():raise FileExistsError(dest)
    pool={}
    for n in NS:
        k=f'scan{n}';d=r/stage/k;z=io.read(d/'sealed.json')
        assert n==z['scan']
        for name,w in parent11(n).items():assert w['sha']==z['bank'][name]['sha']
        for q in z['bank'].values():io.verified(scoped(q['path']),q['sha'])
        if pool:assert set(next(iter(pool.values())))==set(z['bank'])
        pool[k]=z['bank']
        ctl=r/'controls'/k/'registered.json';prior=folder('R6')/'controls'/k/'registered.json'
        if not ctl.exists():io.put(ctl,io.read(prior))
        assert io.read(ctl)==io.read(prior)
    io.put(dest,pool)
    print('SEALED',stage,io.sha(dest),sorted(pool[k]),flush=True)


def blocks(v,z,base):
    x,f=base
    uv,depth,valid=reproject(v,x)
    assert valid.all()
    i,j=uv.T
    assert np.allclose(depth,v['direct'][j,i],atol=1e-6)
    assert np.all(z[j,i]>0)
    return points(v,z).reshape(*z.shape,3)[j,i],f

@torch.no_grad()
def average(c,others):
    D=c['direct'];num=torch.zeros_like(D);den=torch.ones_like(D)
    for v in others:
        a,b=cross_model(c,v);x,y,h=project((a,b),D)
        val=sample(v['direct'],x,y,'nearest')
        r=(val-h)/a[...,2].clamp_min(.1)
        ok=(D>.01)&(val>.01)&(h>.01)&(a[...,2]>.1)&(r.abs()<=.005)
        num+=torch.where(ok,r,0.);den+=ok.float()
    return (D+(num/den).clamp(-.003,.003)).cpu().numpy()
def prepare(n):
    M,V=inputs(n)
    path=folder('R9')/'9B2'/f'scan{n}'
    reg=io.read(path/'sealed.json')
    for j,v in M.items():
        D=v['direct']
        v['vote']=average(V[j],[V[k] for k in IDS if k!=j])
        f=v['fuse']
        v['other']=np.where((D>0)&(f>0)&(abs(D-f)<=.005),.5*(D+f),D)
        for a,z in [('near',-.001),('far',.001),('far2',.002)]:v[a]=np.where(D>0,D+z,D)
        with np.load(io.verified(path/f'v{j}.npz',reg['files'][str(j)])) as q:
            for a in ['refined','joint']:
                v[a]=np.where(D>0,D+np.clip(q[a]-D,-.003,.003),D)
    return list(M.values())
def build(n):
    t=time.monotonic();d=folder('R11')/'11B'/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=parent11(n);V=prepare(n)
    base=[grid_mesh(v,v['direct']) for v in V]
    assert sum(len(f) for x,f in base)==b['direct']['faces']
    assert sum(len(x) for x,f in base)==b['direct']['vertices']
    tail=post(b['cross_flat'],b['direct'])
    stats={}
    for name in ['near','far','far2','vote','other','refined','joint']:
        moved=[blocks(v,v[name],o) for v,o in zip(V,base)]
        stats[name]=[int((abs(v[name]-v['direct'])>1.e-5).sum()) for v in V]
        for mode in (['fixed','rebuilt'] if name in ['vote','other','refined','joint'] else ['fixed']):
            src=moved if mode=='fixed' else [grid_mesh(v,v[name]) for v in V]
            label=('f_' if mode=='fixed' else 'r_')+name
            b[label]=write_mesh(d/(label+'.ply'),src)
            if mode=='fixed':assert b[label]['faces']==b['direct']['faces']
            if name in ['vote','refined','joint','other']:
                b['x'+label]=write_mesh(d/('x'+label+'.ply'),src+[tail])
            print(n,label,b[label]['faces'],stats[name],flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=b,changes=stats,code=io.sha(Path(__file__)),
         seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name()))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['build','seal'])
    a.add_argument('--scan',choices=NS,type=int);a.add_argument('--stage',default='11B')
    p=a.parse_args()
    if p.mode=='build':build(p.scan)
    else:seal(p.stage)

