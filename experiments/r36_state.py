"""R36. Keep R34 parents read only. Hash each new stage, its inputs, and frozen outputs."""
from .r35_state import *
from .r32_paired import depth32
from .r33_adapt import query
from .r22_surfel import render,calibration,digest,form,fuse
from .r35_query import (depth_edge,depth_behind,take35,uvw35,cpu35,H,W)
from .r32_sources import camera
import numpy as np
from . import r34_photo as past
from .r34_atlas import restore,unpack
from .r7_sweep import scoped

def room36(n,tag):
    assert n in SPLIT and tag.startswith('36') and tag.replace('_','').isalnum()
    d=folder('R36')/tag/f'scan{n}'
    assert scoped(d)==d
    return d

def out36(n,tag):
    d=room36(n,tag)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d

def receipt36(n,tag):
    if not tag.startswith('36'):return past.receipt(n,tag)
    d=room36(n,tag);p=scoped(d/'sealed.json');q=io.read(p)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(p)

def sealed36(n,tag,name):
    d,q,_=receipt36(n,tag)
    return io.verified(scoped(d/name),q['files'][name])

def get36(n,tag,name):
    with np.load(sealed36(n,tag,name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f}

def freeze36(tags,ns):
    return {s:{str(n):receipt36(n,s)[2] for n in ns} for s in tags}

def saved36(n,tag,lock,arms):
    for s,z in lock.items():assert receipt36(n,s)[2]==z[str(n)]
    if not (room36(n,tag)/'sealed.json').exists():return False
    d,q,_=receipt36(n,tag)
    assert q['lock']==lock and q['arms']==arms
    for f,h in q['files'].items():io.verified(scoped(d/f),h)
    return True

def finish36(n,tag,d,files,code,start,**meta):
    assert d==room36(n,tag) and not (d/'sealed.json').exists()
    for glob in ['*.csv','ptx/*.ptx']:
        for p in d.glob(glob):files[str(p.relative_to(d))]=io.sha(scoped(p))
    q=dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),support=io.sha(Path(__file__)),
           seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),**meta)
    io.put(d/'sealed.json',q)
    print('DONE',n,tag,len(files),round(q['seconds'],1),round(q['peak']/2**30,2),flush=True)

def trunk36(ns):return '34WF' if ns==DEV else '34YF'
def base36(n,ns):
    src=trunk36(ns)
    entry=past.source(n,'34E')[0]
    w=past.get(n,entry,'full_std')
    assert bool(w['matched']) and len(w['K'])==3 and w['z'].shape==(3,H,W)
    M=restore(n,src,'Risk4')[1]
    assert receipt36(n,src)[1]['pixels']==receipt36(n,entry)[1]['pixels']
    X=M['parent']['base'][0]
    # Recover only the training depth charts, with full index-projection check.
    assert len(X)==3*H*W
    y,x=torch.meshgrid(torch.arange(H,device='cuda'),torch.arange(W,device='cuda'),indexing='ij')
    grid=torch.stack([x,y],-1).float().reshape(-1,2)
    a=[];worst=0.
    for k,e,pts0 in zip(w['K'],w['E'],X.chunk(3)):
        uv,z=uvw35(pts0,k,e);worst=max(worst,float((uv-grid).abs().max()))
        assert torch.isfinite(z).all() and z.min()>.20
        a.append(z.view(H,W))
    assert worst<.02,worst
    w=dict(w,z=cpu35(torch.stack(a)),ids=list(SOURCES))
    return w,M,worst

def cameras36(n,w):
    (K,E,_,hs),(h,b),_=past.original34(n,True)
    assert (h,b)==(1164,1552)
    assert hs==past.receipt(n,past.source(n,'34E')[0])[1]['pixels']
    raw,extr=camera(n,SOURCES)
    for a in [E,extr]:np.testing.assert_allclose(w['E'],a,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(np.diag([W/b,H/h,1.])@K,w['K'],rtol=1.e-6,atol=.0004)
    for tag,kh,hh,ww in [('chart',w['K'],H,W),('input',K,h,b),('sensor',raw,1200,1600)]:
        for v,k,e in zip(SOURCES,kh,w['E']):yield tag,v,k,e,hh,ww

def layer36(bank,rule):
    if rule=='Parent':return None
    key=bank['mode'][rule]
    return (*bank['layers'][key][:4],(bank['layers'][key][4]*bank['weight'][rule][:,None]).contiguous())

def compose36(G,L):
    if L is None or not len(L[0]):return G
    return fuse([G,L])
def read36(cam,G):
    o=render(cam,*G);return depth32(o)*1000.,o['rgb'],o['alpha']
def effect36(u,v):
    x,y,a=u;X,Y,A=v;dz=(x-X).abs();dc=(y-Y).abs();da=(a-A).abs()
    return dict(hit=int(((x>0)!=(X>0)).sum()),bits=int((dz>0).sum()),depth=int((dz>.01).sum()),
        dz=float(dz.max()),rgb=float(dc.max()),alpha=float(da.max()),mrgb=float(dc.mean()),ma=float(da.mean()),
        beyond=int(((da>.01)|(dc.amax(2)>.01)).sum()))
def savebank36(d,files,bank):
    payload={}
    for role,layer in bank['layers'].items():
        for j,v in enumerate(layer):payload[role+str(j)]=cpu35(v)
    for k,u in bank['weight'].items():payload['w_'+k]=cpu35(u)
    for k,u in bank['anno'].items():payload['diag_'+k]=cpu35(u)
    archive(d,files,'bank',**payload)
def readbank36(d,sha,mode):
    with np.load(io.verified(scoped(d/'bank.npz'),sha),allow_pickle=False) as a:
        return dict(layers={k:tuple(T(a[k+str(i)]) for i in range(5)) for k in sorted(set(mode.values()))},
          weight={k:T(a['w_'+k]) for k in mode},anno={k[5:]:torch.from_numpy(a[k]).cuda() for k in a.files if k.startswith('diag_')},mode=mode)
def identity36(bank):
    return {k:digest(layer36(bank,k)) for k in bank['mode']}
