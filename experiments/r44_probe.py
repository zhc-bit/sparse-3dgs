"""Source-calibrated support partition and physical ray identities.
Positions and axial depths are in metres, K acts on integer pixel centres.
There is no evaluation camera or ground-truth reader in this module.
"""
from dataclasses import dataclass
import math
import numpy as np
from . import r44_layer as L
VIEW=(22,25,28)
NAMES=('outside','border','missing','free','surface','behind','uncertain')
OUT,BORDER,MISS,FREE,SAME,BEHIND,GRAY=range(len(NAMES))
@dataclass(frozen=True)
class View:
    key:str
    k:np.ndarray
    e:np.ndarray
    height:int
    width:int
    role:str
    source:int

def check_cam(k,e):
    assert k.shape==(3,3) and e.shape==(4,4)
    assert np.isfinite(k).all() and np.isfinite(e).all()
    assert np.max(np.abs(k[2]-[0,0,1]))<1.e-7 and min(k[0,0],k[1,1])>0.
    R=e[:3,:3]
    assert np.max(np.abs(e[3]-[0,0,0,1]))<1.e-7
    assert abs(np.linalg.det(R)-1)<1.e-5 and np.max(np.abs(R@R.T-np.eye(3)))<1.e-5
def center(e):return -e[:3,3].astype(float)@e[:3,:3].astype(float)
def unit(v):return v/np.linalg.norm(v)
def resize(k,s):
    assert np.isfinite(s) and s>0.
    return np.array([[s,0,(s-1)*.5],[0,s,(s-1)*.5],[0,0,1.]])@k
def actual(work,matched,sensor,extrinsics):
    for group in (work,matched,sensor):assert group.shape==(3,3,3)
    for tag,bank,h,w in [('sensor',sensor,1200,1600),('matched',matched,1164,1552),
                          ('work',work,504,672),('half',np.stack([resize(k,.5) for k in work]),252,336)]:
        for v,k,e in zip(VIEW,bank,extrinsics):
            check_cam(k,e)
            yield View(f'{tag}-{v}',k,e,h,w,'source',v)

def virtual(work,E,Z):
    assert len(work)==len(E)==len(Z)==3
    C=np.stack([center(e) for e in E])
    distance=np.linalg.norm(C[:,None]-C[None],axis=2).max()
    assert distance>1.e-6
    for i,(k,e,c,z) in enumerate(zip(work,E,C,Z)):
        check_cam(k,e);R=e[:3,:3].astype(float)
        focus=np.median(z)
        assert np.isfinite(focus) and focus>.01
        target=c+R[2]*focus
        for t,rate in enumerate((.25,.6,1.)):
            for j in range(8):
                a=j*np.pi/4
                pos=c+rate*distance*(R[0]*np.cos(a)+R[1]*np.sin(a))
                f=unit(target-pos);x=unit(np.cross(R[1],f));y=np.cross(f,x)
                ext=e.astype(float).copy();ext[:3,:3]=np.stack([x,y,f]);ext[:3,3]=-ext[:3,:3]@pos
                assert np.linalg.norm(ext[:3,:3]@target+ext[:3,3]-[0,0,np.linalg.norm(target-pos)])<1.e-6
                check_cam(k,ext)
                yield View(f'virtual-{VIEW[i]}-{t}-{j}',k,ext,504,672,'near' if t==0 else 'vote',VIEW[i])

def project(P,k,e):
    R=e[:3,:3].astype('f8');x=P.astype('f8')@R.T+e[:3,3]
    z=x[:,2]
    p=x@k.astype('f8').T
    uv=p[:,:2]/np.where(z[:,None]>.01,z[:,None],1.)
    return uv,z
def unproject(uv,z,k,e):
    d=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(k.astype(float)).T
    return (z[:,None]*d-e[:3,3])@e[:3,:3]

def reliable(render,ref):
    z,alpha,y=render['z'],render['alpha'],render['rgb']
    assert ref.shape==y.shape==(*z.shape,3) and alpha.shape==z.shape
    assert ref.dtype==np.uint8 and all(np.isfinite(x).all() for x in (z,y,alpha))
    assert np.all((z>.01)==((z>.01)&(alpha>=.5)))
    loss=np.sqrt(((y.astype(float)*255-ref.astype(float))**2).mean(-1))
    hood=np.lib.stride_tricks.sliding_window_view(z,(3,3))
    lo=hood.min((-2,-1));hi=hood.max((-2,-1))
    smooth=np.zeros(z.shape,bool);smooth[1:-1,1:-1]=(lo>.01)&(hi-lo<=.006)
    good=smooth&(alpha>=.85)&(loss<=20)
    return good,smooth,loss

def assess(P,k,e,render,ref):
    check_cam(k,e);valid,local,loss=reliable(render,ref)
    z=render['z'];h,w=z.shape
    uv,D=project(P,k,e)
    yx=np.floor(uv+.5).astype('i8');u,v=yx.T
    inside=(D>.01)&(u>=0)&(u<w)&(v>=0)&(v<h)
    core=inside&(u>=1)&(u<w-1)&(v>=1)&(v<h-1)
    u=u.clip(0,w-1);v=v.clip(0,h-1)
    Z=z[v,u];delta=D-Z
    seen=core&(Z>.01)&(render['alpha'][v,u]>=.5)
    state=np.full(len(P),OUT,'i1');state[inside]=BORDER;state[core]=MISS;state[seen]=GRAY
    state[seen&(delta<-.005)]=FREE
    state[seen&(abs(delta)<=.003)]=SAME
    state[seen&(delta>=.005)]=BEHIND
    locked=(state==SAME)&valid[v,u]
    solid=(state==BEHIND)&valid[v,u]
    return dict(kind=state,stable=locked,occluded=solid,flat=(state==SAME)&local[v,u],
        residual=np.where(state==SAME,loss[v,u]/255.,0.).astype('f4'),
        deficit=np.where(state==SAME,1-render['alpha'][v,u],0.).astype('f4'),
        dz=np.where(seen,delta,0.).astype('f4'))

def summarize(views,active):
    assert len(views)==3 and active.dtype==bool
    a={k:np.stack([v[k] for v in views]) for k in views[0]}
    state=a['kind'];assert state.shape==(3,len(active))
    ct=(state==SAME).sum(0);sure=a['stable'].sum(0)
    conflict=(state==FREE).any(0)
    stable=(sure>=2)&~conflict
    hidden=a['occluded'].all(0)
    weak=(ct>0)&~conflict&~stable
    eligible=weak&active
    unknown=~(stable|conflict|weak|hidden)
    classes=[stable,conflict,weak,hidden,unknown]
    assert np.all(sum(x.astype('i1') for x in classes)==1) and not (eligible&stable).any()
    assert np.all(sure<=ct)
    a.update(active=active,stable2=stable,stable3=(sure==3),hidden=hidden,weak=weak,conflict=conflict,
        unknown=unknown,eligible=eligible,seen=ct.astype('i1'),tangent=eligible&(a['flat'].sum(0)>=1))
    return a
def physical(render,s):
    ids=render['id'];assert ids.shape==render['z'].shape
    assert ids.dtype.kind in 'iu'
    positive=ids>=0
    assert ids.min()>=-1 and ids.max()<len(s.ids['uid'])
    assert np.array_equal(positive,(render['z']>.01)&(render['alpha']>=.5))
    p=np.full_like(ids,-1,dtype='i8')
    p[positive]=s.ids['uid'][ids[positive]]
    return p

def compare(base,other,s,u,stable,full):
    a=physical(base,s);b=physical(other,u)
    assert stable.shape==s.ids['uid'].shape and stable.dtype==bool
    hit=base['id']>=0;mask=np.zeros_like(hit);mask[hit]=stable[base['id'][hit]]
    if not mask.any():raise ValueError('no stable reference rays')
    protected=L.certify(base,other,a,b,mask)
    all_rays=L.certify(base,other)
    all_rays.update(identity_changes=int(np.sum(a!=b)),lost=int(np.sum((a>=0)&(b<0))),
                    gained=int(np.sum((a<0)&(b>=0))),swaps=int(np.sum((a>=0)&(b>=0)&(a!=b))))
    ok=protected['passed'] and (not full or all_rays['passed'])
    return dict(stable=protected,whole=all_rays,passed=ok,full=bool(full))
