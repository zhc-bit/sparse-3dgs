"""8D2: input-only virtual surfel candidates, exchangeable route budget.
Scores use only frozen Gaussians and 3 real cameras. No held-out camera or GT read.
"""
from pathlib import Path
from itertools import combinations
import argparse,time,os,sys
import numpy as np
from scipy.ndimage import binary_dilation, minimum_filter
from .r8_blocks import sensors,hits
from .r8_chart import chart,parent8
from .r8_recheck import tri,cast,broken
from .r7_mesh import folder,points,NS,IDS,grid_mesh,write_mesh
from . import real_anchor_surface as io

KEYS=tuple('s%d%d'%(j,i) for j in range(2) for i in range(1,5))
def load(n):
    d=folder('R8')/'virtual'/f'scan{n}';rec=io.read(d/'sealed.json')
    assert rec['scan']==n and rec['identity']==io.read(folder('R8')/'native'/f'scan{n}/sealed.json')['identity']
    q={}
    for k in KEYS:
        def get(size):
            f=d/(k+'_'+str(size)+'.npz')
            with np.load(io.verified(f,rec['outputs'][f.name]['file'])) as a:
                return {j:a[j] for j in a.files}
        lo,v,hi=(get(size) for size in [256,512,1024])
        g=v['g']
        good=(g>0)&(v['alpha']>=.9)&(abs(g-lo['g'].repeat(2,0).repeat(2,1))<=.005)
        h=hi['g'].reshape(512,2,512,2)
        good&=(np.abs(h-g[:,None,:,None])<=.005).sum(axis=(1,3))>=3
        v.update(stable=good,coarse=lo)
        q[k]=v
    return q
def protect(n,q):
    # High-density GPU reprojection into all input charts. Require no free-space violation.
    import torch
    raw={c:chart(n,c,512) for c in IDS}
    dev='cuda'
    def t(z):return torch.as_tensor(z,device=dev,dtype=torch.float64)
    real=[]
    for c,v in raw.items():
        z=np.where(v['strong']|(v['alpha']>=.9),v['fuse'],0.)
        real.append((t(v['K']),t(v['w2c']),t(z)))
    for k,v in q.items():
        x=t(points(v,v['g']))
        supported=torch.zeros(len(x),dtype=torch.int16,device=dev)
        free=torch.zeros(len(x),dtype=torch.bool,device=dev)
        for K,E,z in real:
            s=x@E[:3,:3].T+E[:3,3];p=s@K.T
            uv=torch.round(p[:,:2]/torch.clamp(p[:,2:],min=1.e-8)).long()
            good=(uv>=0).all(1)&(uv<512).all(1)&(s[:,2]>.01)
            uv=uv.clamp(0,511);depth=z[uv[:,1],uv[:,0]]
            ok=good&(depth>0)
            free|=ok&(depth-s[:,2]>.020)
            supported+=(ok&((depth-s[:,2]).abs()<=.005)).short()
        v['clear']=~free.cpu().numpy().reshape(512,512)
        v['support']=supported.cpu().numpy().reshape(512,512)
def rays(v):
    uv=np.indices(v['g'].shape)[::-1].reshape(2,-1).T
    return io.raw_rays(v,uv)
def compact(x,f):
    use=np.zeros(len(x),bool);use[f]=True
    return x[use],(np.cumsum(use,dtype='i4')-1)[f]
def scene(x,f):
    import open3d as o
    S=o.t.geometry.RaycastingScene(nthreads=2)
    S.add_triangles(o.core.Tensor(np.ascontiguousarray(x,'f4')),o.core.Tensor(np.ascontiguousarray(f,'u4')))
    return S
def make(n,k,v,S,R,T,L,rz,probe):
    z=v['g'];safe=v['stable']&v['clear']
    old=cast(S,rays(v))[0].reshape(z.shape)
    delta=z*1000.-old
    need=safe&(~np.isfinite(old)|(abs(delta)>5.))
    kept=safe&binary_dilation(need,iterations=1)
    X,F=grid_mesh(v,np.where(kept,z,0.))
    # Verify candidate ray contacts at the input pixels themselves, not only vertices.
    initial=len(F)
    for _ in range(4):
        if not len(F):break
        Q=scene(X,F)
        dz,id0=cast(Q,R)
        violate=(L>0)&(dz<T-20.)
        violate|=(L>0)&(np.abs(T-rz)<=5.)&(dz<T-5.)
        if not violate.any():break
        bad=np.zeros(len(F),bool);bad[id0[violate]]=True
        X,F=compact(X,F[~bad])
        del Q
    if len(F):
        cand=cast(scene(X,F),probe)[0]
    else:cand=np.full(len(probe),np.nan)
    info=dict(scan=n,camera=k,stable=int(v['stable'].sum()),safe=int(safe.sum()),need=int(need.sum()),
      faces=len(F),rejected=initial-len(F),supported=int((need&(v['support']>0)).sum()),
      in_front=int((need&(delta<-5)).sum()),behind=int((need&(delta>5)).sum()))
    print(k,info['need'],initial,len(F),info['supported'],flush=True)
    return (X,F),np.where(np.isfinite(cand),cand,np.inf),info

def prepare(n,S,N,realz,realid,R,T,L,probe,ref,strong):
    key=f'scan{n}'
    _,raw,_=io.load_input(folder('R6')/'6A'/key/'local/staging'/key/'derived-r3',n)
    locks=io.triangulated_votes(S,raw,N,2)[2]
    agree=(L>0)&(np.abs(realz-T)<=5.)
    locks[realid[agree]]=True
    ri,fi,z=hits(S,R)
    last=np.r_[np.flatnonzero(np.diff(ri)),len(ri)-1]
    locks[fi[last]]=True
    del ri,fi,z,last
    old,fo=cast(S,probe)
    locks[fo[strong&(np.abs(old-ref)<=5.)]]=True
    near=strong&(old<ref-20.)
    far=strong&(old>ref+20.)
    blank=~np.isfinite(old)
    q=np.flatnonzero(near)
    ii,face,z=hits(S,probe[q])
    rid=q[ii]
    block=z<ref[rid]-5.
    f=face[block];r=rid[block]
    count=np.bincount(r,minlength=len(probe))
    ban=np.bincount(r,weights=locks[f],minlength=len(probe))
    possible=near&(count>0)&(ban==0)
    return old,blank,far,near,possible,r,f,locks

def run(n):
    start=time.monotonic();root=folder('R8');key=f'scan{n}';d=root/'8D2'/key
    if (d/'sealed.json').exists():raise FileExistsError(d)
    d.mkdir(exist_ok=True,parents=True)
    q=load(n)
    protect(n,q)
    bank=parent8(n)
    src=root/'6F8B/frozen.json'
    bank['ov_union']=io.read(src)[key]['ov_union']
    m,S=tri(bank['ov_union'])
    X,F=np.asarray(m.vertices),np.asarray(m.triangles)
    R,T,L=sensors(n)
    oz,of=cast(S,R)
    probe=np.concatenate([rays(v['coarse']) for v in q.values()])
    ref=np.concatenate([v['coarse']['g'].ravel()*1000. for v in q.values()])
    strong=np.concatenate([((v['coarse']['alpha']>=.9)&(v['coarse']['g']>0)).ravel() for v in q.values()])
    parent,blank,far,near,possible,rows,faces,locked=prepare(n,S,len(F),oz,of,R,T,L,probe,ref,strong)
    chunks={};traces={};counts={}
    for k,v in q.items():
        chunks[k],traces[k],counts[k]=make(n,k,v,S,R,T,L,oz,probe)
    del S
    def predict(pair):
        pred=np.minimum.reduce([traces[k] for k in pair])
        has=np.isfinite(pred)
        reliable=has&strong&(np.abs(pred-ref)<=5.)
        reward=possible&reliable
        harm=strong&has&(np.abs(parent-ref)<=5.)&(pred<ref-5.)
        a=int((blank&has).sum())
        b=int((blank&reliable).sum());c=int((far&reliable).sum())
        v=int(reward.sum());w=int(harm.sum())
        return dict(ids=list(pair),cover=a,good=b,far=c,reveal=v,damage=w,joint=b+c+v-w),reward
    records=[predict(c)[0] for c in combinations(KEYS,2)]
    choices=dict(fixed=['s02','s12'],cover=max(records,key=lambda s:s['cover'])['ids'],
                joint=max(records,key=lambda s:s['joint'])['ids'],all_views=list(KEYS))
    io.put(d/'decisions.json',dict(choices=choices,scores=records,stats=counts,proxy_rays=len(probe),
      trusted=int(strong.sum()),blank=int(blank.sum()),near=int(near.sum()),far=int(far.sum()),eligible=int(possible.sum())))
    cache={};results={}
    for label,pair in choices.items():
        score,earned=predict(pair)
        for remove in [False,True]:
            arm=label+('_edit' if remove else '_add')
            mask=np.zeros(len(F),bool)
            if remove:mask[faces[earned[rows]]]=True
            assert not np.any(mask&locked)
            signature=(tuple(pair),bool(mask.any()))
            if signature in cache:
                other=cache[signature]
                results[arm]=dict(**results[other]);results[arm]['copy']=other;bank[arm]=bank[other];continue
            chunks0=[compact(X,F[~mask])]+[chunks[k] for k in pair]
            record=write_mesh(d/(arm+'.ply'),chunks0)
            cache[signature]=arm
            bank[arm]=record
            mesh,scene0=tri(record)
            z,f=cast(scene0,R);pp=cast(scene0,probe)[0]
            lost,hurt=broken(oz,z,T,L)
            real=int((earned&(np.abs(pp-ref)<=5.)).sum())
            post=dict(faces_removed=int(mask.sum()),holes=int(lost.sum()),agree_lost=int(hurt.sum()),
              retained_heat=real,eligible=score['reveal'],cover=score['cover'],joint=score['joint'],
              first_correct=int((strong&(np.abs(pp-ref)<=5.)).sum()),
              first_harm=int((strong&(np.abs(parent-ref)<=5.)&(~np.isfinite(pp)|(np.abs(pp-ref)>5.))).sum()))
            results[arm]=post
            io.npz_atomic(d/(arm+'-replay.npz'),removed=np.flatnonzero(mask),lost=np.flatnonzero(lost),
                hurt=np.flatnonzero(hurt),priority=np.flatnonzero(earned),proxy=pp)
            del mesh,scene0
            print(arm,'+'.join(pair),*[post[k] for k in ['faces_removed','holes','agree_lost','retained_heat','first_correct','first_harm']],flush=True)
    io.put(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),source=io.sha(src),
            virtual=io.sha(root/'virtual'/key/'sealed.json'),scores=io.sha(d/'decisions.json'),choices=choices,
            results=results,seconds=time.monotonic()-start,bank=bank))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['build']);a.add_argument('--scan',type=int,choices=NS,required=True)
    run(a.parse_args().scan)

