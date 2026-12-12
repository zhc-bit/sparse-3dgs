"""11C1: two independent target-view response curves in original pixel coordinates.
All visibility masks are computed once and then fixed throughout a displacement sweep.
Cameras are calibrated. This module does not import scene evaluation or measured depths.
"""
import time,argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .r7_mesh import NS,IDS,folder
from .r7_sweep import tensor,arrange,grid,cross_model,project,normgrid
from .r9_photo import inputs
from .r9_front import legacy
from . import real_anchor_surface as io

def tocam(c,d):
    a=grid(c)@(d['k'].double()@torch.linalg.inv(c['k'].double())).float().T
    return a[...,0]/a[...,2],a[...,1]/a[...,2]
def interp(x,uv,mode='bilinear',pad='zeros'):
    u,v=uv
    h,w=x.shape[-2:]
    if x.ndim==2 and u.ndim==3:
        return F.grid_sample(x[None,None],normgrid(u,v,w,h).reshape(1,-1,u.shape[-1],2),mode=mode,
                            padding_mode=pad,align_corners=False).reshape(u.shape)
    sh=x.shape[:-2]
    return F.grid_sample(x.reshape(1,-1,h,w),normgrid(u,v,w,h)[None],mode=mode,
                         padding_mode=pad,align_corners=False).reshape(*sh,*u.shape)
def expand(C,R):
    xy=tocam(R,C);rev=tocam(C,R)
    e=interp(torch.stack(xy,0),rev)
    err=float((e-grid(C)[...,:2].movedim(-1,0))[:,2:-2,2:-2].abs().max())
    assert err<.002,err
    x=C['direct']
    smooth=interp(x,xy,pad='border');nn=interp(x,xy,'nearest','border')
    ok=interp((x>0).float(),xy,pad='border')>.9999
    R['direct']=torch.where(ok&((smooth-nn).abs()<=.003),smooth,nn)
    return err
def box(x,r):
    return F.avg_pool2d(F.avg_pool2d(x[None],(1,r),1,(0,r//2),count_include_pad=False),
                        (r,1),1,(r//2,0),count_include_pad=False)[0]
def response(c,d,C,windows,chunk=7):
    dev=c['image'].device
    mm=torch.arange(-24,25,device=dev).float()*.00025
    pair=cross_model(c,d)
    h,w=c['image'].shape;xy=tocam(C,c)
    z=c['direct'];src=c['image'][None]-128.
    u,v,t=project(pair,z)
    obs=interp(d['direct'],(u,v),'nearest')
    ok=(z>.01)&(obs>.01)&(t>.01)&(t-obs<=.020)
    for a in [mm[0],mm[-1]]:
        U,V,T=project(pair,z+a)
        ok&=(U>=0)&(V>=0)&(U<=w-1)&(V<=h-1)&(T>.01)
    m=ok[None].float();supports=[];records=[]
    for r in windows:
        mass=box(m,r)
        denom=mass.clamp_min(1.e-5)
        mu=box(m*src,r)/denom
        sd=(box(m*src.square(),r)/denom-mu.square()).clamp_min(0)
        good=(mass>=.72)&(sd>=9.)&ok
        supports.append(good)
        records.append((r,denom,mu,sd,good))
    active=torch.stack(supports).float().sum(0)
    visible=interp((active[0]>0).float(),xy)>.999
    occ=interp((t-obs>.020).float(),xy,'nearest')>0
    scores=[]
    for b in mm.split(chunk):
        U,V,_=project(pair,z[None]+b[:,None,None])
        dst=interp(d['image']-128.,(U,V))
        total=0.
        for r,mass,mu,sd,good in records:
            nu=box(m*dst,r)/mass
            var=(box(m*dst.square(),r)/mass-nu.square()).clamp_min(0)
            num=box(m*dst*src,r)/mass-mu*nu
            corr=(num/(sd*var+1.).sqrt()).clamp(-1,1)
            total=total+corr*good
        scores.append(interp(total/active.clamp_min(1),xy))
    scores=torch.cat(scores)
    visible&=(C['direct']>.01)&torch.isfinite(scores).all(0)
    scores=torch.where(visible,scores,-2.)
    assert scores.shape==(49,*C['direct'].shape) and torch.isfinite(scores).all()
    return scores,visible,occ
@torch.no_grad()
def decision(scores):
    # scores: (2,49,H,W), sentinel -2 marks a fixed invisible target in every hypothesis.
    sh=scores.shape
    dev=scores.device
    assert sh[0]==2 and sh[1]==49
    valid=scores[:,24]>-1.5
    assert torch.all((scores>-1.5)==valid[:,None])
    def best(a):
        val,idx=a.max(0);mid=a[24];j=idx.clamp(1,47)
        def sel(i):return a.gather(0,i[None])[0]
        r,l=sel(j+1),sel(j-1)
        refine=(.5*(r-l)/(2*val-r-l).clamp_min(1.e-6)).clamp(-.5,.5)
        off=(j-24+refine)*.25
        good=(idx==j)&(val>.72)&(val>mid+.015)
        return off,good,idx,val,val-mid
    denom=valid.float().sum(0)
    mean=(scores*valid[:,None]).sum(0)/denom.clamp_min(1)
    a,ok,k,p,gain=best(mean)
    cand=[best(v) for v in scores]
    i=(cand[1][1].float()*cand[1][3]>cand[0][1].float()*cand[0][3])
    def pick(col):return torch.where(i,cand[1][col],cand[0][col])
    s,q,j=pick(0),pick(1),pick(2)
    other=torch.where(i,scores[0],scores[1])
    opp=other.gather(0,j[None])[0]
    echo=q&(opp>.60)&(opp>other[24]+.005)
    def med(a,z):
        r=torch.where(z,a,0.)
        t=F.unfold(r[None,None],3,padding=1).reshape(9,*a.shape)
        return torch.where(z,t.median(0).values,0.)
    # One valid image and two valid images are reported separately.
    return dict(raw=torch.where(ok,a,0.),mean=med(a,ok),one=med(s,q),both=med(s,echo),
                ready=denom.to(torch.uint8),select=i,agree=echo,peak=p,delta=gain)
def raw_inputs(n,M):
    import cv2
    r,_,_=legacy(n);V={};err=[]
    for k,f,cam,pose in zip(IDS,r['images'],r['K'],r['extrinsics']):
        image=cv2.imread(str(f),cv2.IMREAD_GRAYSCALE)
        assert image.shape==(1200,1200)
        c=arrange(tensor(cam,'cuda'),tensor(pose,'cuda'),tensor(image,'cuda'))
        err.append(expand(M[k],c));V[k]=c
    return V,err
@torch.no_grad()
def test(dev):
    W=256;H=160
    K=tensor(np.array([[300.,0,127.5],[0,300.,79.5],[0,0,1]]),dev)
    E=torch.eye(4,device=dev)
    y,x=torch.meshgrid(torch.arange(H,device=dev),torch.arange(W,device=dev),indexing='ij')
    def texture(t):
        return 100.+32*torch.sin(.47*t+.11*y)+26*torch.sin(.19*t-.41*y)+23*torch.cos(.79*t+.32*y)
    A=arrange(K,E,texture(x));d=.45;mask=(x>85)&(x<173)&(y>18)&(y<H-18)
    for change in [-.003,.003,0.]:
        A['direct']=torch.full_like(A['image'],d-change);q=[]
        for direction in [1,-1]:
            T=E.clone();T[0,3]=-.09*direction
            B=arrange(K,T,texture(x+round(300*.09/d)*direction));B['direct']=torch.full_like(A['image'],d)
            s,ok,occ=response(A,B,A,[5,7])
            assert ok[mask].all() and not occ[mask].any()
            q.append(s)
        out=decision(torch.stack(q))
        val=[]
        for k in ['mean','one','both']:
            a=out[k][mask]
            val.append(float(a.median()))
            assert float((a-1000*change).abs().median())<.15,(k,val,change)
        print('TEST',dev,change,val,flush=True)
    B['direct'][:]=.38
    s,ok,occ=response(A,B,A,[5,7]);assert not ok.any() and occ[mask].all() and torch.all(s==-2.)
    print('OCC passed',dev)
@torch.no_grad()
def run(n):
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    d=folder('R11')/'11C1'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    t=time.monotonic();_,M=inputs(n);V,err=raw_inputs(n,M)
    files={};stats={}
    for label,cams,wins in [('work',M,[5,7]),('raw',V,[9,17])]:
        for j,c in cams.items():
            z=[response(c,v,M[j],wins) for k,v in cams.items() if k!=j]
            scores=torch.stack([a[0] for a in z])
            cur=decision(scores)
            name=f'{label}-{j}'
            out={k:v.cpu().numpy() for k,v in cur.items()}
            out.update(scores=scores.half().cpu().numpy(),occ=torch.stack([a[2] for a in z]).cpu().numpy())
            file=d/(name+'.npz')
            io.npz_atomic(file,**out);files[file.name]=io.sha(file)
            stats[name]=dict(views=np.bincount(out['ready'].ravel(),minlength=3).tolist(),
              changed={k:int((abs(out[k])>.05).sum()) for k in ['raw','mean','one','both']})
            print(n,name,stats[name],round(time.monotonic()-t,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,files=files,stats=stats,roundtrip_pixels=err,code=io.sha(Path(__file__)),
        source=io.sha(folder('R9')/'9A'/f'scan{n}'/'sealed.json'),max_memory=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(),seconds=time.monotonic()-t))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--scan',type=int,nargs='+',choices=NS);a.add_argument('--test',action='store_true')
    p=a.parse_args()
    torch.set_num_threads(2)
    if p.test:
        for v in ['cpu','cuda']:test(v)
    if p.scan:
        for n in p.scan:run(n)

