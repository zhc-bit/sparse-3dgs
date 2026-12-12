"""9B2: compare candidate surfaces by three-view evidence at known poses (input only).
Scoring a patch computes correlations after projective reprojection of each
reference pixel in the patch, not a translation of the patch centre.
"""
import os,argparse,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .r9_direct import readmap,parent9
from .r9_connect import prior9,measure_area
from .r7_mesh import folder,NS,IDS,grid_mesh,write_mesh
from .r7_sweep import project,cross_model,arrange,tensor,sample
from .r9_front import legacy
from . import real_anchor_surface as io

def inputs(n):
    import cv2
    cv2.setNumThreads(1)
    q,_,_=legacy(n)
    V={};M={}
    for cid,file in zip(IDS,q['images']):
        v=readmap(n,cid)
        im=cv2.imread(str(file),cv2.IMREAD_COLOR)
        assert im.shape==(1200,1200,3)
        gray=cv2.cvtColor(cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        M[cid]=v
        a=arrange(tensor(v['K'],'cuda'),tensor(v['w2c'],'cuda'),tensor(gray,'cuda'))
        for k in ('direct','median5','pure','g','fuse','confidence','strong'):a[k]=tensor(v[k],'cuda')
        V[cid]=a
    return M,V
def zncc(ref,dst,ok,win):
    def box(a):return F.avg_pool2d(a[None],win,1,win//2,count_include_pad=True)[0]
    mass=box(ok.float())
    def mean(a):return box(a*ok)/mass.clamp(min=1.e-5)
    mu=mean(ref);nu=mean(dst)
    v1=(mean(ref*ref)-mu.square()).clamp_min(0.)
    v2=(mean(dst*dst)-nu.square()).clamp_min(0.)
    rho=((mean(ref*dst)-mu*nu)/(v1*v2+1.).sqrt()).clamp(-1.,1.)
    reliable=(mass>=.72)&(v1>=9.)&(v2>=9.)&ok
    return rho,reliable
def score(c,other,z):
    good=z>0
    cols=[]
    for d in other:
        u,v,h=project(cross_model(c,d),z)
        valid=good&(u>=0)&(u<=511)&(v>=0)&(v<=511)&(h>0)
        lum=sample(d['image'],u,v)
        w=sample(d['direct'],u,v,'nearest')
        agree=(w>0)&valid
        dz=h-w
        same=agree&(dz.abs()<=.005)
        front=agree&(dz<-.020)
        occ=agree&(dz>.020)
        r1,q1=zncc(c['image'],lum,valid,5)
        r2,q2=zncc(c['image'],lum,valid,11)
        readable=(q1|q2)&valid
        corr=(r1*q1+r2*q2)/(q1.float()+q2.float()).clamp_min(1)
        # Calibrated back projection is an input consistency feature, not independent evidence.
        s=(corr-.45)*readable+.18*same-.25*front
        cols.append((s,readable,corr,occ,same,valid))
    U,Q,C,O,A,W=[torch.stack(k) for k in zip(*cols)]
    def combine(exclude):
        mask=W&~O if exclude else W
        w=mask&(Q|A)
        cost=(U*mask).sum(0)/mask.sum(0).clamp_min(1).float()
        supported=(Q&mask&(C>=.72)).any(0)
        return torch.where(good&w.any(0),cost,torch.full_like(cost,-2)),supported
    joint,yes=combine(True);naive,other_yes=combine(False)
    return joint,yes,naive,other_yes,(O&Q).sum(0)
def gather(x,j):
    return torch.gather(x,0,j[None])[0]
def choose(z,score,readable):
    ix=score.argmax(0)
    alt=gather(z,ix)
    act=(ix!=0)&gather(readable,ix)&(gather(score,ix)>score[0]+.055)&(gather(score,ix)>.18)
    return torch.where(act,alt,z[0]),torch.where(act,ix,0)
@torch.no_grad()
def decide(c,other):
    D=c['direct'];G=c['g'];P=c['pure']
    z=torch.stack([D,c['median5'],G,P])
    s,support,b,u,h=score(c,other,z)
    aware,src=choose(z,s,support)
    plain,ps=choose(z,b,u)
    # Parallel evaluation of local reprojection likelihoods, centre at current direct depth.
    delta=torch.arange(-12,13,device=D.device,dtype=D.dtype)*.001
    local=D[None]+delta[:,None,None]
    cost,ok,_,_,_=score(c,other,local)
    v=cost.argmax(0);ix=v.clamp(1,len(delta)-2)
    L=gather(cost,ix-1);M=gather(cost,ix);H=gather(cost,ix+1)
    curve=2*M-L-H
    diff=((H-L)/curve.clamp_min(1.e-7)*.5).clamp(-.5,.5)
    # Suppress maxima touching a hard visibility transition.
    stable=(curve>.0001)&(curve<.12)&(v==ix)&gather(ok,ix)&gather(ok,ix-1)&gather(ok,ix+1)
    update=stable&(M>cost[12]+.015)&(M>.2)
    offset=torch.where(update,delta[ix]+diff*.001,0.)
    # Preserve local depth continuity. Do not spread offsets into unmeasured pixels.
    patches=F.unfold(offset[None,None],3,padding=1).reshape(9,*D.shape)
    smooth=patches.median(0).values
    refined=D+torch.where(update,smooth,0.)
    joint=torch.where(src==0,refined,aware)
    return dict(plain=plain,aware=aware,refined=refined,joint=joint,offset=offset,src=src.to(torch.uint8),
                baseline_source=ps.to(torch.uint8),occlusions=h[0].to(torch.uint8),score=s,readable=support)
def run(n):
    t=time.monotonic();r=folder('R9');key=f'scan{n}';d=r/'9B2'/key
    if (d/'sealed.json').exists():raise FileExistsError(d)
    d.mkdir(parents=True,exist_ok=True)
    b=parent9(n);b.update(prior9(n,['direct','nearest']));b.update(prior9(n,['close','bridge20'],'9B1'))
    M,V=inputs(n);files={};summary={}
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for j in IDS:
        a=decide(V[j],[V[c] for c in IDS if c!=j])
        z={k:v.cpu().numpy() for k,v in a.items()}
        for k in ['plain','aware','refined','joint']:assert np.isfinite(z[k]).all()
        fn=d/f'v{j}.npz';io.npz_atomic(fn,**z);files[str(j)]=io.sha(fn)
        orig=M[j]['direct']
        changes={k:int((np.abs(z[k]-orig)>.0001).sum()) for k in ['plain','aware','refined','joint']}
        summary[str(j)]=dict(sources=np.bincount(z['src'].ravel(),minlength=4).tolist(),
             changed=changes,occl=int((z['occlusions']>0).sum()),
             disagree=int((z['baseline_source']!=z['src']).sum()))
        print('SELECT',n,j,summary[str(j)],flush=True)
        M[j].update(z)
    from .r9_connect import fine_grid
    area={}
    for name in ['plain','aware','refined','joint','joint20']:
        field=name if name!='joint20' else 'joint'
        blocks=[fine_grid(v,v[field],.020 if name=='joint20' else .006) for v in M.values()]
        area[name]=measure_area(blocks)
        b[name]=write_mesh(d/(name+'.ply'),blocks)
        print(n,name,b[name]['faces'],flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=b,files=files,summary=summary,area=area,code=io.sha(Path(__file__)),
        parent=io.sha(r/'6F9B1/frozen.json'),peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),
        seconds=time.monotonic()-t))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build']);p.add_argument('--scan',type=int,choices=NS,required=True)
    run(p.parse_args().scan)

