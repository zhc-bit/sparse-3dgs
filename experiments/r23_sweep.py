"""23A1. Calibrated full-photo residual plane sweeps. Never opens extra cameras.
Per-source cost curves are reusable under different readout, query or supervision policies.
"""
import cv2,os,time,argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .r22_surfel import T,charts,folder,scoped,io,NS,IDS,table
from .dtu import HASHES
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32=False
assert not torch.backends.cuda.matmul.allow_tf32
H,W=504,672
SCALE=.42
STEPS=np.arange(-32,33,dtype=np.float32)*1.5
def xy(h,w):
    y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    return torch.stack((x,y),-1).float()
def readgray(p,digest):
    img=cv2.imread(str(io.verified(scoped(p),digest)),cv2.IMREAD_COLOR)
    assert img.shape==(1200,1600,3) and img.dtype==np.uint8
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('f')/255.
    return T(cv2.GaussianBlur(gray,(5,5),.8))
def source(n):
    w=charts(n,'full','22B3');assert list(w['ids'])==list(IDS)
    raw=[]
    for i,c in enumerate(IDS):
        raw.append(readgray(folder('R1')/f'data/scan{n}/image/{c:06d}.png',HASHES[n][i+1]))
    Z=T(w['Z']['fix25']);K=T(w['K']);E=T(w['E'])
    assert Z.shape==(3,H,W) and Z.min()>.07
    return w,Z,K,E,raw
def transform(K,E,L,A,h,w):
    g=xy(h,w);one=torch.ones_like(g[...,:1])
    u=torch.cat((g,one),-1)@torch.linalg.inv(K).T
    r=A[:3,:3]@E[:3,:3].T
    t=A[:3,3]-r@E[:3,3]
    return u@(L@r).T,L@t
def warp(proj,z):
    D,t=proj
    p=z[...,None]*D+t
    return p[...,:2]/p[...,2:].clamp_min(.01),p[...,2]
def sampler(x,uv):
    h,w=x.shape
    return F.grid_sample(x[None,None],(uv.view(1,-1,uv.shape[-2],2)+.5)*T([2./w,2./h])-1,
        mode='bilinear',padding_mode='border',align_corners=False).reshape(uv.shape[:-1])
def pool(x,k):
    return F.avg_pool2d(x.view(-1,1,*x.shape[-2:]),k,1,k//2,count_include_pad=False).view(x.shape)
def cost(a,b,ok,k=7):
    # Common support is evaluated from the same source samples for target and reference.
    w=ok.float()
    c,u,v,aa,bb,ab,l=pool(torch.stack([w,w*a,w*b,w*a*a,w*b*b,w*a*b,w*(a-b).abs().clamp_max(.16)]),k)
    inv=c.clamp_min(1.e-6).reciprocal();u=u*inv;v=v*inv
    s=(aa*inv-u*u).clamp_min(0.);t=(bb*inv-v*v).clamp_min(0.)
    corr=((ab*inv-u*v)/((s+.002**2)*(t+.002**2)).sqrt()).clamp(-1.,1.)
    tex=(s*t).clamp_min(0.).sqrt().sqrt()
    good=ok&(c>.8)&(s>.005**2)&(t>.005**2)
    phot=.8*(.5-.5*corr)+.2*l*inv/.16
    return phot.clamp(0.,1.),good,tex
def volume(a,b,z,proj,zt=None,steps=STEPS,scale=SCALE):
    h,w=z.shape;res=[];gap=[];texture=[]
    for sub in T(steps).split(10):
        d=z+sub[:,None,None]*.001
        uv,p=warp(proj,d)
        ok=(p>.01)&(uv>=0.).all(-1)&(uv<=T([w-1,h-1])).all(-1)
        g=sampler(b,uv/scale)
        value,valid,tex=cost(a,g,ok)
        # Invalid cost 255, cost scale 254. Gap scale 0.5 mm with saturation.
        res.append(torch.where(valid,(254.*value).round(),255).byte())
        if zt is not None:
            gap.append(((p-sampler(zt,uv))*2000).round().clamp(-127,127).to(torch.int8))
        texture.append((tex*1500).round().clamp(0,255).byte())
    return torch.cat(res),torch.cat(gap) if gap else None,torch.cat(texture)
def selftest():
    h,w=72,96;g=xy(h,w)
    K=T([[500.,0,46.],[0,490.,32.],[0,0,1.]])
    A=torch.eye(4,device='cuda');D=A.clone();D[0,3]=-.08
    z=T(np.full((h,w),.994))
    pred={}
    torch.manual_seed(601)
    a=torch.rand((h,w),device='cuda')
    for direction in (1,-1):
        t=D.clone();t[0,3]*=direction
        # f * baseline = 40 pixels at depth 1m, image wraps only outside the test window.
        b=torch.roll(a,-direction*40,1)
        p=transform(K,A,K,t,h,w);uv,pz=warp(p,z+.006)
        torch.testing.assert_close(uv,g-T([direction*40.,0.]),atol=.00003,rtol=0.)
        c,_,_=volume(a,b,z,p,scale=1.)
        sl=slice(47,83) if direction==1 else slice(12,48)
        q=c[:,10:-10,sl].float().mean((1,2))
        best=float(STEPS[int(q.argmin())]);assert abs(best-6.)<=1.5 and float(q.min())<=1.
        pred[str(direction)]=best
    c,_,_=volume(a*0+.4,a*0+.4,z,p,scale=1.)
    assert bool((c==255).all())
    u,_=warp(transform(K,A,K,A,h,w),z)
    torch.testing.assert_close(u,g,atol=.00003,rtol=0.)
    torch.testing.assert_close(sampler(a,g),a,atol=.00002,rtol=0.)
    return pred
def bundle23(n,stage,src='R23'):
    d=folder(src)/stage/f'scan{n}';p=d/'sealed.json';u=io.read(p)
    assert u['scan']==n
    return d,u,io.sha(p)
@torch.no_grad()
def run(n,out):
    assert out.isalnum();st=time.monotonic();root=folder('R23')
    d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test=selftest();print('PLANE',n,test,flush=True)
    w,Z,K,E,raw=source(n)
    base=io.sha(folder('R22')/f'22B3/scan{n}/sealed.json')
    files={};stats=[];g=xy(H,W)/SCALE
    for i,a in enumerate(IDS):
        x=sampler(raw[i],g)
        for j,b in enumerate(IDS):
            if j==i:continue
            name=f'v{a}_{b}.npz';p=d/name
            proj=transform(K[i],E[i],K[j],E[j],H,W)
            c,r,t=volume(x,raw[j],Z[i],proj,Z[j])
            q=c.float().amin(0);ok=q<255
            gap=(r[32].float()*.5)
            stats.append(dict(scan=n,source=a,target=b,valid=int(ok.sum()),both=int((ok&(c[32]<255)).sum()),
                initial=float((c[32]<255).float().mean()),min=float(q[ok].mean()/254.),
                gap12=int((ok&(gap.abs()<=12)).sum()),median_gap=float(gap[ok].abs().median())))
            io.npz_atomic(p,photo=c.cpu().numpy(),gap=r.cpu().numpy(),tex=t.cpu().numpy(),steps=STEPS)
            files[name]=io.sha(p)
            table(d/'pairs.csv',stats)
            io.put(d/'progress.json',dict(inputs=base,files=files))
            print('PAIR',n,a,b,int(ok.sum()),round(stats[-1]['initial'],4),round(time.monotonic()-st,2),flush=True)
            del c,r,t
    files['pairs.csv']=io.sha(d/'pairs.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,reference=base,raw=HASHES[n],code=io.sha(Path(__file__)),
        test=test,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-st))
    print('DONE',n,len(stats),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='23A1')
    a=p.parse_args();cv2.setNumThreads(1);torch.set_num_threads(2)
    for n in a.scan:run(n,a.out)
