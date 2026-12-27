"""98C. Dose and computation controls without changing the winning 98B geometry."""
from experiments import r33_refit as RF
import numpy as np
from r53_diffuse import build
from pathlib import Path
import sys,torch
from r53_build import A,B,J,R,k,T,sha,read,load
from r58_exchange import FINE
P=sha(Path(__file__).resolve());TAGS=['Dose','RandomGraph','Return']
def operators(w,u,mask):
    z=T(u['z']);tex=T(w['rgb']).permute(0,3,1,2)/255.
    graph=[(a,q) for a,q,_ in RF.coeff32(tex,z,1,False)]
    data=torch.full((3,*z.shape),.09,dtype=z.dtype,device=z.device);data[0]=.004+mask.float()
    args=(data,graph,1.5,False,2.5)
    diag=RF.diag33(*args)
    def op(b,steps=128):
        rhs=torch.zeros_like(data);rhs[0]=b
        t=[];x,r=RF.pcg(rhs,diag,lambda q:RF.system(q,*args),steps,t)
        assert r<.004 and torch.isfinite(x).all()
        return x[0],r,t[-1][0]
    return op

def grid95(n,w,K,im,z,i,j,steps,width):
    from experiments.r34_photo import uvgrid,sample,grid_33,position,cost
    h,b=z.shape[-2:];uv=uvgrid(h,b)
    A=sample(im[i],(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2])
    channels=T([.299,.587,.114])
    lum=A@channels;right=im[j]@channels
    fold=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([fold,1.-fold])
    P=grid_33(w,K,z,i,j);x=torch.linspace(-12,12,steps,device='cuda')
    rows=[];zero=steps//2
    for dt in x.split(6):
        co,t=position(P,z[i]+.001*dt[:,None,None])
        good=(co>=1).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(t>.15)
        B=sample(right,co)
        rows.append(cost(lum,B,good,fold,width))
    both=torch.cat(rows,dim=1)
    assert both.shape==(2,49,504,672) and torch.isfinite(both).all()
    return (1.-both.amax(0)).clamp(0.,1.)
def evidence(trip,w,z):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    raw=[]
    for i in range(3):
        vals=[grid95(0,w,K,im,z,i,j,49,7) for j in range(3) if j!=i]
        raw.append(torch.maximum(*vals))
    return torch.stack(raw,dim=1)
def join95(z,mean,raw):
    t=torch.linspace(-12.,12.,49,device=z.device)
    k=torch.linspace(-17.,17.,69,device=z.device)
    basis=(1.-.2*(k[:,None]-t).abs()).clamp_min(0.)
    tri=(1.-.2*(t[:,None,None,None]-(mean-1000.*z)[None]).abs()).clamp_min(0.)
    def normalize(x):
        s=x.sum(0)
        assert torch.isfinite(s).all() and (s>0.).all()
        return x/s[None]
    def update(im,prior):
        a=im*prior
        return normalize(torch.where(a.sum(0)[None]>1.e-6,a,tri))
    def mean95(v):
        return z*1000.+(t[:,None,None,None]*v).sum(0)
    def curve(v):
        c=(basis@v.reshape(49,-1)).reshape(69,*z.shape)
        assert c.min()>=0. and c.max()<=1.0001
        manual=(v[:,0,:10,:11].unsqueeze(0).double()*basis.double()[:,:,None,None]).sum(1)
        assert (c[:,0,:10,:11]-manual).abs().max()<2.e-5
        return c
    return normalize(tri),update,mean95,curve

def model(n,trip,w,src,u,pre,b):
    base=J/f'results/R54C/scan{n}'
    proof=read(base/'sealed.json',read(base.parent/'dev-sealed.json',FINE)[str(n)])
    data=load(R.match(base/'Fine-state.npz',proof['tables']['Fine-state.npz']))
    R.match(base/'Fine/verified.json',proof['cells']['Fine'])
    assert B.sig(data)==R.verify(base/'Fine')['request']['data']
    a=J/f'results/R98A/scan{n}'
    pin=read(a.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(a/'verified.json',pin);R.verify(a)
    assert torch.equal(T(load(a/'Repeat.npz')['z']),T(data['z']))
    v=J/f'results/R65A/scan{n}';block=load(v/'block.npz');assert B.sig(block)==R.verify(v)['hashes']
    valid=T(block['valid']).bool();op=operators(w,u,valid)
    z=T(u['z']);s=T(data['z']);free=~T(data['mask']).bool()
    x=op(valid*T(block['obs']))[0];assert torch.equal(s,z+.001*x)
    p=op(valid.float(),256)[0].clamp(0.,1.)
    mu=z*1000.+(x/p.clamp_min(1.e-6)).clamp(-12.,12.)
    raw=evidence(trip,w,z);prior,update,getmean,_=join95(z,mu,raw)
    delta=getmean(update(raw,prior))-mu
    weight=p*free;solve=operators(w,u,valid.float()+weight)
    graph=s+.001*solve(weight*delta)[0]
    assert torch.equal(graph,T(load(a/'Graph.npz')['z']))
    root=J/f'results/R98B/scan{n}';tag=read(root/'sealed.json',read(root.parent/'dev-sealed.json','0f92f42516f8e3b7e86336eff2a1a93cb7c03755962b228d8ea5336a95b2cc37')[str(n)])
    prior98=load(R.match(root/'Graph-state.npz',tag['tables']['Graph-state.npz']))
    assert B.sig(prior98)==B.sig(dict(data,z=k.arr(graph)))
    gen=torch.Generator(device='cuda').manual_seed(980300+n);sh=delta.clone()
    for i in range(3):
        a0=delta[i][free[i]]
        sh[i][free[i]]=a0[torch.randperm(len(a0),device='cuda',generator=gen)]
    size=lambda x:x.double().abs().sum((1,2),keepdim=True)
    goal=size(1000.*(graph-s));out={};meta={}
    for t,j in zip(TAGS,[weight*delta,solve(weight*sh)[0],1000.*(T(w['center'])-s)]):
        ratio=goal/size(j);assert torch.isfinite(ratio).all()
        if t=='Return':assert ratio.max()<=1.
        for iteration in range(3):
            surface=s+.001*(j*ratio.float())
            dose=size(1000.*(surface-s));err=(dose/goal-1.).abs().max()
            if err<.00005:break
            ratio=ratio*(goal/dose)
        assert err<.00025,(t,ratio,dose,goal)
        meta[t]=dict(ratios=ratio.flatten().tolist(),target=goal.flatten().tolist(),actual=dose.flatten().tolist())
        out[t]=(dict(data,z=k.arr(surface)),dict(relative_error=float(err),mm=float((surface-s).abs().mean()*1000.)))
    return out,dict(parent=pin,locked=tag['cells']['Graph'],dose=meta)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R98C',P,TAGS,model,'Exact camera-wise L1 dose matching for direct, shuffled graph and uniform restoration. R98B Graph frozen.','98limitC',1860000000)
