"""Explicit 16-column comparison to the visibility-weighted dual, including off-prior starts."""
import torch
from . import r46_mnormal as T
from .r46_mnormal import fn
PAIRS=(("Point","Point"),("Mean","Point"),("Shift","Point"),("Zero","Point"),("Point","Zero"),("Zero","Zero"))
CASES={m+b+c:(m,b,c) for m in ("G","N") for b,c in PAIRS}
def operator(d,v,mode):
    assert mode in ("G","N") and v.dtype==d.dtype==torch.float64
    mass=v.sum(1,keepdim=True)
    scale=mass.masked_fill(mass==0.,1.) if mode=="N" else torch.ones_like(mass)
    w=v/scale;H,e=T.system(d,w,False)
    return w,scale,H,float(e)
def step(w,scale,H,residual,grad):
    b=w[:,:,None]*residual-grad.double()/scale[:,:,None]
    return H@b,b
def check():
    torch.manual_seed(460703);torch.set_num_threads(2)
    n=96
    d=fn.normalize(torch.randn(n,3,3,dtype=torch.float64),dim=-1)
    d[:12]=d[:12,:1].clone();d[12:24,1]=-d[12:24,0]
    d[24:36,2]=fn.normalize(d[24:36,1]+1.e-8*d[24:36,2],dim=-1)
    q=fn.normalize(torch.randn(n,3,dtype=torch.float64),dim=-1)
    X=T.explicit(d,False);Z=T.explicit(q[:,None],False)
    L=torch.diag(torch.tensor([x for j,x in enumerate(T.W) for _ in range(2*j+1)],dtype=d.dtype))
    a=torch.rand(3,13,n,dtype=d.dtype)
    a[0,:,::3]=0.;a[1,:,::4]=0.;a[2,:,::7]=0.;a[:,:,48:51]=0.
    a*=torch.exp(torch.linspace(-6.,3.,n,dtype=d.dtype))[None,None]
    a/=a.sum(2,keepdim=True).clamp_min(1.)
    v=a.sum(1).T.contiguous();target=torch.rand(3,13,3,dtype=d.dtype)
    fr=torch.rand(n,3,dtype=d.dtype)
    priors={"Zero":torch.zeros_like(fr),"Point":fr,"Mean":fr.mean(0,keepdim=True).expand_as(fr),"Shift":fr.roll(n//2,0)}
    def grad(col):
        e=a@col.transpose(0,1)-target
        return (a.transpose(1,2)@e).transpose(0,1)
    result=[]
    for name,(mode,key,start) in CASES.items():
        w,s,H,inv=operator(d,v,mode)
        prior=priors[key][:,None];first=priors[start][:,None].expand(-1,3,-1)
        u=first-prior;dense=first.clone()
        # Unscaled normal equation, including the effective per-point multiplier in N.
        lhs=X.transpose(1,2)@(X*v[:,:,None])+s[:,:,None]*L
        mx=0.;mz=0.
        for i in range(24):
            b=X.transpose(1,2)@(v[:,:,None]*(dense-prior)-grad(dense))
            coeff=torch.linalg.solve(lhs,b)
            dense=prior+X@coeff
            u,r=step(w,s,H,u,grad(prior+u))
            alpha,_=T.pack(d,w,r,prior+u,prior[:,0],False)
            angular=T.target(d,q,alpha,prior[:,0],False)
            mx=max(mx,float((u+prior-dense).abs().max()))
            mz=max(mz,float((angular-prior[:,0]-(Z@coeff)[:,0]).abs().max()))
        assert max(mx,mz)<1.e-7,(name,mx,mz)
        result.append(dict(method=name,source=mx,readout=mz,inverse=inv,count=n))
    return result
if __name__=="__main__":print(check())
