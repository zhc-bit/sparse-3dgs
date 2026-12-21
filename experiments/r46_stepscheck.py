"""Trajectory checks. The absolute entry bound is verified in the toy operator, never assumed for the renderer."""
from .r46_factorcore import operator,step,T,fn,torch
STEPS=(4,12,24,48,96,192)
MODES=("G","N")
INIT=("P","Z")
NAMES=["KFree"]+[m+c+str(i) for m in MODES for i in STEPS for c in INIT]
def test():
    torch.set_num_threads(2);torch.manual_seed(460704)
    n=72
    d=fn.normalize(torch.randn(n,3,3,dtype=torch.float64),dim=-1)
    d[:8]=d[:8,:1].clone();d[8:16,1]=-d[8:16,0]
    d[16:24,2]=fn.normalize(d[16:24,1]+1.e-8*d[16:24,2],dim=-1)
    q=fn.normalize(torch.randn(n,1,3,dtype=d.dtype),dim=-1)
    X=T.explicit(d,False);Z=T.explicit(q,False)
    W=torch.diag(torch.tensor([x for j,x in enumerate(T.W) for _ in range(2*j+1)],dtype=d.dtype))
    a=torch.rand(3,16,n,dtype=d.dtype)
    a[0,:,::3]=0.;a[1,:,::5]=0.;a[2,:,::7]=0.;a[:,:,48:51]=0.
    a*=torch.exp(torch.linspace(-6.,2.,n,dtype=d.dtype))[None,None]
    a/=a.sum(2,keepdim=True).clamp_min(1.)
    assert a.sum(-1).max()<1.+1.e-12
    mass=a.sum(1).T.contiguous()
    # Independent bound for each source-camera block
    hess=torch.diag_embed(mass.T)-a.transpose(1,2)@a
    mineig=float(torch.linalg.eigvalsh(hess).min());assert mineig>=-1.e-10
    target=torch.rand(3,16,3,dtype=d.dtype);c=torch.rand(n,3,dtype=d.dtype)
    def gradient(x,answer):
        y=a@x.transpose(0,1)-answer
        return (a.transpose(1,2)@y).transpose(0,1)
    results=[]
    for m in MODES:
        w,s,H,e=operator(d,mass,m);lhs=X.transpose(1,2)@(X*mass[:,:,None])+s[:,:,None]*W
        inv=torch.linalg.solve(lhs,X.transpose(1,2))
        init=-c[:,None].expand_as(d).clone();init[mass.sum(1)==0]=0.
        r=[torch.zeros_like(init),init];dense=[u.clone() for u in r];delta=init
        mx=off=dd=0.
        for i in range(1,max(STEPS)+1):
            for j in range(2):
                coef=inv@(mass[:,:,None]*dense[j]-gradient(dense[j]+c[:,None],target))
                dense[j]=X@coef
                r[j],b=step(w,s,H,r[j],gradient(r[j]+c[:,None],target))
                mx=max(mx,float((dense[j]-r[j]).abs().max()))
                if i in STEPS:
                    alpha,_=T.pack(d,w,b,c[:,None]+r[j],c,False)
                    off=max(off,float(((Z@coef)[:,0]+c-T.target(d,q[:,0],alpha,c,False)).abs().max()))
            delta,_=step(w,s,H,delta,gradient(delta,0.))
            dd=max(dd,float((r[1]-r[0]-delta).abs().max()))
            if i in STEPS:
                assert max(mx,off,dd)<1.e-7
                results.append(dict(norm=m,steps=i,source=mx,off=off,difference=dd,bound=mineig,systems=n))
    return results
