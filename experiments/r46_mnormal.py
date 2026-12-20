"""46M1. Orthogonal SH normal equations and three-direction variants.
Formulas of Instant Colorization of Gaussian Splats, Alg. 1, in the K visibility convention.
No image, test camera or stored model is required for the independent algebra check.
"""
import math,torch,numpy as np
import torch.nn.functional as fn
from . import r43_points as sh,r46_kernel as C
I=(1.e-5,1.e-4,1.e-3,1.e-2)
W=(.035,.035,.105,.210)
NAMES=("Base","IC1","IC4","IC24","ICAcc24","Spectrum24","Global24","Anchor24","Center24","Bound24","K1","K4","K24")
def legendre(t):
    return (torch.ones_like(t),t,(3.*t*t-1.)*.5,t*(5.*t*t-3.)*.5)
def scale(ic):
    return tuple((2*j+1)/(4.*math.pi*l) for j,l in enumerate(I)) if ic else tuple(1./l for l in W)
def kernel(a,b,ic):
    # All directions already normalized in double precision, use either normalization explicitly.
    t=(a[:,:,None]*b[:,None]).sum(-1)
    return sum(v*k for v,k in zip(legendre(t),scale(ic)))
def block(d,v,ic):
    g=kernel(d,d,ic)
    eye=torch.eye(3,dtype=g.dtype,device=g.device)[None].expand_as(g)
    normal=eye+v[:,:,None]*g
    A=torch.linalg.solve(normal,eye)
    h=g@A;e=(normal@A-eye).abs().max()
    assert torch.isfinite(h).all() and float(e)<2.e-7
    return h,A,e
def target(d,q,alpha,prior,ic):
    return prior+(kernel(q[:,None,:],d,ic)@alpha)[:,0]
def system(d,w,ic):
    # Save H for all angular steps. Recover A at checkpoints only.
    h=torch.empty_like(d);err=0.
    for sl in C.slices(len(w)):
        k,_,e=block(d[sl],w[sl],ic);h[sl]=k;err=max(err,float(e))
    return h,err
def pack(d,w,b,x,prior,ic):
    alpha=torch.empty_like(b);err=0.
    for sl in C.slices(len(w)):
        _,a,e=block(d[sl],w[sl],ic)
        y=a@b[sl]
        alpha[sl]=y
        ref=kernel(d[sl],d[sl],ic)@y
        err=max(err,float((ref+prior[sl,None]-x[sl]).abs().max()))
    assert err<5.e-5,err
    return alpha,err
def explicit(d,ic):
    groups=[d.new_ones((*d.shape[:-1],1))]+[sh.band(d,j) for j in range(1,4)]
    if ic:groups=[x*math.sqrt((2*j+1)/(4.*math.pi)) for j,x in enumerate(groups)]
    return torch.cat(groups,dim=-1)
def test():
    torch.manual_seed(460501);torch.set_num_threads(2)
    m=192
    d=fn.normalize(torch.randn(m,3,3,dtype=torch.float64),dim=-1)
    d[:24,:]=d[:24,:1].clone()
    d[24:48,1]=fn.normalize(d[24:48,0]+1.e-8*d[24:48,1],dim=-1)
    d[48:72,2]=-d[48:72,0]
    z=fn.normalize(torch.randn(m,3,dtype=torch.float64),dim=-1)
    v=(torch.rand(m,3,dtype=torch.float64)+.002)*torch.exp(torch.linspace(-6.,3.,m,dtype=torch.float64)[:,None])
    v[::3,0]=0.;v[::4,1]=0.;v[::7,2]=0.;v[10:14]=0.
    rows=[]
    for model in ("IC","ICAcc","Spectrum","Global","Anchor","Center","Bound","K"):
        centered=model in ("Center","Bound","K");ic=model in ("IC","ICAcc")
        accel=model in ("K","ICAcc")
        norm=ic or model=="Spectrum"
        prior=(torch.rand(m,3,dtype=torch.float64) if centered or model=="Anchor" else torch.zeros(m,3,dtype=torch.float64))
        w=v/v.sum(1,keepdim=True).clamp_min(1.e-16) if norm else v
        book=explicit(d,ic);check=explicit(z[:,None],ic)
        basis=book.clone()
        if centered:
            q=v/v.sum(1,keepdim=True).clamp_min(1.e-16)
            shift=(q[:,:,None]*book).sum(1,keepdim=True);shift[:,:,0]=0
            basis=book-shift;check=check-shift
            G,o,t=C.kernel(d,v)
            H,A,e=C.system(G,v)
        else:
            H,A,e=block(d,w,ic)
        diagonal=torch.tensor([x for j,x in enumerate(I if ic else W) for i in range(2*j+1)],dtype=torch.float64)
        mat=basis.transpose(1,2)@(w[:,:,None]*basis)+torch.diag(diagonal)[None]
        assert torch.isfinite(mat).all()
        # A non-diagonal synthetic compositor puts several surfels on every pixel.
        synth=torch.rand(3,8,m,dtype=torch.float64)
        synth*=w.T[:,None,:]/synth.sum(1,keepdim=True)
        synth/=synth.sum(2).max().clamp_min(1.)
        gt=torch.rand(3,8,3,dtype=torch.float64)
        yf=prior[:,None].expand(-1,3,-1).clone();prev=yf
        free=prior.clone();tail=torch.zeros_like(yf);lf=free;lt=tail
        dense=prior[:,None].expand_as(yf).clone();last=dense
        for j in range(1,25):
            def grad(col):
                diff=synth@col.transpose(0,1)-gt
                return (synth.transpose(1,2)@diff).transpose(0,1)
            g=grad(yf)
            rhs=basis.transpose(1,2)@(w[:,:,None]*(dense-prior[:,None])-grad(dense))
            coeff=torch.linalg.solve(mat,rhs)
            if model in ("Bound","K"):
                coeff[:,0]=(coeff[:,0]+prior).clamp(0.,1.)-prior
            nextd=prior[:,None]+basis@coeff
            means=(prior[:,None]+check@coeff)[:,0]
            mu=(j-1)/(j+2.) if accel else 0.
            dense=nextd+mu*(nextd-last);last=nextd
            if centered:
                b=v[:,:,None]*tail-g
                cn=free-(g.sum(1)+.035*(free-prior))/(v.sum(1,keepdim=True)+.035)
                if model in ("Bound","K"):cn=cn.clamp(0.,1.)
                f=H@b
                vnew=cn[:,None]+f
                a=A@b;beta=(a-t[:,:,None]*a.sum(1,keepdim=True))/.035
                h=-.5*(z[:,None,:]-d).square().sum(-1)
                qk=h*(36.+h*(21.+5.*h))/12.
                test=cn+((qk[:,:,None]-o)*beta).sum(1)
                free=cn+mu*(cn-lf);tail=f+mu*(f-lt);lf=cn;lt=f
                yf=free[:,None]+tail
            else:
                b=w[:,:,None]*(yf-prior[:,None])-g
                vnew=prior[:,None]+H@b
                alpha,drift=pack(d,w,b,vnew,prior,ic)
                test=target(d,z,alpha,prior,ic)
                yf=vnew+mu*(vnew-prev);prev=vnew
            es=float((nextd-vnew).abs().max());et=float((means-test).abs().max())
            assert max(es,et)<2.e-7,(model,j,es,et)
            if j in (1,4,24):rows.append(dict(model=model,step=j,systems=m,source=es,novel=et,inverse=float(e)))
    return rows
if __name__=="__main__":
    a=test();print("NORMAL_CHECK",len(a),max(max(x["source"],x["novel"]) for x in a))
