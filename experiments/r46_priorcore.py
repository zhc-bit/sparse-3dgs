"""46M2. A counterfactual that changes the angular prior while holding observed directions fixed."""
import torch,math
from . import r46_mnormal as T
def gram(a,b):return T.W[0]*T.kernel(a,b,False)
def representer(d,s):
    assert d.dtype==torch.float64 and s.dtype==torch.bool and d.shape[:2]==s.shape
    mat=gram(d,d)
    mat=torch.where(s[:,:,None]&s[:,None,:],mat,torch.zeros_like(mat))
    mat+=torch.diag_embed((~s).double()*2.5)
    # Pad inactive rows at the average active eigenvalue, leaving both extremes unchanged.
    q=torch.linalg.eigvalsh(mat.cpu()).to(d.device)
    use=s.any(1)&(q[:,0]>=1.e-7*q[:,-1])
    x=torch.zeros_like(s,dtype=d.dtype)
    x[use]=torch.linalg.solve(mat[use],s[use].double().unsqueeze(-1))[:,:,0]
    e=((mat@x.unsqueeze(-1))[:,:,0]-s.double()).abs().masked_fill(~use[:,None],0.)
    assert torch.isfinite(x).all() and e.max()<1.e-7
    assert (x[~s]==0.).all() and (x[use].sum(1)>0.).all()
    return x,use,e
def rho(d,k,x,use):
    r=1.-(gram(k[:,None],d)[:,0]*x).sum(1)
    return r.masked_fill(~use,0.)
def test():
    torch.manual_seed(460702);torch.set_num_threads(2)
    n=208
    unit=lambda k:T.fn.normalize(torch.randn(n,k,3,dtype=torch.float64),dim=-1)
    d=unit(3);q=unit(1);d[:16,1]=d[:16,0]
    d[16:32,1]=T.fn.normalize(d[16:32,0]+d[16:32,1]*1.e-9,dim=-1)
    prior=torch.randn(n,3,dtype=d.dtype);other=torch.randn_like(prior)
    beta=torch.randn(n,3,3,dtype=d.dtype)
    factors=d.new_tensor([1.]*4+[1./math.sqrt(3.)]*5+[1./math.sqrt(6.)]*7)
    Y=T.explicit(d,False)*factors
    Z=T.explicit(q,False)*factors
    assert (Y@Y.transpose(1,2)-gram(d,d)).abs().max()<1.e-12
    out=[]
    for code in range(8):
        s=(torch.tensor([1,2,4])[None].expand(n,3)&code)>0
        b=beta*s[:,:,None]
        x,ok,e=representer(d,s)
        if code==0:assert not ok.any()
        elif code&3==3:assert ok.sum()==n-32
        else:assert ok.all()
        r=rho(d,q[:,0],x,ok)[:,None];present=s[0]
        if not code:assert not r.any();continue
        y=(prior[:,None]+gram(d,d)@b)[:,present]
        val=prior+(gram(q,d)@b)[:,0]
        A=Y[ok][:,present];B=Z[ok];target=y[ok]
        direct=torch.linalg.lstsq(A,target-other[ok,None],driver="gelsd").solution
        truth=other[ok]+(B@direct)[:,0];same=val+r*(other-prior)
        change=float((truth-same[ok]).abs().max())
        mat=A@A.transpose(1,2)
        solve=torch.linalg.solve(mat,target)
        weight=torch.linalg.solve(mat,torch.ones_like(target[:,:,:1]))
        dc=solve.sum(1)/weight.sum(1)
        free=prior[ok]+b[ok].sum(1)/x[ok].sum(1,keepdim=True)
        truth2=dc+(B@A.transpose(1,2)@torch.linalg.solve(mat,target-dc[:,None]))[:,0]
        freeval=val[ok]+r[ok]*(free-prior[ok])
        err=max(float((dc-free).abs().max()),float((truth2-freeval).abs().max()))
        src=float(e.max());assert max(err,change,src)<1.e-7
        out.append(dict(code=code,n=n,skip=int((~ok).sum()),free=err,point=change,source=src))
    return out
