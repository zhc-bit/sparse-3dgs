"""43E: ridge in point/band or point/observable spectral directions.
All observed directions use the same centred SH and visibility majorizer as R43.
No held-out data. Only batched 3x3 inverses for up to 15 angular coefficients.
"""
import math
import torch
from . import r43_points as sh,r43_linear as la
EPS=.1
MODES=('Band','Axis','BandEq','AxisEq')
METHODS={name+str(L):(name,L) for L in (1,3) for name in MODES}
def mm(a,b):return torch.bmm(a,b)
def tr(a):return a.diagonal(dim1=1,dim2=2).sum(1)
def transpose(x):return x.transpose(1,2)
def eye(x):return torch.eye(3,dtype=x.dtype,device=x.device)[None]
def sym(x):return .5*(x+transpose(x))
def eig2(x):
    # In exact arithmetic centring removes one direction. Verify this independently
    # from the full inverse; don't silently discard any residual from the solve.
    a=tr(x)
    b=x.square().sum((1,2))
    d=(2*b-a.square()).clamp_min(0.).sqrt()
    return torch.stack(((a+d)*.5,(a-d)*.5),1).clamp_min(0.)
def dof(ev):return (ev/(1.+ev)).sum(1)
def split(L):
    return [slice(l*l-1,(l+1)**2-1) for l in range(1,L+1)]
def gram(x):return mm(x,transpose(x))
def design(d,v,L,bar1=None):
    assert v.shape==d.shape[:2] and d.shape[1:]==(3,3) and L in (1,3)
    assert d.isfinite().all() and v.isfinite().all() and v.min()>=0
    assert (d.norm(dim=-1)-1).abs().max()<2.e-5
    b=sh.design(d,L)
    origin=la.center(b.double(),v.double()).to(b)
    if bar1 is not None:origin[:,:3]=bar1
    return b-origin[:,None],origin
def operator(u,v,reg,L,kind):
    """R0 = Lambda^(-1/2) M Lambda^(-1/2). Return U R0 and U R0 U^T."""
    assert u.dtype==v.dtype==reg.dtype==torch.float64
    r=reg.rsqrt();z=u*r
    x=z*v.sqrt()[:,:,None];g=gram(x);old=eig2(g)
    if kind=='Band':
        values=[]
        for sl in split(L):
            a=gram(x[:,:,sl]);h=3.-tr(la.inverse3(eye(x)+a))
            assert h.min()>-1.e-6 and h.max()<=2.+1.e-5
            values.append(EPS+.5*h.clamp(0.,2.))
        w=torch.stack(values,1)
        T=torch.cat([z[:,:,sl]*w[:,j,None,None] for j,sl in enumerate(split(L))],2)
    elif kind=='Axis':
        # eps * I + X^T (I + X X^T)^(-1) X
        T=EPS*z+mm(mm(mm(z,transpose(x)),la.inverse3(eye(x)+g)),x)
        w=EPS+old/(1.+old)
    else:
        assert kind=='Fixed'
        T=z;w=old[:,:1]*0.+1.
    k=T*r;G=sym(mm(k,transpose(u)))
    root=v.sqrt()
    now=eig2(root[:,:,None]*G*root[:,None,:])
    return k,G,old,now,w

def calibration(old,new,match):
    # Scalar applied to covariance, i.e. inverse regularization strength.
    target=dof(old).sum()
    if not match or target<=1.e-12:return 1.
    lo,hi=new.new_tensor(.125),new.new_tensor(16.)
    assert dof(new*lo).sum()<=target and dof(new*hi).sum()>=target
    for _ in range(36):
        p=(lo+hi)*.5
        up=dof(new*p).sum()<target
        lo=torch.where(up,p,lo);hi=torch.where(up,hi,p)
    return float((lo+hi)*.5)

def project(G,k,v):
    # H and map recover the prediction and coefficients from an arbitrary
    # three-view source residual, including zero and single-view visibility.
    s=v.sqrt();P=eye(v)+s[:,:,None]*G*s[:,None,:]
    J=la.inverse3(P)
    D=eye(v)-mm(s[:,:,None]*J*s[:,None,:],G)
    H=mm(G,D);C=mm(transpose(k),D)
    errors=torch.stack(((mm(J,P)-eye(v)).abs().max(),(H-transpose(H)).abs().max()))
    return sym(H),C,3.-tr(J),errors

def prepare(d,v,L,mode,bar1=None,chunk=32768):
    assert mode in (*MODES,'Fixed') and chunk>0
    kind=mode.replace('Eq','')
    reg=la.penalty(d.double()[:1],L,.035)
    u,origin=design(d,v,L,bar1)
    parts=[]
    for start in range(0,len(u),chunk):
        s=slice(start,start+chunk)
        parts.append(operator(u[s].double(),v[s].double(),reg,L,kind))
    prev,eig,w=(torch.cat([part[j] for part in parts]) for j in (2,3,4))
    factor=calibration(prev,eig,mode.endswith('Eq'));eig*=factor
    proof=[];out=[]
    for j,(k,G,*_) in enumerate(parts):
        s=slice(j*chunk,(j+1)*chunk)
        H,C,eff,error=project(G*factor,k*factor,v[s].double())
        proof.append(torch.cat((error,(dof(eig[s])-eff).abs().max().view(1))))
        out.append((H.to(d),C,eff))
    H,C,eff=(torch.cat(a) for a in zip(*out))
    proof=torch.stack(proof).amax(0)
    assert torch.isfinite(proof).all() and proof.max()<1.e-5,proof
    assert H.isfinite().all() and C.isfinite().all()
    prev_eff=dof(prev).sum()
    rel=abs(float(eff.sum()-prev_eff))/max(float(prev_eff),1.e-12)
    if mode.endswith('Eq') and prev_eff>1.e-10:assert rel<1.e-5,rel
    return dict(U=u,origin=origin,H=H,C=C,reg=reg,v=v,eig=eig,eff=eff,check=proof,
                old=float(prev_eff),w=w,kind=kind,degree=L,factor=factor,rel=rel,mode=mode)
def recover(q,b):
    return mm(q['C'],b.double()).to(b)
def penalty(q,coeff,chunk=32768):
    assert coeff.shape==(len(q['v']),len(q['reg']),3)
    value=coeff.new_zeros((),dtype=torch.float64)
    for i in range(0,len(coeff),chunk):
        s=slice(i,i+chunk)
        t=coeff[s].double()*q['reg'].sqrt()[None,:,None]
        if q['kind']=='Band':
            for j,sl in enumerate(split(q['degree'])):
                value+=(t[:,sl].square().sum((1,2))/q['w'][s,j]).sum()
        elif q['kind']=='Axis':
            x=q['U'][s].double()*q['reg'].rsqrt()*q['v'][s].double().sqrt()[:,:,None]
            m=mm(x,t)
            inv=la.inverse3(EPS*eye(x)+(1.+EPS)*gram(x))
            value+=(t.square().sum()-(m*mm(inv,m)).sum())/EPS
        else:value+=t.square().sum()
    assert torch.isfinite(value) and value>=0
    return value/q['factor']

def diagnostics(q,h):
    a=la.effective(q,h);w=q['w']
    a.update(epsilon=EPS,mode=q['mode'],old_angular=q['old'],factor=q['factor'],
             relative_df=q['rel'],worst_error=float(q['check'].max()))
    for j,z in enumerate(w.T):
        lo,med,hi=torch.quantile(z,z.new_tensor([.1,.5,.9]))
        a.update({f'w{j}_{name}':float(num) for name,num in
                 zip(('p10','median','p90','mean'),(lo,med,hi,z.mean()))})
    for j in range(4):
        mask=(q['v']>0).sum(1)==j
        a[f'support{j}_count']=int(mask.sum())
        a[f'support{j}_angular_sum']=float(q['eff'][mask].sum())
    return a
