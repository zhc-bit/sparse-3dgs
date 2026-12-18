"""R43 linear algebra for frozen-geometry three-view color.
Direction rows i and channel columns k. Each scale shares the same direction.
The exact reduction below is for the local quadratic MAJORIZER, not for
the full ray / splat Hessian. All photometric gradients are still rendered.
"""
import math
import torch
from . import r43_points as sh

def penalty(ref,L,lam=.035):
    return ref.new_tensor([lam*l*(l+1)/2 for l in range(1,L+1) for i in range(2*l+1)])
def center(x,v):
    return (x*v[...,None]).sum(1)/v.sum(1,keepdim=True).clamp_min(1.e-12)
def inverse3(A):
    # Batch of SPD 3-by-3 systems, computed in double precision.
    a,b,c=A[:,0].unbind(-1);_,d,e=A[:,1].unbind(-1);f=A[:,2,2]
    x=d*f-e*e;y=c*e-b*f;z=b*e-c*d
    m=a*f-c*c;p=b*c-a*e;q=a*d-b*b
    det=a*x+b*y+c*z
    assert torch.isfinite(det).all() and det.min()>0
    return torch.stack([x,y,z,y,m,p,z,p,q],1).reshape(-1,3,3)/det[:,None,None]
def block(u,v,reg):
    # G=U inv(Lambda) U^T; response = G (I+V G)^-1 (V f - r).
    # This avoids inverting v_i for an invisible view. It remains valid for v=0.
    assert u.dtype==v.dtype==reg.dtype==torch.float64
    assert v.shape==u.shape[:2] and v.shape[1]==3 and v.min()>=0.
    eye=torch.eye(3,device=u.device,dtype=u.dtype)[None]
    G=torch.bmm(u/reg[None,None,:],u.transpose(1,2))
    G=(G+G.transpose(1,2))*.5
    s=v.sqrt()
    P=eye+s[:,:,None]*G*s[:,None,:]
    J=inverse3(P)
    D=eye-torch.bmm(s[:,:,None]*J*s[:,None,:],G)
    H=torch.bmm(G,D)
    inv_err=(torch.bmm(J,P)-eye).abs().amax()
    sym_err=(H-H.transpose(1,2)).abs().amax()
    a=P.diagonal(dim1=1,dim2=2).sum(dim=1)-3
    b=(P-eye).square().sum((1,2))
    # Only two angular eigenvalues when centered at a nonzero weighted mean.
    disc=(2*b-a*a).clamp_min(0.).sqrt()
    eig=torch.stack(((a+disc)*.5,(a-disc)*.5),dim=1).clamp_min(0.)
    eff=3.-J.diagonal(dim1=1,dim2=2).sum(1)
    linear_check=(eff-(eig/(1.+eig)).sum(1)).abs().amax()
    return D,(H+H.transpose(1,2))*.5,eig,eff,torch.stack((inv_err,sym_err,linear_check))

def prepare(d,v,L,lam=.035,*,batch=32768,bar1=None):
    assert L in (1,2,3) and lam>0 and d.ndim==3 and d.shape[1:]==(3,3) and v.shape==d.shape[:2]
    assert torch.isfinite(d).all() and (d.norm(dim=-1)-1).abs().max()<2.e-5
    assert torch.isfinite(v).all() and (v>=0).all()
    reg=penalty(d.double()[:1],L,lam)
    parts=[]
    for i in range(0,len(d),batch):
        r=slice(i,i+batch)
        B=sh.design(d[r],L)
        bar=center(B.double(),v[r].double()).to(B)
        if bar1 is not None:bar[:,:3]=bar1[r]
        U=B-bar[:,None,:]
        D,H,eig,eff,err=block(U.double(),v[r].double(),reg)
        parts.append((U,bar,D.to(d),H.to(d),eig,eff,err))
    U,bar,D,H,eig,eff=[torch.cat(s) for s in list(zip(*parts))[:6]]
    check=torch.stack([x[-1] for x in parts]).amax(0)
    assert torch.isfinite(check).all() and check[0]<1e-6 and check[1]<1e-6
    return dict(U=U,origin=bar,D=D,H=H,reg=reg.to(d),v=v,eig=eig,eff=eff,check=check)

def advance(data,y,r):
    b=data['v'][:,:,None]*y-r
    return torch.bmm(data['H'],b),b
def recover(data,b,batch=32768):
    out=[]
    for i in range(0,len(b),batch):
        s=slice(i,i+batch)
        a=torch.bmm(data['D'][s].double(),b[s].double())
        z=torch.bmm(data['U'][s].transpose(1,2).double(),a)/data['reg'].double()[None,:,None]
        out.append(z.to(b))
    return torch.cat(out)
def effective(data,total,reg=.035):
    # Traces under the visibility upper bound, per scalar output. Not global DoF.
    h=total.double()
    dc=h/(h+reg)
    result=dict(mean_dc=float(dc.mean()),sum_dc=float(dc.sum()),base_reg=reg)
    if data is None:
        result.update(mean_angular=0.,sum_angular=0.,local_eff=float(dc.sum()))
        return result
    e=data['eig'];dof=data['eff'];sv=e.sqrt()
    result.update(mean_angular=float(dof.mean()),sum_angular=float(dof.sum()),local_eff=float((dof+dc).sum()),
        inv_error=float(data['check'][0]),sym_error=float(data['check'][1]),rank2_residual=float(data['check'][2]),
        condition_max=float((1.+e[:,0]).max()),condition_p95=float(torch.quantile(1.+e[:,0],.95)),
        preconditioner_reg=float(data['reg'][0]))
    for j in range(2):
        xs=sv[:,j];result['s'+str(j)+'_mean']=float(xs.mean())
        result['s'+str(j)+'_median']=float(xs.median())
    for threshold,name in ((.001,'numeric'),(1.,'ridge')):
        rank=(sv>=threshold).sum(1)
        for j in range(3):result[name+'_rank'+str(j)]=int((rank==j).sum())
    return result

def cross_block(d,v,source,target,lam=.035):
    # Switch angular extension while preserving predictions on the same 3 input rays.
    # Ineligible points retain the original function exactly, in a padded SH3 field.
    assert sh.degree(source) in (1,3) and target in (1,3)
    typ=source['color'];assert typ.dtype in (torch.float32,torch.float64)
    A=typ.new_tensor([[1/math.sqrt(2),-1/math.sqrt(2),0],
                      [1/math.sqrt(6),1/math.sqrt(6),-2/math.sqrt(6)]],dtype=torch.float64)
    Q=A[None].expand(len(d),2,3)
    def diff(m):return torch.bmm(Q,m)
    def gram(m):return torch.bmm(m,m.transpose(1,2))
    def inv2(g):
        x,y=g[:,0].unbind(1);z=g[:,1,1]
        D=x*z-y*y
        assert (D>0).all()
        return torch.stack((z,-y,-y,x),1).reshape(-1,2,2)/D[:,None,None]
    M=gram(diff(d.double()))
    tr=M[:,0,0]+M[:,1,1];sep=((M[:,0,0]-M[:,1,1]).square()+4*M[:,0,1].square()).sqrt()
    lo=((tr-sep)/2).clamp_min(0.).sqrt();hi=((tr+sep)/2).sqrt()
    use=(v.min(dim=1).values>0)&(lo>=.01)&(hi<=100.*lo)
    responses=torch.stack([sh.raw(source,d[:,i]) for i in range(3)],1)
    B=sh.design(d,target).double()
    bar=center(B,v.double())
    U=B-bar[:,None,:]
    D=diff(B);R=penalty(B,target,lam)
    T=D/R[None,None,:];G=torch.bmm(T,D.transpose(1,2))
    G[~use]=torch.eye(2,device=G.device,dtype=G.dtype)
    coeff=torch.bmm(T.transpose(1,2),torch.bmm(inv2(G),diff(responses.double())))
    c=(responses.double()-torch.bmm(U,coeff)).mean(dim=1)
    def padded(a):
        shape=(len(d),15)
        ret=dict(color=a['color'].clone(),coeff=typ.new_zeros((*shape,3)),origin=typ.new_zeros(shape))
        l=a['origin'].shape[-1]
        ret['origin'][:,:l]=a['origin'];ret['coeff'][:,:l]=a['coeff']
        return ret
    out=padded(source);alt=padded(dict(color=c.to(typ),coeff=coeff.to(typ),origin=bar.to(typ)))
    for k in sh.COLOR:out[k][use]=alt[k][use]
    preds=torch.stack([sh.raw(out,d[:,i]) for i in range(3)],1)
    err=(preds-responses).abs().amax()
    assert torch.isfinite(err) and err<=1.e-5,err
    return out,use,err

def cross(d,v,source,target,batch=32768):
    parts=[];allowed=[];errors=[]
    for i in range(0,len(d),batch):
        s=slice(i,i+batch)
        alt,a,err=cross_block(d[s],v[s],{k:source[k][s] for k in sh.COLOR},target)
        parts.append(alt);allowed.append(a);errors.append(err)
    output={k:torch.cat([r[k] for r in parts]) for k in sh.COLOR}
    return dict(source,**output),torch.cat(allowed),torch.stack(errors).amax()
