"""46N1. Joint axial displacement after finite-baseline remeasurement.
Algebra only. Inputs use metres and native calibration pixel centres, unknowns are in mm.
"""
import torch
METHODS=("Base","Joint","Split","Flat")
def shape(q,h,w):
    # q is (x,y), integer pixel centres, no clipping of weights.
    x,y=q.unbind(1);u=x.floor();v=y.floor();r=x-u;s=y-v
    i=u.long()+w*v.long()
    ids=torch.stack((i,i+1,i+w,i+w+1),1)
    b=torch.stack(((1-r)*(1-s),r*(1-s),(1-r)*s,r*s),1)
    bx=torch.stack((s-1,1-s,-s,s),1)
    by=torch.stack((r-1,-r,1-r,r),1)
    return ids,b,bx,by
def slope(q,t,L,c,bx,by):
    # d pi(z)/dz and complete derivative d(t-z_j(pi))/dz.
    uv=(L[:,:2]-q*L[:,2:])/t[:,None]
    grad=torch.stack(((bx*c).sum(1),(by*c).sum(1)),1)
    return L[:,2]-(grad*uv).sum(1)
def project(q,t,L,du):
    # du in mm from the individual candidate.
    p=t+L[:,2]*(.001*du)
    y=(t[:,None]*q+L[:,:2]*(.001*du[:,None]))/p[:,None]
    return y,p
class Edge:
    def __init__(self,n,idx,b,J,axial,shift,tminus,at):
        assert idx.ndim==2 and idx.shape[1]==5 and b.shape==idx[:,1:].shape
        assert idx.min()>=0 and idx.max()<n and at.numel()==n
        assert b.dtype==J.dtype==torch.float64 and torch.isfinite(J).all()
        assert ((b.sum(1)-1.).abs()<1.e-11).all() and b.min()>=0
        self.n=n;self.idx=idx;self.b=b;self.at=at.flatten().double()
        self.J=J;self.axial=axial;self.shift=shift;self.tminus=tminus
        self.w=.5/(J.square()+b.square().sum(1))
        order=torch.argsort(idx.flatten(),stable=True)
        self.order=order
        count=torch.bincount(idx.flatten(),minlength=n)
        self.count=count;assert count.sum()==idx.numel()
        self.init("Joint")
    def init(self,method):
        assert method in METHODS[1:]
        self.split=method=="Split"
        self.j=self.axial if method=="Flat" else self.J
        self.a=torch.cat((self.j[:,None],-self.b),1)
        r=self.residual(self.at)
        self.diag=self.reduce(self.w[:,None]*self.a.square())
        self.rhs=self.system(self.at)-self.adjoint(r*self.w)
        assert torch.isfinite(self.rhs).all()
        return self
    def reduce(self,x):
        return torch.segment_reduce(x.flatten()[self.order],"sum",lengths=self.count)
    def adjoint(self,r):
        return self.reduce(r[:,None]*self.a)
    def residual(self,x):
        y=x.flatten()[self.idx]
        return self.tminus+self.j*(y[:,0]-self.shift)-(self.b*y[:,1:]).sum(1)
    def system(self,x):
        prod=x.flatten()[self.idx]*self.a
        if not self.split:return self.adjoint(self.w*prod.sum(1))
        r=prod[:,1:].sum(1)
        out=torch.cat((self.a[:,:1]*prod[:,:1],self.a[:,1:]*r[:,None]),1)
        return self.reduce(out*self.w[:,None])
    def energy(self,x):
        y=(x.flatten()-self.at)[self.idx]*self.a;r=self.residual(self.at)
        if not self.split:return .5*(self.w*(r+y.sum(1)).square()).sum()
        return .5*(self.w*((r+y[:,0]).square()+(r+y[:,1:].sum(1)).square())).sum()
def tests(device="cpu"):
    # Explicit camera derivative and dense exact solution, including zero degree vertices.
    torch.manual_seed(460610)
    m=147;h=9;w=11;n=3*h*w
    def gen(*size):return torch.rand(*size,device=device,dtype=torch.double)
    k=torch.arange(m,device=device);i=k%3;j=(i+1+(k//3)%2)%3
    origin=i*h*w+(k*7+9)%(h*w-1)
    q=torch.stack(((k*7)%(w-1),(k*3+1)%(h-1)),1).double()+.1+.8*gen(m,2)
    t=.5+gen(m);L=torch.cat((100.*(gen(m,2)-.5),.8+.4*gen(m,1)),1)
    z=.7+gen(n)*.013
    ids,b,bx,by=shape(q,h,w);ids+=j[:,None]*(h*w)
    idx=torch.cat((origin[:,None],ids),1);c=z[ids]
    J=slope(q,t,L,c,bx,by)
    def test3(du):
        p,d=project(q,t,L,du)
        # Bilinear interpolation evaluated independently with the library routine.
        im=z.reshape(3,h,w)
        uv=(2*(p+.5)/p.new_tensor([w,h])-1.).reshape(1,1,-1,2)
        v=torch.nn.functional.grid_sample(im[None],uv,align_corners=False)[0,j,0,k]
        return d-v
    e=gen(m)*0.+1.e-4
    fd=(test3(e)-test3(-e))*(500./e)
    jac=float((J-fd).abs().max())
    assert jac<1.e-7,(jac,J.abs().max())
    shift=gen(m)*20.-10.;gap=gen(m)*2.-1.;u=gen(n)*2.-1.
    e=Edge(n,idx,b,J,L[:,2],shift,gap,u)
    grad=None;diag=None;out=[]
    for method in METHODS[1:]:
        e.init(method)
        A=gen(m,n)*0.;A[k[:,None],idx]=e.a
        Wa=A*e.w[:,None];H=A.T@Wa
        if method=="Split":
            P=gen(m,n)*0.;P[k,origin]=e.j;Q=A-P
            H=P.T@(P*e.w[:,None])+Q.T@(Q*e.w[:,None])
        g=Wa.T@e.residual(u)
        if method=="Joint":grad=g;diag=e.diag.clone()
        if method=="Split":
            assert torch.equal(diag,e.diag) and (g-grad).abs().max()<1.e-12
            assert (e.system(u)-e.rhs-grad).abs().max()<1.e-12
        x=gen(n).requires_grad_()
        analytic=e.system(x)-e.rhs
        auto=torch.autograd.grad(e.energy(x),x)[0]
        b0=H@u-g
        p=gen(m)
        adj=(A.T@p-e.adjoint(p)).abs().max()
        coeff=max(float((H@x-e.system(x)).detach().abs().max()),float((e.rhs-b0).abs().max()),
             float((e.diag-H.diag()).abs().max()),float((analytic-auto).detach().abs().max()),float(adj))
        R=H+.004*torch.eye(n,device=device,dtype=x.dtype)
        sol=torch.linalg.solve(R,b0)
        err=float((e.system(sol)+.004*sol-e.rhs).abs().max())
        eig=float(torch.linalg.eigvalsh(R).min())
        assert coeff<1.e-10 and err<1.e-10 and eig>.0039999999
        out.append(dict(method=method,jac=jac,gradient=coeff,residual=err,eigen=eig))
    return out
