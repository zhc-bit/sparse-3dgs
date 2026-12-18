"""Offline CPU fixtures for the R43 real basis, local solver and interpolation control."""
import io,json,math
import numpy as np
import torch
from torch.nn.functional import normalize
from . import r43_points as sh,r43_linear as m

def assert_max(err,upper):
    if not (float(err)<=upper):raise AssertionError((float(err),upper))
def fixture(N,L,device='cpu',dtype=torch.float32):
    r=lambda *a:torch.rand(a,device=device,dtype=dtype)
    X=r(N,3)
    return dict(xyz=X,quat=normalize(r(N,4),dim=1),scale=r(N,2)+.01,
        reference=r(N)+.001,axis=r(N,2)*.85,color=r(N,3),coeff=r(N,sh.width(L),3)-.5,
        origin=r(N,sh.width(L))-.5)
def addition():
    x,y=[normalize(torch.randn(5051,3,dtype=torch.float64),dim=-1) for _ in range(2)]
    x[:3]=torch.eye(3);y[:3]=torch.eye(3)
    c=(x*y).sum(-1)
    leg=[torch.ones_like(c),c,(3*c*c-1)*.5,(5*c**3-3*c)*.5]
    errors=[]
    for l,p in enumerate(leg):
        b=sh.band(x,l)
        assert b.shape==(len(c),2*l+1)
        e=max(float((b.square().sum(-1)-1.).abs().max()),float(((b*sh.band(y,l)).sum(-1)-p).abs().max()))
        assert_max(e,1e-12);errors.append(e)
    # Small cone RKHS distance should be L times the SH1 tangent metric.
    d=torch.tensor([[0.,0.,1.],[math.sin(1.e-4),0.,math.cos(1.e-4)]],dtype=torch.float64)
    for L in (1,2,3):
        B=sh.design(d,L);s=((B[1]-B[0]).square()/m.penalty(B,L)).sum()
        assert_max(abs(float(s)*.035/1.e-8-L),8.e-8)
    return errors

def solver(L,lam):
    N=193
    d=normalize(torch.randn(N,3,3,dtype=torch.float64),dim=2)
    d[:13,1:]=d[:13,0:1];d[13:35,2]=d[13:35,0]
    v=torch.rand(N,3,dtype=d.dtype)*1.7
    v[:8]=0.;v[8:29,0]=0.;v[29:55,:2]=0.;v[60:76,1]=1e-10
    z=m.prepare(d,v,L,lam,batch=27)
    U=z['U'];R=z['reg']
    H=torch.diag(R)[None]+torch.bmm(U.transpose(1,2),v[:,:,None]*U)
    eig=torch.linalg.eigvalsh(torch.bmm(U.transpose(1,2),v[:,:,None]*U)/
        torch.sqrt(R[None,:,None]*R[None,None,:])).flip(1)
    e0=(eig[:,:2]-z['eig']).abs().max()
    assert_max(e0,3e-9);assert_max(eig[:,2:].abs().max(),3e-10)
    assert_max((z['eff']-(eig/(1.+eig)).sum(1)).abs().max(),4.e-10)
    T=torch.randn(N,sh.width(L),3,dtype=d.dtype)
    errors=[]
    for j in range(5):
        # Include nonzero residuals for v=0, to stress the algebraic identity.
        r=torch.randn(N,3,3,dtype=d.dtype)
        g=R[None,:,None]*T+torch.bmm(U.transpose(1,2),r)
        left=T-torch.linalg.solve(H,g)
        y=torch.bmm(U,T)
        new,b=m.advance(z,y,r);right=m.recover(z,b,batch=23)
        e=max(float((right-left).abs().max()),float((new-torch.bmm(U,left)).abs().max()))
        assert_max(e,2.e-8)
        T=left;errors.append(e)
    return max(errors)

def serialization():
    errors=[]
    for L in (0,1,2,3):
        a=fixture(613,L)
        f=io.BytesIO();meta=sh.encode(f,a);f.seek(0);b=sh.tensors(sh.read(f),'cpu')
        assert all(torch.equal(a[k],b[k]) for k in a)
        g=io.BytesIO();sh.encode(g,a,True,meta['geometry']);g.seek(0)
        y=sh.tensors(sh.read(g,a),'cpu');assert all(torch.equal(a[k],y[k]) for k in a)
        wrong=dict(a,xyz=a['xyz']+.00001)
        g.seek(0)
        try:sh.read(g,wrong)
        except ValueError as e:assert 'metadata' in str(e)
        else:raise AssertionError('geometry mismatch accepted')
        if L==1:
            g=io.BytesIO();np.savez(g,**{k:v.numpy() for k,v in a.items()});g.seek(0)
            old=sh.tensors(sh.read(g),'cpu');assert all(torch.equal(a[k],old[k]) for k in a)
        dirs=normalize(torch.randn(len(a['xyz']),3),dim=1)
        err=(sh.raw(a,dirs)-sh.raw(sh.fold(b),dirs)).abs().max()
        assert_max(err,1.e-5);errors.append(float(err))
    return errors
def extension(device='cpu'):
    n=6278;dirs=normalize(torch.randn((n,3,3),device=device),dim=-1)
    dirs[:173,1]=dirs[:173,0]
    dirs[173:323,1]=normalize(dirs[173:323,0]+1.e-6*dirs[173:323,1],dim=1)
    v=torch.rand(n,3,device=device);v[323:386,2]=0.
    check=normalize(torch.randn((n,3),device=device),dim=-1)
    records=[]
    for L,to in [(1,3),(3,1)]:
        a=fixture(n,L,device=device)
        y,ok,err=m.cross(dirs,v,a,to,batch=601)
        assert not ok[:386].any() and ok.float().mean()>.8
        gap=(sh.raw(a,check)-sh.raw(y,check)).abs()
        assert_max(gap[~ok].max(),1e-5)
        assert float(gap[ok].mean())>.001
        records.append([L,to,int(ok.sum()),float(err),float(gap[ok].mean())])
    return records
def run():
    torch.set_num_threads(2)
    torch.manual_seed(43601);np.random.seed(43601)
    print(json.dumps(dict(addition=addition(),solve=[solver(L,lam) for L,lam in
        [(1,.035),(2,.035),(3,.035),(1,.035/2),(1,.035/3)]],reload=serialization(),
        cross=extension(),torch=torch.__version__,numpy=np.__version__),sort_keys=True))
if __name__=='__main__':run()
