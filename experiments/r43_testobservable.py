"""Independent primal/reference checks on synthetic points before the R43E fit."""
import unittest,torch
from . import r43_observable as a,r43_linear as b,r43_points as sh

def fixture(n=84):
    g=torch.Generator().manual_seed(601)
    rand=lambda *s:torch.rand(s,dtype=torch.float64,generator=g)
    d=torch.nn.functional.normalize(rand(n,3,3)-.5,dim=-1)
    d[4]=d[4,0].clone()
    d[5]=torch.nn.functional.normalize(d[5,0].clone()+1.e-8*rand(3,3),dim=-1)
    d[6,2]=d[6,1]
    v=rand(n,3)**3*7.
    v[:4]=v.new_tensor([[0,0,0],[0,.4,0],[.6,1.2,0],[.1,0.,.2]])
    v[7]=v.new_tensor([1.e-5,1.e2,.3])
    return d,v,rand(n,3,3)-.5

def explicit(d,v,L,mode,factor):
    # Build D x D positive definite matrices and invert them with a direct
    # solver. No calls to the low-rank implementation or 3x3 inverse.
    B=sh.design(d,L)
    origin=(B*v.unsqueeze(2)).sum(1)/v.sum(1,keepdim=True).clamp_min(1.e-12)
    U=B-origin[:,None]
    D=U.shape[-1]
    lam=d.new_tensor([.035*l*(l+1)/2. for l in range(1,L+1) for _ in range(2*l+1)])
    X=v.sqrt().unsqueeze(2)*U/lam.sqrt()
    if mode.startswith('Axis'):
        w,Q=torch.linalg.eigh(X.transpose(1,2)@X)
        vals=1./(a.EPS+w.clamp_min(0.)/(1.+w.clamp_min(0.)))
        S=Q@torch.diag_embed(vals)@Q.transpose(1,2)
    elif mode.startswith('Band'):
        R=[]
        for l in range(1,L+1):
            eig=torch.linalg.svdvals(X[:,:,(l*l-1):((l+1)**2-1)]).square()
            z=1./(a.EPS+.5*(eig/(1.+eig)).sum(1))
            R.extend([z]*(2*l+1))
        S=torch.diag_embed(torch.stack(R,1))
    else:S=torch.eye(D,dtype=d.dtype)[None]
    return U,S*lam.sqrt()[:,None]*lam.sqrt()[None,:]/factor

def compare(L,mode):
    d,v,r=fixture();A=a.prepare(d,v,L,mode,chunk=13)
    U,R=explicit(d,v,L,mode,A['factor'])
    H=U.transpose(1,2)@(v[:,:,None]*U)
    B=torch.linalg.solve(R+H,U.transpose(1,2)@r)
    check=torch.testing.assert_close
    check(A['U'],U,atol=1.e-13,rtol=1.e-13)
    check(a.recover(A,r),B,atol=5.e-9,rtol=5.e-9)
    check(A['H']@r,U@B,atol=5.e-9,rtol=5.e-9)
    check(a.penalty(A,B,chunk=12),(B*(R@B)).sum(),atol=2.e-8,rtol=2.e-10)
    check(A['eff'],torch.linalg.solve(R+H,H).diagonal(dim1=-2,dim2=-1).sum(1),atol=5.e-9,rtol=5.e-9)
    if mode.endswith('Eq'):assert A['rel']<1.e-8
    assert A['eff'][:2].abs().max()<1.e-10
    source=v[:,:,None]*r
    assert (a.recover(A,source)[:2].abs().max()<1.e-10)
    assert (a.recover(A,source)[4].abs().max()<1.e-10)
    return max(float((a.recover(A,r)-B).abs().max()),float((A['H']@r-U@B).abs().max()))

class TestSpectral(unittest.TestCase):
    def test_primal(self):
        worst=max(compare(L,m) for L in (1,3) for m in ('Fixed',*a.MODES))
        print('PRIMAL43E MAX',worst,flush=True)
    def test_invariance(self):
        d,v,r=fixture(20)
        V=torch.tensor([[.8,0.,.6],[0.,1.,0.],[-.6,0.,.8]],dtype=d.dtype)
        idx=[2,0,1];p=torch.tensor([.4,.2,.3],dtype=d.dtype);p/=p.norm()
        for L in (1,3):
            for mode in a.MODES:
                A=a.prepare(d,v,L,mode,chunk=5)
                B=a.prepare((d@V)[:,idx],v[:,idx],L,mode,chunk=12)
                x=a.recover(A,r);y=a.recover(B,r[:,idx])
                test=lambda point,obj,t:((sh.design(point,L)-obj['origin'])[:,:,None]*t).sum(1)
                torch.testing.assert_close(test(p,A,x),test(p@V,B,y),atol=5.e-8,rtol=1.e-8)
                torch.testing.assert_close((A['H']@r)[:,idx],B['H']@r[:,idx],atol=1.e-8,rtol=1.e-8)
    def test_collapse(self):
        d,v,r=fixture()
        for L in (1,3):
            A=a.prepare(d,v,L,'Fixed')
            G=b.prepare(d,v,L)
            for k in ('U','H','eff'):torch.testing.assert_close(A[k],G[k],atol=2.e-10,rtol=2.e-10)
            torch.testing.assert_close(a.recover(A,r),b.recover(G,r),atol=2.e-10,rtol=2.e-10)
    def test_fp32(self):
        d,v,r=fixture(1024)
        for L in (1,3):
            for m in a.MODES:
                A=a.prepare(d.float(),v.float(),L,m,chunk=119)
                X,h=b.advance(A,r.float()*0.,r.float()*v.float().unsqueeze(2))
                T=a.recover(A,h)
                assert torch.isfinite(T).all() and (A['U']@T-X).abs().max()<5.e-4
                z=a.diagnostics(A,v.sum(1))
                if m.endswith('Eq'):assert z['relative_df']<1.e-5
    def test_empty(self):
        d,v,r=fixture(16);v.zero_()
        for m in a.MODES:
            A=a.prepare(d,v,3,m)
            assert A['factor']==1 and A['eff'].abs().max()==0.
            assert a.recover(A,r*0.).abs().max()==0.
    def test_training(self):
        from . import r43_testfit as fixture43,r43_obsrun as runner,r43_fitter as fit
        torch.set_num_threads(1)
        c,S=fixture43.fixture(torch.float64)
        d,v=fit.source_mapping(S)
        old={};out={}
        def classic(t,x,*rest):old[t]=x
        def save(t,x,*rest):out[t]=x
        for L in (1,3):
            hist,_,_=fit.run('SH'+str(L),S,c,fixture43.op,classic,steps=(24,))
            trace,_,_=runner.run('Fixed'+str(L),S,c,fixture43.op,save)
            for key in ('coeff','color','origin'):
                torch.testing.assert_close(out[24][key],old[24][key],atol=1.e-9,rtol=1.e-8)
            self.assertAlmostEqual(hist[-1]['obj'],trace[-1]['obj'],places=11)
        worst=0.;worstcoef=0.
        for method,(kind,L) in a.METHODS.items():
            rows,_,diag=runner.run(method,S,c,fixture43.op,save,(24,96,384))
            u,R=explicit(d,v,L,kind,diag['factor'])
            system=[];rhs=[]
            for i,m in enumerate(S[0]):
                M=m['W'];scale=m['weight']**.5
                basis=torch.cat([c[:,:1]*0+1,u[:,i%3]],1)
                system.append((M[:,:,None]*basis[None]).flatten(1)*scale)
                rhs.append((m['y'].reshape(-1,3)-M@c)*scale)
            Z=torch.cat(system);y=torch.cat(rhs)
            Q=torch.block_diag(*[torch.block_diag(c.new_tensor([[.035]]),Ri) for Ri in R])
            x=torch.linalg.solve(Z.T@Z+Q,Z.T@y)
            exact=float(((Z@x-y).square().sum()+(x*(Q@x)).sum())/(3*3*81))
            fit384=out[384];actual=torch.cat([(fit384['color']-c)[:,None],fit384['coeff']],1).flatten(0,1)
            delta=float((x-actual).abs().max())
            worst=max(worst,abs(exact-rows[-1]['obj']));worstcoef=max(worstcoef,delta)
            self.assertLess(abs(exact-rows[-1]['obj']),2.e-11)
            self.assertLess(delta,2.e-4)
            self.assertEqual([r['selected'] for r in rows],[r['step'] for r in rows])
        print('FIT43E PRIMAL MAX',worst,worstcoef,flush=True)
if __name__=='__main__':unittest.main()
