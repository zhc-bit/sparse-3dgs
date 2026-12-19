"""Synthetic controls for incremental angular recovery. No scans or evaluation."""
import unittest,torch,numpy as np
from . import r43_gated as g,r43_testfit as f,r43_points as sh,r43_fitter as opt
from .r43_testobservable import explicit
class Check(unittest.TestCase):
    def test_geom(self):
        k=np.array([[100.,0,4],[0,100,4],[0,0,1]])
        z=np.ones((9,9));a=z.copy()
        X=np.array([[0.,0.,1.],[0.,0.,1.002],[0.,0.,1.004],[.04,0.,1.],[0.,0.,-2.]])
        check=lambda:g.consistent(X,k,np.eye(4),z,a)
        np.testing.assert_array_equal(check(),[True,True,False,False,False])
        a[4,4]=.84;assert not check().any()
        a[4,4]=.9;z[5,5]=.993;assert not check().any()
        z[5,5]=0;assert not check().any()
    def test_strata(self):
        n=100;v=np.ones((n,2,3));geom=np.ones((n,3),bool)
        r=np.zeros_like(v);r[:50,:,:]=[-.1,.2,-.1];r[:,1]+=.12
        d=np.repeat(np.eye(3)[None],n,axis=0)
        geom[1,1]=False;r[2,1]*=-1;v[3,1,1]=.001;v[4]=0
        r[5,0]*=3;r[6,1]*=.0001
        M,s,b=g.classify(r,v,d,geom)
        assert s['G']==97 and s['D']==44 and len(b)==1
        assert s['D']==M['M'].sum()==M['R'].sum() and M['D'][0]
        assert not M['D'][1:7].any()
        for order in [[1,2,0],[0,2,1]]:
            w,*_=g.classify(r[:,::-1,order],v[:,::-1,order],d[:,order,:],geom[:,order])
            for k in M:np.testing.assert_array_equal(M[k],w[k])
        assert not g.classify(r*0,v,d,geom)[0]['D'].any()
    def test_project(self):
        c,S=f.fixture(torch.float64);views=S[0];b=opt.basis(c,torch.zeros(len(c),3,3,dtype=c.dtype),S[2])
        y,v=g.signals(views,b,f.op)
        for i,m in enumerate(views):
            W=m['W'];R=m['y'].reshape(-1,3)-W@c
            X=(W.T@R)@c.new_tensor([.2126,.7152,.0722])
            z=X/W.sum(0).clamp_min(1.e-12)
            np.testing.assert_allclose(z.numpy(),y[:,i//3,i%3],atol=1.e-12)
    def test_increment(self):
        torch.set_num_threads(1)
        c,S=f.fixture(torch.float64)
        d,v=opt.source_mapping(S)
        base=opt.basis(c,torch.randn((len(c),3,3),dtype=c.dtype)*.002,S[2])
        mask=np.arange(len(c))%3!=1;out={}
        def save(t,x,*args):out[t]=x
        mx=0.;dx=0.
        for method in ['D1','D3','DHigh3','DBand3','DAxis3']:
            _,L,mode=g.ARMS[method]
            rows,_,q=g.run(method,S,base,mask,f.op,save,(24,384))
            U,R=explicit(d[mask],v[mask],L,mode,1.)
            if mode=='High':U[:,:,:3]=0.
            rhs=[];blocks=[]
            for i,m in enumerate(S[0]):
                W=m['W'];s=m['weight']**.5
                blocks.append((W[:,mask,None]*U[None,:,i%3]).flatten(1)*s)
                rhs.append((m['y'].reshape(-1,3)-W@sh.raw(base,m['d']))*s)
            Z=torch.cat(blocks);y=torch.cat(rhs);Q=torch.block_diag(*R.expand(int(mask.sum()),-1,-1))
            x=torch.linalg.solve(Z.T@Z+Q,Z.T@y)
            exact=float(((Z@x-y).square().sum()+(x*(Q@x)).sum())/(3*3*81))
            delta=out[384]['coeff'].clone();delta[:,:3]-=base['coeff']
            assert torch.count_nonzero(delta[~mask])==0
            if mode=='High':assert torch.count_nonzero(delta[:,:3])==0
            mx=max(mx,float((x-delta[mask].flatten(0,1)).abs().max()))
            dx=max(dx,abs(exact-rows[-1]['obj']));assert rows[-1]['obj']<rows[0]['obj']
        print('EXACT43F',dx,mx)
        self.assertLess(dx,2.e-11);self.assertLess(mx,2.e-4)
        rows,_,q=g.run('D3',S,base,mask&False,f.op,save)
        assert q['active']==0 and q['params']==0
        assert torch.equal(base['coeff'],out[24]['coeff'][:,:3])
if __name__=='__main__':unittest.main()
