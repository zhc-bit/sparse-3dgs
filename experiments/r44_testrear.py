"""Synthetic CPU tests: fixed physical identities, screens, releases and replay."""
import numpy as np, torch
from . import r44_backlayer as B
def test():
    torch.manual_seed(601);torch.set_num_threads(2)
    for size in (0,1,7,25401,50803):
        q=torch.rand(size,dtype=torch.float64)
        for p in (torch.zeros(size),torch.ones(size),torch.rand(size)):
            for s in (q,q*0,q*0+1):
                f=B.controls(p,s,24,B.CONTROLS)
                assert torch.equal(f['Local'],B.controls(p,s,24,('Local',))['Local'])
                assert torch.equal(f['Static'],p)
                assert all(y.shape==(size,) and (y>=p).all() and (y<=1).all() for y in f.values())
                assert all(abs(float((f['Local'].double()-f[k].double()).sum()))<.005 for k in ['Mean','Shuffle'])
                assert torch.equal(f['Shuffle'],B.controls(p,s,24,B.CONTROLS)['Shuffle'])
                if (s==0).all():assert all(torch.equal(p,t) for t in f.values())
    print('BACK44 total, null, deterministic, saturated, empty releases pass 45')
    for size in (0,1,91):
        xyz=torch.randn(size,3);xyz[:,2]=1.
        layer=(xyz,torch.randn(size,4),torch.rand(size,2),torch.rand(size,3),torch.full((size,1),.86))
        x=dict(layer=layer,base=torch.rand(size),row=torch.arange(size)*2+4,ix=torch.arange(size),
               proxy=(xyz.double()*.4)[None].expand(3,-1,-1).contiguous(),f=510.,scan=37)
        raw=B.payload(x);y=B.restore(raw,'cpu')
        assert B.L.digest(B.payload(y))==B.L.digest(raw)
        assert torch.equal(B.par.curve36(B.chord(y,torch.zeros(3,dtype=torch.float64)),1.),torch.zeros(size,dtype=torch.float64))
        uid=B.table(123,raw['row']).ids
        np.testing.assert_array_equal(uid['uid'][123:],raw['row']+123)
        assert (uid['layer'][123:]==3).all() and (uid['parent']==-1).all()
        G=tuple(torch.cat([a.new_ones((1,)+a.shape[1:]),a]) for a in layer)
        v=B.combine(G,x,x['base'])
        for j in range(5):assert torch.equal(v[j][:size+1],G[j])
        if size:assert (v[4][size+1:,0]==.86*x['base']).all()
    print('BACK44 reversible IDs, layer, source null pass')
    pkg=dict(ptr=torch.tensor([0,0,2,3,5,6],dtype=torch.int32),
             ids=torch.tensor([0,1,2,1,3,4],dtype=torch.int32),
             z=torch.tensor([500.,505.,495.,490.,558.,300.]))
    ids=torch.tensor([-1,0,0,1,2])
    z=torch.tensor([0.,.5,.5,.55,.6])
    m,s=B.screen(pkg,ids,z,torch.tensor([True,True,False]),5)
    assert m.tolist()==[True,True,True,False,False] and s['conflict']==3 and s['free']==1
    t,u,c=B.touched(pkg,2,np.array([1,1,0,1,1],bool),3)
    assert t.tolist()==[False,True,True] and u==2 and c==2
    print('BACK44 footprint boundary, conflict IDs and missing attribution pass')
if __name__=='__main__':test()
