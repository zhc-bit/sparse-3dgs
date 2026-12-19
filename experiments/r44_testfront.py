"""Registration, boundaries, null, merging and deterministic action alternatives."""
import torch
import numpy as np
from . import r44_front as f
class Direct:
    def __init__(self,x):self.x=x
    def query_ball_point(self,y,r):
        if y.ndim!=1:return [self.query_ball_point(p,r) for p in y]
        return list(np.flatnonzero(np.linalg.norm(self.x-y,axis=1)<=r))
def tests(tree=Direct):
    # 8 independent 2x2 neighbourhoods.
    z=torch.full((2,16),.5,dtype=torch.float64)
    op=torch.full_like(z,.95);ids=torch.arange(32).reshape(2,16)
    s2=torch.ones(32,dtype=torch.bool);s3=s2.clone()
    p=torch.tensor([[2.*j+.1,.2] for j in range(8)])
    p[0,0]=-.01
    ids[0,2]=-1;z[0,2]=0.
    q=torch.full((8,),.600,dtype=torch.float64)
    q[2]=.504999;q[7]=.50501
    z[1,7]=.50601;op[1,9]=.8499
    s2[11]=False;s3[11]=False;s3[13]=False
    out,*_=f.front(p,q,dict(z=z,id=ids,alpha=op),s2,s3)
    assert out.tolist()==list(range(8)),out
    counter=0
    for seed in range(36):
        g=np.random.default_rng(440002+seed)
        m=(0,1,4,80,199,500)[seed%6]
        group=g.uniform(-.090,.090,(m,3))
        x=np.vstack([group,group+[0.,0.,.004],group+[0.,0.,.015]])
        valid=g.random(3*m)>.25
        visible=(g.random((72,3*m))>.35)&valid[None]
        if seed%11==0:visible[:]=False
        a=dict(x=x,legal=valid,strict=np.ones(3*m,bool),visible=visible,radius=g.uniform(.001,.017,3*m),
             kind=np.repeat([0,1,2],m),id=np.tile(np.arange(m),3),cap=(17 if seed%2 else f.CAP))
        t,ii,sel,report=f.assign(a,tree)
        assert f.verify(a,t,ii,sel)
        legal=f.legal_bands(dict(a,task=t,chosen=sel));assert legal.shape==(5,3*m)
        edges=f.exclusions(a['id'],t,a['kind'])
        assert len(edges)==sum(x*(x-1)//2 for x in np.bincount(a['id'][t>=0]))
        assert not (sel[edges].all(1)).any() and sel.sum()<=a['cap']
        t2,c2,j2,r=f.assign(a,Direct)
        assert np.array_equal(t,t2) and np.array_equal(ii,c2) and np.array_equal(sel,j2) and len(report)==len(r)
        if not m or not visible.any():assert not len(ii)
        counter+=len(ii)
    print('TASKCHECK44',8,36,counter)
if __name__=='__main__':tests()
