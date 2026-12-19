"""R44C2 reference greedy comparisons without data files."""
import numpy as np
from . import r44_margin as M,r44_front as f
class Brute:
    def __init__(self,x):self.x=x
    def query_ball_point(self,p,r):
        if p.ndim==2:return [self.query_ball_point(u,r) for u in p]
        return np.flatnonzero(np.linalg.norm(self.x-p,axis=1)<=r)
def exhaustive(data,px,active,phys,t,cap):
    used=set();ray=set();cell=set();order=[]
    for _ in range(cap):
        rank=[]
        for i in np.flatnonzero(active&(t>=0)):
            if data['id'][i] in used:continue
            v=set(px[i]) - {-1}
            rank.append((-len(v-ray),-int(phys[i] not in cell),int(data['id'][i]),int(data['kind'][i]),int(i)))
        if not rank or min(rank)[0]==0:break
        a,b,parent,k,i=min(rank);used.add(parent)
        ray.update(set(px[i])-{-1});cell.add(phys[i]);order.append([i,-a,-b])
    return order
def test():
    rng=np.random.default_rng(4733)
    for j in range(40):
        n=96
        X=np.round(rng.uniform(-.045,.045,(n,3)),3);X[:5]=X[0]
        px=np.full((n,72),-1,'i4');r=rng.integers(0,7,(n,8))
        px[:,:8]=np.where(r>=3,r+np.arange(8)*100,-1)
        px[1]=px[0];ids=np.repeat(np.arange(n//3),3);kind=np.tile(np.arange(3),n//3)
        h=dict(x=X,id=ids,kind=kind,radius=rng.uniform(.001,.006,n),legal=rng.random(n)<.86,visible=px.T>=0)
        active,p,rep=M.tokens(h,px,f)
        ts,ct,steps=M.centers(h,px,active,p,rep,f,Brute)
        q=M.distribute(h,px,active,p,ts,35)
        assert q.tolist()==exhaustive(h,px,active,p,ts,35)
        flag=np.zeros(n,bool);flag[q[:,0]]=True
        assert f.verify(h,ts,ct,flag)
        assert np.array_equal(M.distribute(h,px,active,p,ts,3),q[:3])
        orig,c,sel,_=f.assign(h,Brute)
        h.update(task=orig,centres=c,chosen=sel)
        base=M.baseline_order(h)
        assert set(base)==set(np.flatnonzero(sel))
        M.stats(h,px,p,flag,q,base,f)
        assert len(steps)==len(ct)
        if j==0:
            u=M.bins(np.array([0,3,4,671]),np.array([0,1,4,503]),71)
            assert u[0]==u[1] and u[2]==u[0]+169 and u[3]==M.TOTAL-1
    seen=[];items=[(np.array([7,8]),np.array([0])),(np.array([7,8]),np.array([1]))]
    chosen=M.lazy([0,1],items.__getitem__,lambda i:False,seen.append,[2,1],[1,1],3,1)
    assert seen==[1] and chosen.tolist()==[[1,2,1]]
    print('PASS margin2 exact greedy, exclusions, identical projections, boundaries, budget prefixes, 40 synthetic scenes')
if __name__=='__main__':test()
