"""Binary optimization over ordered face prefixes with an immutable witness.

A ray can earn its nonnegative reward iff ALL distinct blockers before its
witness have been removed. Removing a blocker pays its cost only once across
all rays. Holds for a fixed chain library, protected endpoints and additive
costs. It is not an exact solution to arbitrary mesh fitting.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order

def incidence(nr,nf,rows,faces):
    rows,faces=np.asarray(rows,'i8'),np.asarray(faces,'i8')
    if len(rows)!=len(faces):raise ValueError()
    h=csr_matrix((np.ones(len(rows),np.int32),(rows,faces)),shape=(nr,nf))
    h.data[:]=1
    return h
def solve(weights,costs,rows,faces,locks=None,method='closure'):
    w=np.asarray(weights,np.int64);price=np.asarray(costs,np.int64)
    if np.any(w<0) or np.any(price<0):raise ValueError('Expected nonnegative rewards and prices')
    banned=np.zeros(len(price),bool) if locks is None else np.asarray(locks,bool)
    if banned.shape!=price.shape:raise ValueError()
    H=incidence(len(w),len(price),rows,faces)
    counts=np.diff(H.indptr)
    possible=(H@banned.astype('i4')==0)&(counts>0)&(w>0)
    R=np.flatnonzero(possible)
    A=H[R]
    C=np.unique(A.indices)
    active=A[:,C]
    n,m=active.shape
    chosen=np.zeros(len(price),bool)
    value=0
    w64=w[R]
    if n:
        if method=='closure':
            # One vertex per valid optical chain and per used triangle.
            # +w for completing a chain, -price for making a triangle passable.
            s=n+m;t=s+1
            i,j=active.nonzero()
            bound=int(w64.sum())+1
            if bound>=2**31-1:raise OverflowError('Bound outside integer capacities')
            a=np.r_[np.full(n,s),i,np.arange(n,n+m)]
            b=np.r_[np.arange(n),n+j,np.full(m,t)]
            cap=np.r_[w64,np.full(len(i),bound),np.minimum(price[C],bound)]
            G=csr_matrix((cap.astype('i4'),(a,b)),shape=(t+1,t+1))
            flow=maximum_flow(G,s,t,method='dinic')
            residual=(G-flow.flow).tocsr()
            residual.eliminate_zeros()
            ids=breadth_first_order(residual,s,directed=True,return_predecessors=False)
            L=np.zeros(t+1,bool);L[ids]=True
            if L[t]:raise ValueError('Sink still reachable')
            chosen[C]=L[n:n+m]
            value=int(w64.sum())-int(flow.flow_value)
        elif method=='independent':
            # Independent linear surrogate. Split a chain's reward among the blockers.
            score=active.T@(w64/counts[R])
            chosen[C]=score>price[C]
        elif method=='single':
            score=active.T@(w64*(counts[R]==1))
            chosen[C]=score>price[C]
        elif method=='union':
            chosen[C]=True
        elif method=='greedy':
            # Accept a chain in descending reward-per-initial-cost order when
            # the remaining price is cheaper than its reward.
            net=active@price[C]
            take=np.zeros(m,bool)
            for r in np.argsort(-w64/(1.+net),kind='stable'):
                js=active.indices[active.indptr[r]:active.indptr[r+1]]
                extra=js[~take[js]]
                if price[C[extra]].sum()<w64[r]:take[extra]=True
            chosen[C]=take
        else:raise ValueError(method)
    done=possible & ((H@chosen.astype('i4'))==counts)
    gain=int(w[done].sum());cost=int(price[chosen].sum())
    if np.any(chosen&banned):raise AssertionError('Lock broken')
    if method=='closure' and gain-cost!=value:raise ValueError((value,gain,cost))
    return chosen,done,dict(eligible=n,active=m,selected=int(chosen.sum()),done=int(done.sum()),
                   multi=int((possible&(counts>1)).sum()),multi_done=int((done&(counts>1)).sum()),
                   reward=gain,price=cost,objective=gain-cost)
def stress():
    from itertools import product
    rng=np.random.default_rng(231)
    count=0;different=0
    for nf in range(1,9):
        masks=np.array(list(product([0,1],repeat=nf)),dtype='i4')
        for _ in range(42):
            n=int(rng.integers(1,14))
            H=(rng.random((n,nf))<.4).astype('i4')
            w=rng.integers(0,16,n);price=rng.integers(0,18,nf)
            bans=rng.random(nf)<.09
            i,j=np.nonzero(H)
            x,z,d=solve(w,price,np.repeat(i,2),np.repeat(j,2),bans)
            L=masks[(masks@bans.astype('i4'))==0]
            best=(((L@H.T==H.sum(1))&(H.sum(1)>0))@w-L@price).max()
            assert d['objective']==best and not np.any(x&bans)
            for m in ['independent','single','union','greedy']:
                candidate=solve(w,price,i,j,bans,m)[2]
                assert candidate['objective']<=best
                if m=='independent':different+=candidate['objective']<best
            count+=1
    d=solve([5,5],[6,1,1],[0,0,1,1],[0,1,0,2])[2]
    assert d['done']==2 and d['objective']==2
    assert solve([5,5],[6,1,1],[0,0,1,1],[0,1,0,2],method='independent')[2]['done']==0
    print('PASS exhaustive integer chains',count,'independent suboptimal',int(different),'shared blocker',d)
if __name__=='__main__':stress()

