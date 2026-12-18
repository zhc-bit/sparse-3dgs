"""Signed first-crossing credits for paired parent -> two-child replacements.
Coverage proxy only. Excludes no-change players from the arithmetic, retaining
the order induced by 16 global permutations. Does not choose or score views.
"""
import numpy as np
from dataclasses import dataclass
from itertools import permutations
import math
R=16
UNIT=1<<24
THRESH=int(round(math.log(2)*UNIT))
EPS=np.float32(1/255.)
NAMES=('Append','Gain','Loss')
CHECK=('before','after','extra','gain','loss','add','violation','active')
def orders(n,size):
    assert size>0 and size<2**29
    rng=np.random.default_rng(370000+n)
    return np.stack([rng.permutation(size).astype('i4') for _ in range(R)])

def optical(a):
    alpha=np.asarray(a,'f4')
    assert np.isfinite(alpha).all() and alpha.min()>=0 and alpha.max()<=np.float32(.86)
    c=np.where(alpha<EPS,0.,alpha).astype('f8')
    return np.rint(-np.log1p(-c)*UNIT).astype('i8')

def owners(count,parents):
    p=np.asarray(parents)
    assert p.ndim==1 and p.dtype.kind in 'iu' and 0<len(p)<=count
    assert p.min()>=0 and p.max()<count and len(np.unique(p))==len(p)
    t=np.full(count,-1,'i4')
    t[p]=np.arange(len(p),dtype='i4')
    return np.r_[t,np.repeat(np.arange(len(p),dtype='i4'),2)]

def flags(ranks):
    p=np.asarray(ranks)
    assert p.ndim==2 and p.dtype==np.int32 and p.shape[1]>0
    assert (np.sort(p,1)==np.arange(p.shape[1])).all()
    return np.argsort(p,1)

def oracle(slab,parents,rank):
    """Explicitly rebuild an optical sum for every coalition, for small audited cases."""
    n=slab.shape[1]-2*len(parents);L=len(parents)
    visit=flags(rank);m=owners(n,parents)
    assert rank.shape[1]==L and slab.ndim==2 and n>0
    raw=optical(slab)
    old=np.arange(len(m))<n
    start=raw[:,old].sum(1)
    total=raw[:,~old].sum(1)
    owed=raw[:,np.asarray(parents)].sum(1)
    b=(start>=THRESH).astype('i4')
    af=(start-owed+total>=THRESH).astype('i4')
    ex=(start+total>=THRESH).astype('i4')
    score=np.zeros((3,L),'i8');test=np.zeros((len(slab),len(CHECK)),'i4')
    test[:,:3]=np.stack([b,af,ex],1)
    test[:,7]=(start-owed<THRESH)&(start+total>=THRESH)
    for order in visit:
        a=b.copy();e=b.copy();used=np.zeros(L+1,bool)
        for j in order:
            used[j]=True
            keep=(old!=used[m])
            add=old|used[m]
            nxt=(raw[:,keep].sum(1)>=THRESH).astype('i4')
            plus=(raw[:,add].sum(1)>=THRESH).astype('i4')
            up=nxt>a;down=nxt<a;bonus=plus>e
            score[:,j]+=[bonus.sum(),up.sum(),down.sum()]
            test[:,3]+=up;test[:,4]+=down;test[:,5]+=bonus
            a=nxt;e=plus
        assert np.array_equal(a,af) and np.array_equal(e,ex)
    assert np.array_equal(test[:,3]-test[:,4],(af-b)*len(visit))
    assert np.array_equal(test[:,5],(ex-b)*len(visit))
    return score,test

def prefix(slab,parents,rank):
    n=slab.shape[1]-2*len(parents)
    owners(n,parents)
    a=optical(slab);old=a[:,:n].sum(1)
    add=a[:,n::2]+a[:,n+1::2];delta=add-a[:,parents]
    out=np.zeros((3,len(parents)),'i8')
    jumps=np.zeros((len(old),3),'i4')
    for visit in flags(rank):
        moved=np.r_[np.zeros((1,len(old)),'i8'),delta[:,visit].T].cumsum(0)+old
        together=np.r_[np.zeros((1,len(old)),'i8'),add[:,visit].T].cumsum(0)+old
        hits=np.diff((moved>=THRESH).astype('i4'),axis=0)
        extra=np.diff((together>=THRESH).astype('i4'),axis=0)
        for i,t in enumerate((extra,hits>0,hits<0)):
            out[i,visit]+=t.sum(1)
            jumps[:,i]+=t.sum(0,dtype='i4')
    return out,jumps

def examples(seed=4479):
    rng=np.random.default_rng(seed)
    # A far background, three parents, immovable support, then two children each.
    parents=np.array([1,2,3])
    hand=np.array([
      [0,.55,0,0,0,.10,.10,0,0,0,0],
      [0,.45,0,0,0,.03,.10,0,0,0,0],
      [0,.45,0,0,0,.10,.10,.45,.10,0,0],
      [0,.20,.20,0,0,.36,.06,.03,.03,.26,.11],
      [.5,.02,.10,.12,0,.30,.31,.75,.60,.5,.5],
      [0,.5,0,0,0,0,0,0,0,0,0],
      [0,.0,0,0,.499,1/256,0,0,0,0,0],
      [0,.0,0,0,.499,1/255,0,0,0,0,0],
      [0,0,0,0,0,.30,.30,0,0,0,0],
      [0,.22,.14,.20,0,.25,.28,.01,.015,.01,.045],
      [0,.35,.35,0,0,.01,.01,.01,.01,.42,.29]],'f4')
    yield parents,hand
    for l in [1,2,3,4,5,11,32]:
        m=2*l+3;idx=rng.permutation(m)[:l];area=(357,m+2*l)
        a=rng.uniform(.0,min(.86,1.5/l),area).astype('f4')
        mask=rng.random(area)<.45
        a[mask]=0.
        a[rng.random(area)<.05]=EPS
        yield idx,a

def control():
    saved=[]
    for i,(parents,a) in enumerate(examples()):
        rank=orders(24+i,len(parents))
        x,q=oracle(a,parents,rank);y,j=prefix(a,parents,rank)
        np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(q[:,[5,3,4]],j)
        assert (q[:,6]==0).all() and x[0].sum()==int((q[:,2]-q[:,0]).sum())*R
        assert x[1].sum()-x[2].sum()==int((q[:,1]-q[:,0]).sum())*R
        if i==0:
            assert q[0,4]==R and q[0,3]==q[0,5]==0
            assert q[1,5]==R and q[1,3]==q[1,4]==0
            assert q[5,0]==1 and q[5,1]==0
            assert q[6,2]==0 and q[7,2]==1 and q[8,2]==1
            assert ((q[:,3]>0)&(q[:,4]>0)).any()
        # Removing a candidate removes both of its children and keeps its parent intact.
        if len(parents)>1:
            n=a.shape[1]-2*len(parents);selected=np.arange(0,len(parents),2)
            b=np.c_[a[:,:n],a[:,n:].reshape(len(a),-1,2)[:,selected].reshape(len(a),-1)]
            w=orders(69+i,len(selected))
            v,s=oracle(b,parents[selected],w)
            vv,h=prefix(b,parents[selected],w);np.testing.assert_array_equal(v,vv)
            np.testing.assert_array_equal(s[:,[5,3,4]],h)
        if len(parents)<=5:
            order=np.asarray(list(permutations(range(len(parents)))),dtype='i4')
            r0,t0=oracle(a,parents,order);r1,t1=prefix(a,parents,order)
            np.testing.assert_array_equal(r0,r1);np.testing.assert_array_equal(t0[:,[5,3,4]],t1)
            exact=float(abs(r0/len(order)-x/R).max())
        else:exact=None
        # Physical check in float64, independent of the log quantization.
        alpha=np.where(a<EPS,0.,a).astype('f8')
        raw=1.-alpha
        n=a.shape[1]-2*len(parents)
        old=raw[:,:n].prod(1)<=.5
        mask=np.ones(raw.shape[1],bool);mask[parents]=False
        end=raw[:,mask].prod(1)<=.5
        added=raw.prod(1)<=.5
        mismatch=int((np.c_[old,end,added]!=q[:,:3]).sum())
        cases=dict(rows=len(a),parents=len(parents),before=int(q[:,0].sum()),after=int(q[:,1].sum()),
            added=int(q[:,2].sum()),up=int(x[1].sum()),down=int(x[2].sum()),plus=int(x[0].sum()),
            mixed=int(((q[:,3]>0)&(q[:,4]>0)).sum()),fp_drift=mismatch,max_mc_error=exact)
        assert mismatch==0
        saved.append(cases)
    return saved

if __name__=='__main__':
    import json
    for t in control():print('CONTROL44',json.dumps(t))
    print('SIGNED44 passed')
