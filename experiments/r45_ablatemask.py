"""Pure geometry for R45C5. No training or target access."""
import numpy as np
from scipy.spatial import cKDTree
MODES=('Front','Rear','MixA','MixB')
def partition(uv,pts,z,seed):
    assert len(pts)==len(z) and np.isfinite(z).all() and z.min()>.1 and len(uv)>0
    dist,owner=cKDTree(uv).query(pts,k=1)
    assert dist.min()>6. and dist.max()<4096.
    band=owner.astype('i8')*4096+np.floor(dist/4.).astype('i8')
    seq=np.lexsort((np.arange(len(z)),z,band))
    groups,start,inv,count=np.unique(band[seq],return_index=True,return_counts=True,return_inverse=True)
    inv=inv.ravel();rank=np.arange(len(z))-start[inv];eligible=rank<(count[inv]//4)
    left=seq[eligible];right=seq[(start[inv]+count[inv]-1-rank)[eligible]]
    assert len(left)==len(right)==(count//4).sum()>0
    assert np.array_equal(band[left],band[right]) and (z[left]<=z[right]).all()
    assert len(np.unique(np.r_[left,right]))==2*len(left)
    coin=np.random.default_rng(seed).integers(0,2,len(left),dtype='u1').astype(bool)
    a=np.where(coin,left,right);b=np.where(coin,right,left)
    drops=np.stack([left,right,a,b])
    assert (band[drops]==band[left]).all() and np.array_equal(np.sort(np.r_[left,right]),np.sort(np.r_[a,b]))
    return drops,dict(bands=len(count),bands4=int((count>=4).sum()),reached=len(np.unique(owner[left])),
        nearest=float(dist.min()),gap=float(np.mean(z[right]-z[left])*1000.),
        near5=int((z[right]-z[left]>.005).sum()),near20=int((z[right]-z[left]>.020).sum()),
        mixed=float(np.mean(z[b]-z[a])*1000.))
def remove(a,drop):
    use=np.ones(len(a['az']),bool);use[drop]=False
    assert use.sum()+len(drop)==len(use)
    pts=a['pts'][use];ds,I=cKDTree(pts).query(a['uv'],k=32)
    assert ds.min()>6. and len(pts)>1024
    return dict(a,pts=pts,az=a['az'][use],ds=ds,I=I)
def select(L,primary,spread,sens):
    N=len(L);res=dict(K=np.zeros(N),All=primary)
    assert all(x.shape==(N,) and np.isfinite(x).all() for x in [primary,spread,*sens.values()])
    low=np.zeros(N,bool)
    for ell in np.unique(L):
        sub=L==ell;low[sub]=spread[sub]<=np.median(spread[sub])
    assert not np.any((primary==0.)&low)
    def at(s,mask):
        who=np.zeros(N,bool)
        for ell in np.unique(L):
            domain=np.flatnonzero((L==ell)&(primary!=0.))
            k=int(np.sum(mask&(L==ell)))
            who[domain[np.argsort(s[domain],kind='stable')[:k]]]=True
            assert who[L==ell].sum()==k
        return np.where(who,primary,0.)
    res['Noise']=np.where(low,primary,0.)
    for name,s in sens.items():res[name]=at(s,low)
    return res,low,at
def conservative(q,f,r):
    a=np.stack([q,f,r])
    return np.where((a>0).all(0),a.min(0),np.where((a<0).all(0),a.max(0),0.))

if __name__=='__main__':
    g=np.random.default_rng(4719)
    for n in (1,33,74,1600):
     uv=g.random((n,2))*[610,490]
     pts=g.integers([0,0],[672,504],(53007,2))
     pts=pts[cKDTree(uv).query(pts)[0]>6.]
     z=g.random(len(pts))+.6
     a,b=partition(uv,pts,z,678)
     p=remove(dict(uv=uv,pts=pts,az=z),a[0])
     assert b['gap']>0 and len(p['pts'])==len(pts)-a.shape[1]
     print('mask',n,a.shape,len(z),round(b['gap'],5),round(b['mixed'],5))
     L=np.arange(n)%4;s=g.random(n);q=g.normal(size=n)
     res,l,at=select(L,q,s,{'Trial':abs(q)})
     assert (np.bincount(L[res['Noise']!=0],minlength=4)==np.bincount(L[res['Trial']!=0],minlength=4)).all()
     for x in (conservative(q,q*.5,q*2),conservative(q,q*-1,q*2)):
      assert (abs(x)<=abs(q)).all() and (x*q>=0).all()
     assert np.array_equal(conservative(q,q,q),q)
    print('Mask and shift tests passed.')
