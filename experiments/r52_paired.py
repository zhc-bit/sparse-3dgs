"""Scene is the sole sampling unit. Locked signed contrasts and exact randomization."""
import numpy as np
from functools import lru_cache
from math import isclose
@lru_cache(None)
def samples(n):
    assert 2<=n<=15
    b=np.random.default_rng(520023).integers(0,n,(10000,n))
    states=np.arange(1<<n,dtype=np.int64)[:,None]
    signs=((states>>np.arange(n))&1)*2-1
    assert b.shape==(10000,n) and signs.shape==(1<<n,n)
    return b,signs
def interval(x):
    a,b,c,d=np.percentile(np.asarray(x),[2.5,5.,95.,97.5])
    return dict(lo95=float(a),hi95=float(d),lo90=float(b),hi90=float(c))
def dist(labels,x,y,direction,ratio=False):
    n=len(labels);assert len(set(labels))==n and n>=2 and direction in (-1,1)
    x=np.asarray(x,'f8');y=np.asarray(y,'f8')
    assert (n,)==x.shape==y.shape and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    b,signs=samples(n)
    diff=x-y;benefit=direction*diff
    null=np.abs((signs*diff[None,:]).sum(1));obs=abs(diff.sum())
    # Inclusive two-sided test: the unchanged signs and their reversal are counted.
    p=float((null>=obs).mean());assert 2/(1<<n)<=p<=1
    jack=(diff.sum()-diff)/(n-1)
    i=int(np.argmin(benefit))
    out=dict(n=n,mean_x=float(x.mean()),mean_y=float(y.mean()),diff=float(diff.mean()),median=float(np.median(diff)),
             wins=int((benefit>0).sum()),losses=int((benefit<0).sum()),ties=int((benefit==0).sum()),worst_scene=labels[i],
             worst_diff=float(diff[i]),worst_loss=max(0.,-float(benefit[i])),jack_low=float(jack.min()),jack_high=float(jack.max()),
             p_exact=p,**interval(diff[b].mean(1)))
    if ratio:
        assert (x>0).all() and (y>0).all()
        out['ratio']=float(x.mean()/y.mean())
        out.update({'ratio_'+k:v for k,v in interval(x[b].mean(1)/y[b].mean(1)).items()})
    return out
def selftest():
    a=dist(list(range(6)),[2]*6,[1]*6,1,True)
    assert a['wins']==6 and a['p_exact']==.03125 and a['ratio_lo95']==a['ratio_hi95']==2
    x=dist([1,2,3],[1,2,3],[1,2,3],-1)
    assert x['p_exact']==1 and x['ties']==3 and x['worst_loss']==0
    b=dist(list(range(15)),np.arange(15),np.arange(15)[::-1],-1)
    assert b['wins']==b['losses']==7 and b['p_exact']==1 and b['ties']==1
    assert b['jack_low']==-1 and b['jack_high']==1
    c=dist([1,2],[1,4],[2,4],-1)
    assert c['wins']==c['ties']==1 and c['p_exact']==1 and isclose(c['diff'],-.5)
    print('PAIRED_SELFTEST_OK')
if __name__=='__main__':selftest()
