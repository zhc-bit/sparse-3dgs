"""R44A length and post-protection pool controls. No scores, held cameras or scans."""
from unittest.mock import patch
import numpy as np
PINS={'pair1':'8c80c822aedc096859b6a9a76000fd89cab946643b19a84765324db9af01ee05','core1':'781875ec332a14eb9ea3b61f4393dc0989e30211ca405ac52e63480eb1efa146'}
SIZES={'short1':{24:9157,37:7209,40:12581,106:12373},'equal1':{24:1704,37:3561,40:6309,106:6517}}
CORE=('Random','Gradient','Residual','Gap','Gain')
def sample(parents,accepted,k,n):
    """Draw a matched uniform subset of feasible physical IDs, keep initial rank."""
    assert parents.ndim==accepted.ndim==1 and 0<k<=len(accepted)<=len(parents)
    assert len(np.unique(parents))==len(parents) and len(np.unique(accepted))==len(accepted)
    pos=np.flatnonzero(np.isin(parents,accepted,assume_unique=True))
    assert len(pos)==len(accepted)
    sel=np.sort(np.random.default_rng(440601+n).choice(pos,size=k,replace=False))
    assert len(np.unique(sel))==k and np.all(np.diff(sel)>0)
    assert np.isin(parents[sel],accepted).all()
    return sel
def split(n,j):
    assert n>=2 and j in (0,1)
    return slice(0,n//2) if not j else slice(n//2,n)
def tests():
    parents=np.arange(1004)[::-1];accepted=parents[::2]
    for n in [24,37,40,106]:
        for k in (2,37,len(accepted)):
            p=sample(parents,accepted,k,n)
            assert np.array_equal(p,sample(parents,accepted[::-1],k,n))
            a,b=(p[split(k,j)] for j in range(2))
            assert np.array_equal(np.r_[a,b],p) and len(b)-len(a)==k%2
            if k==len(accepted):assert np.array_equal(parents[p],accepted)
    for invalid in [np.r_[accepted[:3],-1],np.r_[accepted[:3],accepted[0]]]:
        try:sample(parents,invalid,2,24)
        except AssertionError:pass
        else:raise AssertionError('invalid population')
    print('BALANCE44 PASS',flush=True)
def main():
    import sys
    tests()
    if sys.argv[1]=='test':return
    from . import r44_actions as A,r44_trial as trial,r44_submit as sub,r44_fast as fast
    from .r44_real import rec
    from pathlib import Path
    output=sys.argv[sys.argv.index('--output')+1]
    assert output in SIZES
    books={tag:sub.read(tag,pin) for tag,pin in PINS.items()}
    record=trial.code;initial=A.propose
    def signature():
        z=record()
        z['code'][Path(__file__).name]=rec.sha(Path(__file__).resolve())
        z['subset_request']=dict(policy=output,source_books=PINS,seed=440601)
        return z
    def batch(self,j):
        ii=split(len(self.parents),j)
        return A.Proposal(*[x[ii] for x in (self.parents,self.sign,self.valid,self.credit)],self.mode,self.grow,self.budget)
    def make(X,part,values,order,key,cap):
        assert cap==25401
        n=X.n
        book=books['core1' if key in CORE else 'pair1']
        cases={t:c['scenes'][str(n)]['candidates'] for t,c in books.items()}
        plan=initial(X,part,values,order,key,cap)
        proof=book['scenes'][str(n)]['candidates'][key]
        assert plan.digest()==proof['selection'] and plan.mode=='Area' and not plan.grow
        assert plan.valid.all()
        if output=='short1':
            assert key in (*CORE,'PositiveOnly')
            k=cases['pair1']['PositiveOnly']['requested']
            assert k==len(order['PositiveOnly']) and k<=len(plan.parents)
            idx=np.arange(k)
        else:
            assert key in (*CORE,'Signed')
            k=min([cases['core1'][t]['net'] for t in CORE]+[cases['pair1']['Signed']['net']])
            z=sub.recover(book,n,key,X.s)
            ids=np.unique(z.ids['parent'][z.ids['layer']==A.L.REPLACE])
            assert len(ids)==proof['net']
            idx=sample(plan.parents,ids,k,n)
        assert k==SIZES[output][n]
        w=A.Proposal(*[x[idx] for x in (plan.parents,plan.sign,plan.valid,plan.credit)],plan.mode,plan.grow,cap)
        a,b=(w.batch(j) for j in (0,1))
        assert np.array_equal(np.r_[a.parents,b.parents],w.parents) and len(b.parents)-len(a.parents)==k%2
        if key=='PositiveOnly':assert plan.digest()==w.digest()
        print('MATCH44',output,n,key,len(a.parents),len(b.parents),proof['net'],w.digest(),flush=True)
        return w
    with patch.object(A,'propose',make),patch.object(A.Proposal,'batch',batch),patch.object(trial,'code',signature):
        fast.run()
if __name__=='__main__':main()
