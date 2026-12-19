"""45A8. Change the 24 locations, keeping the A6 camera and point selection code."""
from contextlib import ExitStack
from unittest.mock import patch
from . import r45_stereovis as V
from .r45_stereovis import A,rec,L,rk,R,cv2,np,torch,argparse,gc
TAG='volpath1'
ORIG=V.REACH
REACH='9734c38183190515f38b36dfd9c867992e3c2178b51d76984f58c3ccbcc48293'
def volume(n):
    b=rec.base(44)/'results/44F-volume-lock/grid1'
    rec.match(b/'verified.json',REACH);q=rec.verify(b)['request']
    assert q['prior']==ORIG and q['advance']
    d=rec.base(44)/f'results/44F-volume/scan{n}/grid1'
    rec.match(d/'verified.json',q['pins'][str(n)])
    r=rec.verify(d);z=rk.arr(d/'volume.npz');assert L.digest(z)==r['identity']
    assert np.array_equal(z['pool'][z['take']],z['xyz']) and z['xyz'].shape==(24,3)
    return z
def patchset(stack):
    source=V.sources;info=A.meta
    def use(n,h):
        with patch.object(V,'REACH',ORIG):ep,prev,old,sparse=source(n,h)
        data=volume(n);assert np.array_equal(data['orig'],prev['xyz'])
        # Only extend the positional lookup. No action may use the additional indices.
        m=len(h['x']);u=np.arange(m,m+24,dtype='i8')
        h['x']=np.concatenate([h['x'].astype('f8'),data['xyz']])
        assert np.array_equal(h['x'][u],data['xyz'])
        return ep,dict(xyz=data['xyz'],centres=u),old,sparse
    stack.enter_context(patch.object(V,'sources',use))
    stack.enter_context(patch.object(V,'REACH',REACH))
    stack.enter_context(patch.object(A,'meta',lambda *a:info(__file__,*a)))
def main(mode):
    cv2.setNumThreads(1)
    with ExitStack() as context:
        patchset(context)
        if mode=='routes':
            R.setup()
            for n in rec.DEV:V.run(n,TAG);gc.collect();torch.cuda.empty_cache()
            V.seal(TAG)
        else:
            from . import r45_stereoread as S
            d=V.book(TAG);q=rec.verify(d)['request']
            assert q['commit']==A.meta()['commit'] and len(q['pins'])==4
            assert q['code']['r45_volpaths.py']==A.meta()['code']['r45_volpaths.py']
            S.run(TAG,rec.sha(d/'verified.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['routes','check']);main(p.parse_args().stage)
