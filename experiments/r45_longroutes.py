"""45A9. Predictive camera preflight on locked Long centres. No extra image or measured depth."""
from contextlib import ExitStack
from unittest.mock import patch
from . import r45_stereovis as V
from .r45_stereovis import A,rec,L,rk,R,cv2,np,torch,argparse,gc
TAG='longroute1'
ORIG=V.REACH
REACH='ca151649a5070cebc1a3ec4be83f68c220ca4fbcedfbce1073f0e3208213f462'
def volume(n):
    assert n in rec.DEV
    d=rec.base(44)/'results/44F-open/space1/balls1'
    rec.match(d/'verified.json',REACH);r=rec.verify(d)
    z=rk.arr(d/'centres.npz');assert L.digest(z)==r['identity']
    c=z[str(n)+'_Long'];assert c.shape==(24,3)
    assert np.linalg.norm(c[None]-c[:,None],axis=2)[np.triu_indices(len(c),1)].min()>=.0299999
    return dict(xyz=c)
def patchset(stack):
    source=V.sources;info=A.meta
    def use(n,h):
        with patch.object(V,'REACH',ORIG):ep,prev,old,sparse=source(n,h)
        data=volume(n);assert prev['xyz'].shape==(24,3)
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
        R.setup()
        for n in rec.DEV:V.run(n,TAG);gc.collect();torch.cuda.empty_cache()
        V.seal(TAG)
if __name__=='__main__':
    assert __debug__;main('routes')
