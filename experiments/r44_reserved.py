"""Reserved 1.5 percent independent layer on the unchanged full K parent.
The only control difference from the sealed family is the nominal maximum.
"""
from unittest.mock import patch
import argparse,gc,torch
from . import r44_rearbook as book, r44_rearscore as score, r44_halftest as offset
from .r44_rearbook import B,ind,job,R,rec,base
original=B.meta
LIMIT=15241
def added(*files):return original(__file__,*files)
def main(a):
    a.arms=['CapLive'];a.budget=LIMIT;a.pool='ind1';a.edit=a.tag
    assert len(set(ind.SIZES))==4 and LIMIT+10160==25401
    if a.action=='seal':
        assert not a.scan;book.seal(a);return
    assert a.scan;R.setup()
    if a.action!='create':
        assert a.pin and len(a.pin)==64
        b=base.read(a.tag,a.pin)
        assert b['request']['cap']==LIMIT and b['request']['arms']==a.arms
    if a.action=='score':score.cv2.setNumThreads(1);score.renderer.check_id()
    for n in a.scan:
        if a.action=='create':job.run(n,a)
        elif a.action=='score':
            score.score(n,b,a.arms)
            d=score.scorepath(a.tag,n,a.arms[0]);q=rec.verify(d)
            assert q['request']['lock']==a.pin
            cams=[int(f.split('/')[0][1:]) for f in q['files'] if f.endswith('/verified.json')]
            assert len(set(cams))==len(cams)==25
            for v in cams:score.A.restore(n,a.tag,a.arms[0],v)
            print('RESTORE44B',n,len(cams),flush=True)
        elif a.action=='shift':offset.run(n,a)
        else:assert False
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='shared1');p.add_argument('--action',required=True,choices=('create','seal','score','shift'))
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--pin')
    a=p.parse_args()
    assert ind.SIZES==(10160,25401,50803)
    with patch.object(ind,'SIZES',ind.SIZES+(LIMIT,)),patch.object(B,'meta',added):
        assert LIMIT in ind.SIZES
        main(a)
