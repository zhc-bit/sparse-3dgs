"""D2b separate submission process. Reads only preselected indices and three-view candidates."""
import argparse,gc
import torch
import numpy as np
from . import r44_shortcheck as C
from .r44_shortcheck import F,P,W,R,rec,ARMS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    p.add_argument('--seal',action='store_true');p.add_argument('--tag',default='short1')
    p.add_argument('--input',default='side1');p.add_argument('--pin',required=True)
    a=p.parse_args();book=P.controls()
    F.lock(a.input,'fit',C.PIN);q=F.lock(a.input,'check',a.pin);assert q['previous']==C.PIN
    proof=dict(fit=C.PIN,check=a.pin)
    if a.seal:assert not a.scan;W.finish(a.tag,ARMS,proof)
    else:
        assert a.scan;R.setup()
        for n in a.scan:
            ctx=W.common(n,a.tag);o,h,z=W.source(n,'tasks1',book)
            before=F.receipt(n,a.input,'fit');after=F.receipt(n,a.input,'check')
            for arm in ARMS:
                kept=after[arm+'_kept']
                assert np.array_equal(kept,before[arm+'_kept'][after[arm+'_yes']])
                W.write(ctx,a.tag,arm,o,h,z,kept,proof,(__file__,C.__file__,F.__file__))
                gc.collect();torch.cuda.empty_cache()
            del ctx,z,h;gc.collect();torch.cuda.empty_cache()
