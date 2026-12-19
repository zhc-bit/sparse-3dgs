"""R44D1b immutable write, subject to the same guards, serialization and rollback."""
import argparse,gc
import torch
from . import r44_volumecheck as C
from .r44_volumecheck import D,W,R,rec,NAMES
def inputs(n,tag,book):
    o,h=D.read(n,tag);return o,h,D.layer(h)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='depth1');p.add_argument('--input',default='donor1')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--pin',required=True);p.add_argument('--seal',action='store_true')
    a=p.parse_args();C.locked(a.input,'fit',C.FPIN);m=C.locked(a.input,'check',a.pin)
    assert m['previous']==C.FPIN
    proof=dict(fit=C.FPIN,check=a.pin)
    if a.seal:assert not a.scan;W.finish(a.tag,NAMES,proof)
    else:
        assert a.scan;R.setup()
        for n in a.scan:
            ctx=W.common(n,a.tag);o,h,z=inputs(n,a.input,m)
            ix=C.selected(n,a.input)
            for arm in NAMES:
                W.write(ctx,a.tag,arm,o,h,z,ix[arm],proof,(__file__,D.__file__,C.__file__))
                gc.collect();torch.cuda.empty_cache()
            del ctx,h,z;gc.collect();torch.cuda.empty_cache()
