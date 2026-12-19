"""Submit the four read-only donor or veto states to the same immutable writer.
No photo or depth is loaded here. Both diagnostic arms keep the original color.
"""
import argparse,gc
import numpy as np
import torch
from . import r44_pairgate as P,r44_writecheck as W
from .r44_writecheck import R,rec,ind,L
CHOICES={'PhotoFit':('D2a','fit'),'PhotoCheck':('D2a','check'),'IdealFit':('D1','fit'),'IdealCheck':('D1','check')}
def registered(tag,x,y):
    src=P.controls();pins={'D2a':x,'D1':y}
    for name,z in list(pins.items()):
        q=P.verify(tag,name,'check',z)
        parent=P.verify(tag,name,'fit',q['previous'])
        assert not parent['previous']
        pins[name+'fit']=q['previous']
        for n in rec.DEV:
            a=P.receipt(n,tag,name,'fit');b=P.receipt(n,tag,name,'check')
            assert np.array_equal(a['kept'],b['idx'])
    return src,pins
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--donors',default='pair1');p.add_argument('--tag',default='confirmed1')
    p.add_argument('--photo',required=True);p.add_argument('--ideal',required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV);p.add_argument('--seal',action='store_true')
    a=p.parse_args();book,pins=registered(a.donors,a.photo,a.ideal)
    if a.seal:
        assert not a.scan;W.finish(a.tag,CHOICES,pins)
    else:
        assert a.scan;R.setup()
        for n in a.scan:
            c=W.common(n,a.tag);o,h,z=W.source(n,'tasks1',book)
            for key,(arm,stage) in CHOICES.items():
                payload=P.receipt(n,a.donors,arm,stage);sel=payload['kept']
                assert np.all(h['visible'][:,sel].any(0))
                W.write(c,a.tag,key,o,h,z,sel,pins,(__file__,P.__file__))
                gc.collect();torch.cuda.empty_cache()
            del c,z,h;gc.collect();torch.cuda.empty_cache()
