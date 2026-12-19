"""Repeat the locked D1b protocol on R44E2 opportunities. Change only the sphere centres."""
from unittest.mock import patch
from contextlib import contextmanager
from . import r44_opportunity as O,r44_volumewrite as V
from .r44_volumewrite import C,D,W,R,rec,torch,gc,argparse
from .r44_opportunity import np,L
PIN='33b3b8c326488dc53456b95f14f04cff07137ea032f956cd01005904180b186d'
BALLS='reach1'
TAG='opportunity1'
DEPTH='proof1'
ARMS=('DepthCheck',)
def selected(n,h):
    reg=O.read(n,BALLS,PIN)
    assert np.array_equal(reg['old'],h['centres']) and np.array_equal(reg['xyz'],h['x'][reg['centres']])
    return dict(h,centres=reg['centres'])
@contextmanager
def change():
    source=W.source;protocol=W.protocol
    def location(n,t,book):
        origin,h,z=source(n,t,book);assert t=='tasks1'
        return origin,selected(n,h),z
    def variant(*files):return dict(balls=PIN,**protocol(__file__,O.__file__,*files))
    with patch.object(W,'source',location),patch.object(W,'protocol',variant):yield
def verify(stage,h):
    assert len(h)==64
    data=C.locked(TAG,stage,h);assert data['balls']==PIN
    for n in rec.DEV:
        r=rec.verify(D.where(n,TAG,stage))
        assert r['request']['balls']==PIN
        if stage=='fit':
            _,a=D.read(n,TAG)
            assert np.array_equal(a['centres'],O.read(n,BALLS,PIN)['xyz'].astype('f8'))
    return data
def main(a):
    fit=a.fit
    if a.stage!='fit':prior=verify('fit',fit);C.FPIN=fit
    if a.stage=='write':
        chk=verify('check',a.check);assert chk['previous']==fit
        proof=dict(fit=fit,check=a.check,balls=PIN)
    if a.seal:
        assert not a.scan
        if a.stage=='fit':D.seal(TAG)
        elif a.stage=='check':C.seal(TAG,prior)
        else:W.finish(DEPTH,ARMS,proof)
        return
    assert a.scan;R.setup()
    for n in a.scan:
        if a.stage=='fit':D.fit(n,TAG)
        elif a.stage=='check':C.check(n,TAG,prior)
        else:
            ctx=W.common(n,DEPTH);o,h,z=V.inputs(n,TAG,chk);ix=C.selected(n,TAG)
            for key in ARMS:W.write(ctx,DEPTH,key,o,h,z,ix[key],proof,(V.__file__,C.__file__,D.__file__))
            del ctx,h,z
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','check','write'])
    p.add_argument('--fit');p.add_argument('--check');p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--seal',action='store_true')
    with change():main(p.parse_args())
