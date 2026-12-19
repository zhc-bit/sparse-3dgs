"""Repeat the locked D1b protocol on R44F volume probes. Change only the sphere centres."""
from unittest.mock import patch
from contextlib import contextmanager
from . import r44_air as O,r44_volumewrite as V
from .r44_volumewrite import C,D,W,R,rec,torch,gc,argparse
from .r44_opportunity import np,L
PIN='9734c38183190515f38b36dfd9c867992e3c2178b51d76984f58c3ccbcc48293'
BALLS='grid1'
TAG='volumeprobes1'
DEPTH='volproof1'
ARMS=('DepthCheck',)
def region(n,t,pin):
    assert t==BALLS and pin==PIN
    p=O.lock(t);rec.match(p/'verified.json',pin);q=rec.verify(p)['request']
    assert q['advance'] and q['improved']>=2 and q['scenes']>=2 and q['prior']==O.PRIOR
    rec.match(O.dest(n,t)/'verified.json',q['pins'][str(n)])
    _,a=O.data(n,t);assert a['xyz'].shape==(24,3)
    return a
def selected(n,h):
    reg=region(n,BALLS,PIN);pts=reg['xyz']
    # Additional centres are spatial queries, never new entries in the original legal action pool.
    m=len(h['x']);j=np.arange(m,m+24,dtype='i8')
    a=dict(h,x=np.concatenate((h['x'].astype('f8'),pts)),centres=j)
    for key in ('visible','legal','kind','task'):
        u=h[key];assert u.shape[-1]==m
        a[key]=np.concatenate((u,np.zeros((*u.shape[:-1],24),u.dtype)),axis=-1)
    prev=h['legal']&(h['task']>=0)&(h['kind']!=2)&h['visible'].any(0)
    now=a['legal']&(a['task']>=0)&(a['kind']!=2)&a['visible'].any(0)
    assert np.array_equal(a['x'][j],pts) and np.array_equal(a['x'][now],h['x'][prev])
    return a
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
            assert np.array_equal(a['centres'],region(n,BALLS,PIN)['xyz'].astype('f8'))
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
