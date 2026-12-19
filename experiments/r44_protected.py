"""Round 44E2. Run the D1c protector and physical referee unchanged with a new, locked sphere list."""
from unittest.mock import patch
from contextlib import ExitStack
from . import r44_hold as H,r44_reachdonor as D
from .r44_hold import W,V,rec,B,R,L,sh,SimpleNamespace,np,torch,gc,argparse
FIELD='protectedE2'
READ='readE2'
AREA='areaE2'
DEPTH=None
def setup(n,tag):
    X,stable,pin,w,dev=W.common(n,tag)
    regpath=W.root(D.DEPTH);rec.match(regpath/'verified.json',DEPTH)
    info=rec.verify(regpath)['request']
    d=W.dest(n,'DepthCheck',D.DEPTH);sig=info['sets'][f'{n}-DepthCheck']
    rec.match(d/'verified.json',sig);record=rec.verify(d)
    assert record['request']['parent']==pin and record['request']['input']==D.TAG
    origin,h,z=V.inputs(n,D.TAG,info)
    assert info['pin']['balls']==D.PIN and np.array_equal(h['centres'],D.O.read(n,D.BALLS,D.PIN)['xyz'].astype('f8'))
    a,s=W.restore(d,'layer.npz',X,stable,dev,h,z)
    assert s==record['identity'] and record['summary']['valid'] and origin['hash']==record['request']['actions']
    tx=h['task'][sh.numpy(a['ix'])].astype('i4')
    assert ((tx>=0)&(tx<24)).all()
    return SimpleNamespace(X=X,stable=stable,dev=dev,pin=pin,donor=a,tasks=tx,stamp=sig,n=n)
def configure(stack,source):
    global DEPTH
    DEPTH=source
    assert len(DEPTH)==64
    d=W.root(D.DEPTH);rec.match(d/'verified.json',DEPTH)
    q=rec.verify(d);assert q['request']['pin']['balls']==D.PIN
    meta=R.meta
    def code(*p):return dict(regions=D.PIN,**meta(*dict.fromkeys((__file__,D.__file__,D.O.__file__,*p))))
    def store(n,t,k):
        assert t in (FIELD,'anchored1') and k in H.CHOICES
        return R.location(n,FIELD,'44E-protected')/k
    def registry(t):
        assert t in (FIELD,'anchored1')
        return rec.checked(rec.base(44)/'results/44E-protected-lock'/FIELD)
    for mod,k,value in ((H,'setup',setup),(H,'DEPTH',DEPTH),(H,'dest',store),(H,'locked',registry),(R,'meta',code)):
        stack.enter_context(patch.object(mod,k,value))
def main(a):
    with ExitStack() as stack:
        configure(stack,a.depth)
        if a.stage=='seal':
            assert not a.scan;H.finish(FIELD);return
        assert a.scan;R.setup()
        if a.stage=='model':
            for n in a.scan:
                ctx=setup(n,FIELD)
                for key in H.CHOICES:H.submit(ctx,key,FIELD)
                del ctx;gc.collect();torch.cuda.empty_cache()
            return
        # Readout modules are imported only in the independent post-seal process.
        from . import r44_holdread as U
        assert len(a.lock)==64
        sealed=rec.read(H.locked(FIELD)/'sealed.json',a.lock)
        assert len(sealed['files'])==8
        def place(n,t):
            assert t in (READ,'held1')
            return R.location(n,READ,'44E-protected-read')
        stack.enter_context(patch.object(U,'PIN',a.lock));stack.enter_context(patch.object(U,'path',place))
        if a.stage=='read':
            U.N.renderer.check_id()
            for n in a.scan:U.run(n,READ);gc.collect();torch.cuda.empty_cache()
        elif a.stage=='area':
            from . import r44_holdarea as A
            assert len(a.scan)==len(a.previous)
            stack.enter_context(patch.object(A,'PINS',{str(n):h for n,h in zip(a.scan,a.previous)}))
            stack.enter_context(D.change())
            # A runs the identical area code in a new tag under the original physical-readout group.
            for n in a.scan:
                assert rec.verify(place(n,READ))['request']['regions']==D.PIN
                A.run(n,AREA);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('model','seal','read','area'));p.add_argument('--depth',required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--lock');p.add_argument('--previous',nargs='+')
    main(p.parse_args())
