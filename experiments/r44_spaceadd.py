"""44F11. Paired surface updates with the same Low CapLive authority as F9.
Prediction and evaluation always use disjoint processes.
"""
from . import r44_liveprobe as V,r44_capappend as X
from .r44_liveprobe import C,rec,L,R,sh,B,J,D,DEV,np,rk,cKDTree,argparse,torch,gc,Path
from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import patch
COVER='56f0a8a176287c6bd26a8ece9f07c3cfa67676f6097043ac0cfa9d107b9eb058'
def source(t,h):
    protection=V.registry(t,'protect',h);z=protection['previous']
    check=V.registry(t,'check',z);p=check['previous'];fit=V.registry(t,'fit',p)
    def load(n,k,unused):
        a,g=V.get(t,'fit',fit,n,k);c,r=V.get(t,'check',check,n,k)
        b=V.get(t,'protect',protection,n,k)
        assert g['centres'].shape==(24,3) and np.array_equal(g['centres'],V.centres(n,k)[0])
        assert a['identity']==b['request']['actions']==c['request']['actions'] and b['summary']['valid']
        assert b['request']['pin']==dict(fit=p,check=z,balls=V.BALLS,policy=k)
        assert b['request']['selection']==L.digest(dict(ix=r['accepted']))
        d=V.folder(t,n,'protect',k)
        raw=rk.arr(d/'layer.npz');assert L.digest(raw)==b['identity']
        y=B.restore(raw);idx=sh.numpy(y['ix']);tasks=g['task'][idx].astype('i4')
        assert np.isin(idx,r['accepted']).all() and np.array_equal(sh.numpy(y['row']),g['id'][idx])
        assert all(torch.equal(q,w) for q,w in zip(B.pick(J.layer(g),y['ix']),y['layer']))
        return y,tasks,dict(policy=k,field=b['identity'],balls=V.BALLS,seal=h,source=t,
            protected=protection['pins'][str(n)+k],task=L.digest(dict(x=tasks)))
    return load
def mark(mod,stack,files):
    def meta(*a):return R.meta(*dict.fromkeys((__file__,V.__file__,C.__file__,*files,*a)))
    proxy=SimpleNamespace(**dict(vars(R),meta=meta))
    stack.enter_context(patch.object(mod,'R',proxy))
def add(tag,keys,loader,files=()):
    assert tag.isalnum() and tag.endswith('Low')
    with ExitStack() as stack:
        stack.enter_context(patch.object(X,'KEYS',keys))
        stack.enter_context(patch.object(X,'fetch',loader))
        mark(X,stack,files)
        book=D.book('fullcap1',X.PIN)
        for n in DEV:
            ctx=D.context(n,tag);ctx.label='Low';ctx.base=D.load(n,'Low',book,ctx)
            for key in keys:
                X.write(tag,ctx,key,None)
                gc.collect();torch.cuda.empty_cache()
            del ctx;gc.collect();torch.cuda.empty_cache()
        for k in keys:X.lock(tag,k,'Low')
def judge(t,keys,locks,output,batch,policies,files=()):
    from . import r44_capread as U
    assert len(keys)==len(locks)==len(set(keys)) and t.endswith('Low') and batch.isalnum()
    versions=dict(zip(keys,locks))
    direct=U.physical
    def physical(n,key,aux,cloud,parts):
        gt=aux[0];centres=V.centres(n,policies[key])[0]*1000.
        rr,task=cKDTree(centres).query(gt,workers=2,distance_upper_bound=15.00000001)
        return direct(n,key,aux[:6]+(np.isfinite(rr),task),cloud,parts)
    with ExitStack() as stack:
        stack.enter_context(patch.object(X,'KEYS',keys))
        stack.enter_context(patch.object(U,'physical',physical))
        mark(U,stack,files)
        for n in DEV:
            for key in keys:
                d=X.folder(t,n,key);q=rec.verify(d)['request']
                assert q['proposal']['balls']==V.BALLS and q['proposal']['policy']==policies[key]
            U.run(n,t,batch,output,COVER,versions);gc.collect();torch.cuda.empty_cache()
        U.report(t,batch,output,COVER,versions)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['add','judge'])
    p.add_argument('--tag',default='fieldALow');p.add_argument('--data',default='valid1')
    p.add_argument('--pin');p.add_argument('--locks',nargs='+');p.add_argument('--out',default='fieldA1')
    z=p.parse_args();assert __debug__;R.setup();R.renderer.check_id()
    if z.phase=='add':add(z.tag,V.POLICIES,source(z.data,z.pin))
    else:judge(z.tag,V.POLICIES,z.locks,z.out,'A',{k:k for k in V.POLICIES})
