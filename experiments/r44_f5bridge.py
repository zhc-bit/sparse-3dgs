"""R44F5. Apply the unchanged real-photo write and independent protection to frozen D1 proposals.
No validation depth, geometry from side cameras, or post-veto audit file enters selection.
"""
from . import r44_fprotected as F
from .r44_fprotected import np,rec,H,D,V,R,W,sh,torch,L,gc,argparse,SimpleNamespace,ExitStack,patch
from .r44_writecheck import rk,task
from . import r44_discover as Q
from pathlib import Path
import csv
ARMS=('NativeLayer','NoPoseLayer','MatchedLayer','SwappedLayer','ErasedLayer')
TAG='mv1'
def folder(phase):
    assert phase in ('query','veto')
    return rec.checked(rec.base(45)/'results'/('45C9-'+phase)/TAG)
def check(phase,pin):
    p=folder(phase)/'frozen';rec.match(p/'verified.json',pin)
    info=rec.verify(p)['request']
    assert info['stage']==phase and info['balls']==D.PIN and info['tag']==TAG and info['models']==list(ARMS)
    assert set(info['pins'])==set(map(str,rec.DEV))
    return info
def setup_book(pin):
    v=check('veto',pin);p=v['previous'];q=check('query',p)
    with (folder('veto')/'frozen/summary.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==len(rec.DEV)*len(ARMS) and {(int(x['scan']),x['arm']) for x in rows}=={(n,a) for n in rec.DEV for a in ARMS}
    keys=[a for a in ARMS if any(int(r['accepted']) for r in rows if r['arm']==a)]
    proof=dict(balls=D.PIN,veto=pin,query=p,depth=q['previous'],models=keys)
    return proof,q,v,rows
def proposals(n,k,book):
    proof,q,v,rows=book;assert n in rec.DEV and k in ARMS
    def arrays(stage,meta):
        p=folder(stage)/f'scan{n}';rec.match(p/'verified.json',meta['pins'][str(n)])
        r=rec.verify(p);req=r['request']
        assert (req['scan'],req['stage'],req['tag'],req['balls'])==(n,stage,TAG,D.PIN)
        assert req['arms']==list(ARMS) and req['previous']==meta['previous'] and req['commit']==meta['commit']
        f=k+'.npz';x=rk.arr(rec.match(p/f,r['files'][f]))
        assert r['digest'][k]==L.digest(x)
        return req,x
    a,h=arrays('query',q);b,p=arrays('veto',v)
    assert b['images'][0]==a['pictures'] and set(b['images'][0]).isdisjoint(b['images'][1])
    centre=D.region(n,D.BALLS,D.PIN)['xyz'].astype('f8')
    assert np.array_equal(h['centres'],centre) and np.array_equal(h['chosen'],Q.pick(h))
    assert np.all(np.linalg.norm(h['x'].astype('f8')-centre[h['task']],axis=1)+Q.RADIUS<=Q.f.RADIUS)
    ids=np.flatnonzero(h['chosen']);left=h['donor'][ids]==0
    assert np.array_equal(ids,p['eligible']) and np.array_equal(p['accepted'],ids[np.where(left,p['left_yes'],p['right_yes'])])
    ix=p['accepted'].astype('i8')
    row,=[r for r in rows if r['arm']==k and int(r['scan'])==n]
    assert len(ix)==int(row['accepted']) and len(ids)==int(row['chosen'])
    assert len(np.unique(h['task'][ix]))==int(row['acceptedTasks'])
    add='sideF5'+k
    request=dict(scan=n,tag=add,arm=k,source=a['source'],parent=a['parent'],prior=a['origin'],pin=proof,
        images=b['images'],evidence=[z['pins'][str(n)] for z in (q,v)],selection=L.digest(dict(ix=ix)),
        **R.meta(__file__,Q.__file__,D.__file__))
    return request,h,ix
def produce(n,k,book,initialize=False):
    req,h,ix=proposals(n,k,book)
    d=task.folder(n,req['tag']);stamp=L.digest(h)
    if initialize and not (d/'verified.json').exists():
        rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json'],hash=stamp)
    origin=rec.verify(d,req)
    assert origin['hash']==stamp
    return origin,h,ix
def stage1(a,book):
    proof=book[0];keys=proof['models'];tag='multiProof1'
    if a.step=='validate':
        for k in ARMS:
            seq=[len(proposals(n,k,book)[2]) for n in rec.DEV]
            assert bool(sum(seq))==(k in keys)
            print('F5_PASS',k,*seq,flush=True)
        return
    assert keys
    if a.step=='freeze':
        for n in rec.DEV:
            for k in keys:produce(n,k,book)
        W.finish(tag,keys,proof);return
    assert a.step=='write';R.setup()
    for n in rec.DEV:
        ctx=W.common(n,tag)
        for k in keys:
            o,h,ix=produce(n,k,book,True)
            W.write(ctx,tag,k,o,h,Q.layer(h),ix,proof,(__file__,Q.__file__,D.__file__))
            del o,h,ix;gc.collect();torch.cuda.empty_cache()
        del ctx;gc.collect();torch.cuda.empty_cache()
def names(k):
    assert k in ARMS
    return 'proF5'+k,'readF5'+k,'areaF5'+k
def stage2(a,book):
    proof=book[0];keys=proof['models'];tag='multiProof1'
    k=a.arm;assert k in keys
    reg=W.root(tag);rec.match(reg/'verified.json',a.depth)
    data=rec.verify(reg)['request']
    assert data['pin']==proof and data['arms']==keys
    # Authenticate the read-only proposals before extending R44 metadata.
    bound={n:produce(n,k,book) for n in rec.DEV}
    def setup(n,t):
        X,stable,parent,w,dev=W.common(n,t)
        s=data['sets'][f'{n}-{k}'];d=W.dest(n,k,tag);rec.match(d/'verified.json',s)
        r=rec.verify(d);v=r['request']
        origin,h,ix=bound[n]
        assert v['parent']==parent and v['actions']==origin['hash'] and v['pin']==proof
        assert v['selection']==L.digest(dict(ix=ix)) and v['input']==origin['request']['tag']
        obj,sig=W.restore(d,'layer.npz',X,stable,dev,h,Q.layer(h))
        assert sig==r['identity'] and r['summary']['valid']
        ids=sh.numpy(obj['ix']);assert np.isin(ids,ix).all()
        tx=h['task'][ids].astype('i4');assert ((tx>=0)&(tx<24)).all()
        return SimpleNamespace(X=X,stable=stable,dev=dev,pin=parent,donor=obj,tasks=tx,stamp=s,n=n)
    field,read,area=names(k)
    with ExitStack() as ctx:
        if a.step=='area':
            from . import r44_holdarea as area_module
            p=area_module.P;controls=p.controls()
            for n in rec.DEV:
                r,_,_=p.W.source(n,'tasks1',controls);assert r['hash']==controls['book'][str(n)]['digest']
            ctx.enter_context(patch.object(p,'controls',lambda:controls))
        old=F.configure
        def config(stack,pin):
            old(stack,pin);meta=R.meta
            stack.enter_context(patch.object(R,'meta',lambda *y:meta(__file__,*y)))
        for mod,key,value in [(F,'setup',setup),(F,'configure',config),(D,'DEPTH',tag),
                               (F,'FIELD',field),(F,'READ',read),(F,'AREA',area)]:
            ctx.enter_context(patch.object(mod,key,value))
        F.main(SimpleNamespace(stage=a.step,depth=a.depth,scan=None if a.step=='seal' else list(rec.DEV),
                               lock=a.lock,previous=a.previous))
def main():
    p=argparse.ArgumentParser();p.add_argument('step',choices=['validate','write','freeze','model','seal','read','area'])
    p.add_argument('--veto',required=True);p.add_argument('--arm',choices=ARMS)
    p.add_argument('--depth');p.add_argument('--lock');p.add_argument('--previous',nargs=4);a=p.parse_args()
    book=setup_book(a.veto)
    if a.step in ('validate','write','freeze'):stage1(a,book)
    else:stage2(a,book)
if __name__=='__main__':main()
