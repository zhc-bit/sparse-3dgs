"""R44A train-only release trials. Seal an independently reloadable append layer."""
import argparse,gc
import torch,numpy as np
from . import r44_backlayer as B
from .r44_backlayer import ind,R,O,L,P,cap,rec,sh,rk
@torch.no_grad()
def one(dev,X,stable,w,Z,diag,order,request,n,key,tag,budget):
    t=R.now();torch.cuda.reset_peak_memory_stats()
    mode=B.modes(key)
    k='Pivot' if key in ('Matched','Plane')+B.aperture.LAWS else key
    idx=order[k][:budget]
    d=B.outdir(n,tag,budget,key)
    req=dict(**request,name=key,release=list(mode),order=k,selection=R.digest(idx))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE_REAR44',n,key,flush=True);return
    rec.put(d/'request.json',req)
    a,indices,denied,foot,cost=B.prep(dev,X,stable,w,Z,diag,key,idx)
    if key in B.aperture.LAWS:
        B.aperture.solve(dev,X,stable,a,key)
    fixed=B.payload(a)
    assert len(a['row'])==len(idx)-int(denied.sum())
    t1=R.now()
    trace=[];checks=[];seconds=0.;t2=t1
    for stage in range(3):
        tic=R.now()
        a,changes,z=B.guardall(dev,X,stable,a,mode)
        trace+= [dict(phase=stage,**e) for e in changes]
        checks+=[dict(phase=stage,**x) for x in z]
        seconds+=R.now()-tic
        live,virtual,credit=B.admits(X,a,mode)
        kept=live
        print('REAR44_GUARD',n,key,stage,len(kept),int(kept.sum()),[len(y['rejected']) for y in changes],flush=True)
        if bool(kept.all()):break
        if stage==2:
            kept=torch.zeros_like(kept)
        trace.append(dict(phase=stage,reason='inactive' if stage<2 else 'inactive-limit',
                          rejected=sh.numpy(a['row'][~kept]).tolist()))
        a=B.reduced(a,torch.where(kept)[0])
    else:
        assert not len(a['row'])
        live,virtual,credit=B.admits(X,a,mode)
    t2=R.now()
    def reload(p,a):
        data=B.payload(a)
        rk.pack(d/p,**data);r=rk.arr(d/p)
        assert L.digest(r)==L.digest(data)
        fresh=B.restore(r)
        assert torch.equal(diag['id'][fresh['ix']].long(),fresh['row'])
        source=Z['T' if key=='Plane' else 'N']
        assert all(torch.equal(x,y) for x,y in zip(B.pick(source,fresh['ix']),fresh['layer']))
        assert all(torch.equal(fresh[k],a[k]) for k in ['proxy','row','base','ix'])
        if key in B.aperture.LAWS:
            assert fresh['law']==key
            assert all(torch.equal(fresh[k],a[k]) for k in ('centres','caps'))
            B.aperture.attach(fresh,X.obj,stable,dev)
        return fresh,L.digest(r)
    test,hash0=reload('before_check.npz',a)
    results=B.replay(X,stable,test,mode)
    rec.table(d/'before_check.csv',results)
    if not all(q['passed'] for q in results):
        trace.append(dict(phase=3,reason='replay-failed',rejected=sh.numpy(a['row']).tolist()))
        a=B.reduced(a,a['row'][:0]);live,virtual,credit=B.admits(X,a,mode)
    final,identity=reload('layer.npz',a)
    if identity!=hash0:
        assert not len(a['row'])
        results=B.replay(X,stable,final,mode)
    assert all(q['passed'] for q in results)
    original=sh.numpy(indices)
    block=sh.numpy(denied)
    assert len(np.unique(original))==len(original)
    disc=[i for e in trace for i in e['rejected']]
    restored=sh.numpy(final['row'])
    np.testing.assert_array_equal(np.sort(np.r_[restored,np.asarray(disc,'i8')]),np.sort(fixed['row']))
    assert len(np.unique(restored))==len(restored)
    assert not np.isin(sh.numpy(final['ix']),original[block]).any()
    assert len(restored)==len(live) and bool(live.all())
    out=B.summary(n,key,mode,budget,original,final,block,results,virtual,credit)
    rec.table(d/'footprints.csv',foot)
    rec.put(d/'decisions.json',dict(rejections=trace,guard=checks,optical=cost))
    rk.pack(d/'proposal.npz',selection=original,selection_id=sh.numpy(diag['id'][indices]),
            denied=block,safe_id=fixed['row'],safe_weight=fixed['base'])
    rec.table(d/'reload.csv',results);rec.table(d/'virtual.csv',virtual)
    rk.pack(d/'contribution.npz',row=restored,**credit)
    rec.table(d/'summary.csv',out)
    keep='request.json proposal.npz footprints.csv decisions.json before_check.npz before_check.csv layer.npz reload.csv virtual.csv contribution.npz summary.csv'.split()
    stats=dict(identity=identity,summary=out,parent_unchanged=X.s.fingerprint,ptx=dev.sha,mesh=X.req['parent'].get('mesh'),
               seconds=R.now()-t,init_seconds=t1-t,protected_seconds=seconds,virtual_seconds=t2-t1-seconds,
               reload_seconds=R.now()-t2,peak=torch.cuda.max_memory_allocated(),candidate_digest=L.digest(fixed))
    rec.seal(d,req,[d/p for p in keep],**stats);rec.verify(d,req)
    for r in out:
        print('REAR44',n,key,r['release'],r['proposed'],r['conflict'],r['revoked'],r['live'],r['median'],r['gained'],r['gain_new'],r['lost'],round(stats['seconds'],2),flush=True)
def run(n,args):
    X,part,pin=ind.parent(n)
    d=ind.pathsaved(n,args.pool)
    g=rec.verify(d);con=g['request']
    assert con['tag']==args.pool and con['source']==X.req and con['parent']==pin and con['book']==ind.ORIGIN
    w,_=ind.charts(X)
    pool=rk.arr(d/'pool.npz');order=rk.arr(d/'ranking.npz')
    assert L.digest(pool)==g['source'] and L.digest(order)==g['order_digest']
    assert np.array_equal(w['z'],pool['chart'])
    Z,diag=ind.expand(pool);del pool
    assert len(diag['id'])==g['rows']['picked'] and set(order)==set(ind.NAMES)
    dev=B.aperture.engine(n,args.tag)
    B.aperture.selftest(dev)
    req=dict(scan=n,parent=pin,source=X.req,tag=args.tag,pool=args.pool,pool_sha=rec.sha(d/'verified.json'),
             budget=args.budget,seed=360400+n,limit=8,clearance_mm=5,**B.meta(__file__))
    for key in args.arms:
        one(dev,X,part['stable2'],w,Z,diag,order,req,n,key,args.tag,args.budget)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=rec.DEV)
    p.add_argument('--tag',required=True);p.add_argument('--pool',default='ind1')
    p.add_argument('--arms',nargs='+',choices=B.MODES,required=True)
    p.add_argument('--budget',type=int,default=25401,choices=ind.SIZES)
    a=p.parse_args();assert a.tag.isalnum() and a.pool.isalnum()
    assert len(a.arms)==len(set(a.arms)) and len(a.scan)==len(set(a.scan))
    R.setup()
    for n in a.scan:run(n,a);gc.collect();torch.cuda.empty_cache()
