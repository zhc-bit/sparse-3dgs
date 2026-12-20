"""44F8. Put a real side-view layer directly over native K.
No reference surface, test image, or measured depth is opened when selecting this layer.
"""
from . import r44_f6bridge as Z,r44_nativefield as F
from .r44_f6bridge import H,D,Q,W,rec,R,sh,L,rk,torch,np,gc,argparse,SimpleNamespace,Path
from .r44_hold import aperture,B
import csv
DEV=F.DEV
NATIVE='594a678c512fec2540d9adcd424c9608ea82d2e3e5fa6a305750dadc030f50e4'
TWIN='65a80033a02fc1b1ed5049a68bef071ff83f94a60e9c1c320a4e969464f7acc1'
POOL='220ef1f95c2cf99d3d721491378d7a9785690aeebc6cd4d0796c1582e71d00cb'
KEYS=('Replay','NativeCheck','NoPoseCheck','SwappedCheck','ErasedCheck','MatchedCheck','Specific','RGBJoint')
assert set(KEYS[1:])==set(Z.ARMS)
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results'/'44F-native'/t)
def folder(t,n,k):
    assert n in DEV and k in KEYS
    return root(t)/k/f'scan{n}'
def rows(f):
    with rec.checked(f).open() as x:return list(csv.DictReader(x))
def parent(t,n):
    X,_=F.restore(n,'full3',NATIVE)
    dev=aperture.engine(n,'meet'+t)
    return SimpleNamespace(X=X,n=n,dev=dev)
def empty(a):
    # Empty secondary layer delegates all front depths and opacity to native K.
    return dict(layer=tuple(x[:0] for x in a['layer']),row=a['row'][:0],proxy=a['proxy'][:,:0],base=a['base'][:0],scan=a['scan'],f=a['f'])
def ledger():
    path=W.root('multiProof2')
    rec.match(path/'verified.json',POOL);p=rec.verify(path)['request']
    info=Z.setup_book(p['pin']['veto'])
    assert p['pin']==info[0] and p['arms']==list(Z.ARMS)
    return p,info
def fetch(n,k,z):
    p,info=z;name='NativeCheck' if k=='Replay' else k
    req,h,ids=Z.proposals(n,name,info)
    sig=p['sets'][str(n)+'-'+name];d=W.dest(n,name,'multiProof2')
    rec.match(d/'verified.json',sig);doc=rec.verify(d);v=doc['request']
    assert v['key']==name and v['scan']==n and v['pin']==info[0] and doc['summary']['valid']
    assert v['actions']==L.digest(h) and v['selection']==L.digest(dict(ix=ids))
    raw=rk.arr(d/'layer.npz');assert L.digest(raw)==doc['identity']
    source=B.restore(raw);a=source
    key='all';history=sig
    if k=='Replay':
        field=Z.names(name)[0];key='Low' if n==37 else 'Mid'
        table=rec.read(rec.base(44)/'results/44F-protected-lock'/field/'sealed.json',TWIN)
        q=R.location(n,field,'44F-protected')/key;history=table['files'][str(n)+'-'+key]
        rec.match(q/'verified.json',history);record=rec.verify(q)
        assert record['request']['donor']==sig and record['request']['donor_lock']==POOL
        sel=rk.arr(q/'selection.npz')
        a=B.reduced(source,B.move(sel['index'].astype('i8')))
        assert L.digest(B.payload(a))==L.digest(rk.arr(q/'addition.npz'))
    ix=sh.numpy(a['ix'])
    assert np.isin(ix,ids).all() and np.array_equal(sh.numpy(a['row']),h['id'][ix])
    assert all(torch.equal(x,y) for x,y in zip(B.pick(Q.layer(h),a['ix']),a['layer']))
    tasks=h['task'][ix].astype('i4')
    assert ((tasks>=0)&(tasks<24)).all() and len(ix)<=H.MAX
    return a,tasks,dict(pool=POOL,protected=sig,origin=history,policy=key,field=L.digest(B.payload(a)),
        pool_count=len(source['ix']),eligible=len(ids),armsource=name,inputs=req['images'],task=L.digest(dict(x=tasks)))
def path(v,ctx,a,cost=False):
    return H.render(ctx,empty(a),a,v,cost=cost)
def flatten(v,x,y,ix,task,j):
    px=sh.numpy(torch.where((y['id']>=len(x.obj['xyz'])).flatten())[0])
    loc=sh.numpy(y['id']).ravel()[px].astype('i8')-len(x.obj['xyz'])
    u=np.column_stack((px%v.width,px//v.width));z=sh.numpy(y['z']).ravel()[px]
    return dict(x=R.P.unproject(u,z.astype('f8'),v.k,v.e)*1000.,act=ix[loc],task=task[loc],
        view=np.full(len(px),j,'i2'),pixel=px.astype('i4'))
@torch.no_grad()
def inspect(ctx,a,tasks,reload):
    X=ctx.X;ix=sh.numpy(a['ix']);rows=[];counts=[];credits=[];cloud=[]
    for j,v in enumerate(X.actual+X.virtual+list(aperture.offset(X))):
        virtual=12<=j<84
        ref,y,w,z,c=path(v,ctx,a,cost=virtual)
        assert w['passed'] and w['old']==0 and w['new']==len(ix)
        if j<12:
            assert not any(w[k] for k in ('id_or_z','alpha','rgb','gained','active'))
            assert all(torch.equal(ref[k],y[k]) for k in ref)
            if v.key.startswith('work-'):assert np.array_equal(sh.numpy(ref['z']),X.Z[list(rec.INPUTS).index(v.source)])
        if reload:
            restored=R.render(X.obj,v)
            assert all(torch.equal(restored[k],ref[k]) for k in ref),(v.key,j)
            w.update(deletion=L.digest(R.cpu(restored)),result=L.digest(R.cpu(y)),depth=R.digest(y['z']))
        rows.append(dict(idx=j,**w))
        if virtual:
            counts.append(z);credits.append(c)
            if reload:cloud.append(flatten(v,X,y,ix,tasks,j-12))
        if j in (11,47,83,107):print('NATIVE_ADD',ctx.n,int(reload),j+1,sum(x['new_median'] for x in rows),flush=True)
    assert len(rows)==108 and len(counts)==len(credits)==72
    pts={k:np.concatenate([x[k] for x in cloud]) for k in cloud[0]} if cloud else {}
    return rows,np.stack(counts),np.stack(credits),pts
def signature():
    return R.meta(__file__,B.__file__,H.__file__,Q.__file__,Z.__file__,F.__file__,aperture.__file__)
def write(t,ctx,k,book):
    n=ctx.n;d=folder(t,n,k);start=R.now();torch.cuda.reset_peak_memory_stats()
    src,tasks,key=fetch(n,k,book)
    req=dict(scan=n,tag=t,arm=k,root=NATIVE,source=ctx.X.req,proposal=key,**signature())
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    ids=np.arange(len(tasks),dtype='i8');attempts=[]
    for j in range(5):
        a=B.reduced(src,B.move(ids))
        rows,nz,cred,_=inspect(ctx,a,tasks[ids],False)
        good=cred.max(0)>0
        assert not ((nz.max(0)>0)&~good).any()
        attempts+= [dict(pass_id=j,**v) for v in rows]
        if good.all():break
        ids=ids[good]
    else:raise AssertionError('Inactive donors left after five passes')
    rk.pack(d/'selection.npz',index=ids,task=tasks[ids],eligible=sh.numpy(src['ix']))
    rk.pack(d/'layer.npz',**B.payload(a));fresh=B.restore(rk.arr(d/'layer.npz'))
    assert L.digest(B.payload(a))==L.digest(B.payload(fresh))
    replay,med,weight,cloud=inspect(ctx,fresh,tasks[ids],True)
    assert np.array_equal(nz,med) and (weight.max(0)>0).all() and int(med.sum())==len(cloud['x'])
    assert all(int(x['id_or_z'])==0 for x in replay)
    rk.pack(d/'virtual.npz',**cloud);rk.pack(d/'credits.npz',medians=med,positive=weight)
    assert L.digest(cloud)==L.digest(rk.arr(d/'virtual.npz'))
    live=med.max(0)>0
    info=dict(scan=n,arm=k,count=len(tasks),retained=len(ids),active=int(live.sum()),tasks=len(np.unique(tasks[ids][live])),
        unique=int(len(np.unique(sh.numpy(a['row'])))),virtual=len(cloud['x']),retry=sum(x['retries'] for x in replay),
        source_bad=sum(x['id_or_z'] for x in replay[:12]),id_or_z=sum(x['id_or_z'] for x in replay),
        max_alpha=max(x['alpha'] for x in replay),max_rgb=max(x['rgb'] for x in replay))
    assert info['unique']==len(ids)
    rec.table(d/'reload.csv',replay);rec.table(d/'trial.csv',attempts);rec.table(d/'summary.csv',[info])
    files=[d/k0 for k0 in ('request.json','trial.csv','reload.csv','summary.csv','layer.npz','selection.npz','virtual.npz','credits.npz')]
    rec.seal(d,req,files,summary=info,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('NATIVE_WRITTEN',n,k,len(ids),info['active'],info['tasks'],len(cloud['x']),flush=True)
def lock(t,k):
    pins={};out=[]
    for n in DEV:
        d=folder(t,n,k);a=rec.verify(d);q=a['request']
        assert q['root']==NATIVE and q['tag']==t and q['scan']==n and q['arm']==k
        assert all(q[key]==value for key,value in signature().items())
        pins[str(n)]=rec.sha(d/'verified.json');z=a['summary']
        assert z['source_bad']==z['id_or_z']==0 and len(rows(d/'reload.csv'))==108
        assert z['retained']==z['unique'] and max(z['max_alpha'],z['max_rgb'])<=.01
        out.append(dict(**z,seconds=a['seconds'],peak=a['peak']))
    p=root(t)/k/'sealed';q=dict(tag=t,key=k,pins=pins,root=NATIVE,**signature())
    rec.table(p/'all.csv',out);rec.seal(p,q,[p/'all.csv']);rec.verify(p,q)
    print('NATIVE_APPEND_LOCK',k,rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['check','run','lock'])
    p.add_argument('--tag',default='native1');p.add_argument('--arms',choices=KEYS,nargs='+',default=list(KEYS))
    z=p.parse_args();assert __debug__ and z.tag.isalnum()
    if z.phase=='lock':
        for k in z.arms:lock(z.tag,k)
    else:
        R.setup();R.renderer.check_id();book=ledger()
        for n in DEV:
            if z.phase=='run':ctx=parent(z.tag,n)
            for k in z.arms:
                if z.phase=='check':
                    a,tx,s=fetch(n,k,book)
                    print('PREFLIGHT',n,k,len(tx),len(np.unique(tx)),flush=True)
                else:write(z.tag,ctx,k,book)
                gc.collect();torch.cuda.empty_cache()
