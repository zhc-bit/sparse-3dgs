"""44F9. Enforce full-frame CapLive commitments before the side-view layer.
The real additional depth control is handled as a separate arm.
"""
from . import r44_nativeadd as X,r44_realcap as D,r44_fprotected as E
from .r44_nativeadd import Z,H,Q,rec,R,sh,L,rk,torch,np,gc,argparse,Path,aperture,B,DEV,NATIVE,rows
PIN='9e831957a78106f04b4ed4e8225b6b1d5568036694f821d438ab3998ec9b56b2'
DEPTH='ab032223666256b99ad276becaf4074d9beed81c134e7333615dcf18ecc19491'
KEYS=('NativeCheck','NoPoseCheck','SwappedCheck','ErasedCheck','DepthCheck')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results'/'44F-fullAdd'/t)
def folder(t,n,k):
    assert n in DEV and k in KEYS
    return root(t)/k/f'scan{n}'
def fetch(n,k,book):
    if k!='DepthCheck':return X.fetch(n,k,book)
    E.DEPTH=DEPTH
    s=E.setup(n,'refF9')
    v=s.donor
    assert len(s.tasks)==len(v['ix'])
    return v,s.tasks,dict(pool=DEPTH,protected=s.stamp,field=L.digest(B.payload(v)),task=L.digest(dict(x=s.tasks)))
def path(v,ctx,a,cost=False):
    return H.render(ctx,ctx.base,a,v,cost=cost)
def flatten(v,m,y,ix,task,j):
    px=sh.numpy(torch.where((y['id']>=m).flatten())[0])
    loc=sh.numpy(y['id']).ravel()[px].astype('i8')-m
    u=np.column_stack((px%v.width,px//v.width));z=sh.numpy(y['z']).ravel()[px]
    return dict(x=R.P.unproject(u,z.astype('f8'),v.k,v.e)*1000.,act=ix[loc],task=task[loc],
        view=np.full(len(px),j,'i2'),pixel=px.astype('i4'))
@torch.no_grad()
def inspect(ctx,a,tasks,reload):
    X=ctx.X;ix=sh.numpy(a['ix']);rows=[];counts=[];credits=[];cloud=[]
    for j,v in enumerate(X.actual+X.virtual+list(aperture.offset(X))):
        virtual=12<=j<84
        ref,y,w,z,c=path(v,ctx,a,cost=virtual)
        assert w['passed'] and w['old']==len(ctx.base['row']) and w['new']==len(ix)
        if j<12:
            assert not any(w[k] for k in ('id_or_z','alpha','rgb','gained','active'))
            assert all(torch.equal(ref[k],y[k]) for k in ref)
            if v.key.startswith('work-'):assert np.array_equal(sh.numpy(ref['z']),X.Z[list(rec.INPUTS).index(v.source)])
        if reload:
            cam,g=R.forward(X.obj,v)
            u=B.weights(ctx.base,v,('Local',))['Local']
            restored=B.render(v,cam,B.combine(g,ctx.base,u))
            if v.role=='source':
                raw=R.render(X.obj,v)
                assert H.test(raw,y,True)['passed']
            assert all(torch.equal(restored[k],ref[k]) for k in ref),(v.key,j)
            w.update(deletion=L.digest(R.cpu(restored)),result=L.digest(R.cpu(y)),depth=R.digest(y['z']))
        rows.append(dict(idx=j,**w))
        if virtual:
            counts.append(z);credits.append(c)
            if reload:cloud.append(flatten(v,len(X.obj['xyz'])+len(ctx.base['row']),y,ix,tasks,j-12))
        if j in (11,47,83,107):print('FULL_BASE_ADD',ctx.n,int(reload),j+1,sum(x['new_median'] for x in rows),flush=True)
    assert len(rows)==108 and len(counts)==len(credits)==72
    pts={k:np.concatenate([x[k] for x in cloud]) for k in cloud[0]} if cloud else {}
    return rows,np.stack(counts),np.stack(credits),pts
def signature():
    return R.meta(__file__,B.__file__,H.__file__,Q.__file__,Z.__file__,X.__file__,D.__file__,E.__file__,aperture.__file__)
def write(t,ctx,k,book):
    n=ctx.n;d=folder(t,n,k);start=R.now();torch.cuda.reset_peak_memory_stats()
    src,tasks,key=fetch(n,k,book)
    ctx.donor=src
    ids,dist,limit=H.choose(ctx,ctx.base,ctx.label)
    assert (dist[ids]>=1.).all() and len(ids)<=limit
    req=dict(cap=PIN,policy=ctx.label,limit=limit,selected=L.digest(dict(x=ids)),scan=n,tag=t,arm=k,root=NATIVE,source=ctx.X.req,proposal=key,**signature())
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    initial=ids.copy();attempts=[]
    for j in range(5):
        a=B.reduced(src,B.move(ids))
        rows,nz,cred,_=inspect(ctx,a,tasks[ids],False)
        good=cred.max(0)>0
        assert not ((nz.max(0)>0)&~good).any()
        attempts+= [dict(pass_id=j,**v) for v in rows]
        if good.all():break
        ids=ids[good]
    else:raise AssertionError('Inactive donors left after five passes')
    rk.pack(d/'selection.npz',index=ids,candidates=initial,mm=dist,task=tasks[ids],eligible=sh.numpy(src['ix']))
    rk.pack(d/'layer.npz',**B.payload(a));fresh=B.restore(rk.arr(d/'layer.npz'))
    assert L.digest(B.payload(a))==L.digest(B.payload(fresh))
    replay,med,weight,cloud=inspect(ctx,fresh,tasks[ids],True)
    assert np.array_equal(nz,med) and (weight.max(0)>0).all() and int(med.sum())==len(cloud['x'])
    assert all(int(x['id_or_z'])==0 for x in replay)
    rk.pack(d/'virtual.npz',**cloud);rk.pack(d/'credits.npz',medians=med,positive=weight)
    assert L.digest(cloud)==L.digest(rk.arr(d/'virtual.npz'))
    live=med.max(0)>0
    info=dict(scan=n,arm=k,count=len(tasks),parent=len(ctx.base["row"]),allowed=limit,chosen=len(initial),retained=len(ids),active=int(live.sum()),tasks=len(np.unique(tasks[ids][live])),
        unique=int(len(np.unique(sh.numpy(a['row'])))),virtual=len(cloud['x']),retry=sum(x['retries'] for x in replay),
        source_bad=sum(x['id_or_z'] for x in replay[:12]),id_or_z=sum(x['id_or_z'] for x in replay),
        max_alpha=max(x['alpha'] for x in replay),max_rgb=max(x['rgb'] for x in replay))
    assert info['unique']==len(ids)
    rec.table(d/'reload.csv',replay);rec.table(d/'trial.csv',attempts);rec.table(d/'summary.csv',[info])
    files=[d/k0 for k0 in ('request.json','trial.csv','reload.csv','summary.csv','layer.npz','selection.npz','virtual.npz','credits.npz')]
    rec.seal(d,req,files,summary=info,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('FULL_BASE_WRITTEN',n,k,len(ids),info['active'],info['tasks'],len(cloud['x']),flush=True)
def lock(t,k,label):
    pins={};out=[]
    for n in DEV:
        d=folder(t,n,k);a=rec.verify(d);q=a['request']
        assert q['cap']==PIN and q['policy']==label and q['root']==NATIVE and q['tag']==t and q['scan']==n and q['arm']==k
        assert all(q[key]==value for key,value in signature().items())
        pins[str(n)]=rec.sha(d/'verified.json');z=a['summary']
        assert z['source_bad']==z['id_or_z']==0 and len(rows(d/'reload.csv'))==108
        assert z['retained']<=z['chosen']<=z['allowed'] and z['parent']+z['allowed']<=H.MAX
        assert z['retained']==z['unique'] and max(z['max_alpha'],z['max_rgb'])<=.01
        out.append(dict(**z,seconds=a['seconds'],peak=a['peak']))
    p=root(t)/k/'sealed';q=dict(cap=PIN,policy=label,tag=t,key=k,pins=pins,root=NATIVE,**signature())
    rec.table(p/'all.csv',out);rec.seal(p,q,[p/'all.csv']);rec.verify(p,q)
    print('CAP_ADD_LOCK',k,rec.sha(p/'verified.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['check','run','lock'])
    p.add_argument('--tag',default='frontC1');p.add_argument('--arms',choices=KEYS,nargs='+',default=list(KEYS))
    p.add_argument('--parents',choices=list(D.BUDGET),nargs='+',default=list(D.BUDGET))
    z=p.parse_args();assert __debug__ and z.tag.isalnum()
    reg=D.book('fullcap1',PIN)
    if z.phase=='lock':
        for label in z.parents:
            for k in z.arms:lock(z.tag+label,k,label)
    else:
        R.setup();R.renderer.check_id();book=X.ledger()
        for n in DEV:
            ctx=D.context(n,z.tag)
            for label in z.parents:
                ctx.label=label;ctx.base=D.load(n,label,reg,ctx)
                for k in z.arms:
                    if z.phase=='check':
                        a,tx,s=fetch(n,k,book);ctx.donor=a
                        ids,dist,limit=H.choose(ctx,ctx.base,label)
                        print('CHECK_CAP',n,label,k,len(tx),len(ids),limit,flush=True)
                    else:write(z.tag+label,ctx,k,book)
                    gc.collect();torch.cuda.empty_cache()
            del ctx;gc.collect();torch.cuda.empty_cache()
