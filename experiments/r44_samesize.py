"""Source-only 44A controls: modify the original weak parents, never their
identities or count. Use the exact phase objectives and stable masks of split.
"""
from types import SimpleNamespace
import gc,math,argparse
import torch,numpy as np
from . import r44_mask as mask, r44_trial as trial, r44_fast as fast, r44_guard as guard
from .r44_trial import R,L,U,F,T,sh,J,A,B,rec,pack,arr
ORDER={'SameColor':('color',),'SameOpacity':('axis',),'SameScale':('scale',),
       'SameAC':('axis','color'),'SameAll':('scale','axis','color')}
SCALE0=.43
def folder(n,tag,name):
    assert name in ORDER
    return R.location(n,tag,'44A-same')/name
def delta(s,u,rows,fields):
    assert rows.dtype==np.int64 and rows.ndim==1 and len(np.unique(rows))==len(rows)
    touched=np.zeros(len(rows),bool)
    for k in fields:
        v=u[k];orig=s.field[k][rows]
        assert v.shape==orig.shape and v.dtype==orig.dtype and np.isfinite(v).all()
        touched|=(orig!=v).any(-1)
        if k=='scale':assert (v>0).all() and (np.abs(np.log(v.astype('f8')/orig))<.200001).all()
        else:assert (np.abs(v.astype('f8')-orig)<=(.2 if k=='axis' else .15)).all()
    return touched
def patch(s,rows,values):
    if not len(rows):return s
    assert 0<=rows.min()<=rows.max()<len(s.ids['uid']) and (s.ids['uid'][rows]==rows).all()
    assert len(np.unique(rows))==len(rows)
    f=dict(s.field)
    for k,v in values.items():
        assert k in ('color','axis','scale') and len(v)==len(rows)
        x=f[k].copy();x[rows]=v;f[k]=x
    return L.state(f,dict(s.ids),s.next_id)
def expand(scale,x):
    assert scale.shape==x.shape
    return scale*torch.exp(x-SCALE0)
def scale_term(r,x):
    scale=r.scale.index_copy(0,r.idx,expand(r.scale[r.idx],x))
    y,_,_=r.cam(means3D=r.x,means2D=torch.zeros_like(r.x),scales=scale,rotations=r.q,
                 colors_precomp=r.base,opacities=r.op[:,None].contiguous())
    return (y.permute(1,2,0)-r.target).square().mean()
@torch.enable_grad()
def fit(s,rows,samples,names):
    tic=R.now()
    obj=R.gpu(s);idx=F.indices(s,rows)
    views=[F.tape(obj,idx,v,photo) for v,photo in samples]
    before=[F.checks(v,obj) for v in views]
    trace=[];chosen={};times={};proposal={}
    previous=np.mean([w['mse'] for w in before])
    for name in names:
        t=R.now();start=obj[name][idx].detach()
        h=T.COLOR if name=='color' else T.AXIS
        offset=torch.full_like(start,SCALE0) if name=='scale' else start
        def term(j,phase,y):
            r=views[j]
            return scale_term(r,y) if name=='scale' else F.loss(r,name,y)
        first=float(term(0,h.name,offset))
        assert math.isfinite(first)
        solution,hist,p=T.optimize(h,offset,term,[w.key for w in views])
        assert F.history_ok(hist,p)
        assert math.isclose(previous,hist[0]['mse'],rel_tol=1.e-6,abs_tol=3.e-11),(previous,hist[0]['mse'])
        previous=hist[p]['mse']
        if name=='scale':solution=expand(start,solution)
        obj[name]=obj[name].index_copy(0,idx,solution)
        for v in views:
            if name=='scale':v.scale=obj['scale']
            else:v.base,v.op=F.adjusted(v,name,solution)
        for z in hist:z['phase']=name
        trace+=hist;chosen[name]=p;times[name]=R.now()-t;proposal[name]=sh.numpy(solution)
    out=patch(s,rows,proposal)
    real=R.gpu(out)
    assert all(torch.equal(real[k],v) for k,v in obj.items())
    after=[F.checks(v,real) for v in views]
    assert math.isclose(previous,np.mean([b['mse'] for b in after]),rel_tol=1.e-6,abs_tol=3.e-11)
    support=np.stack([F.weights(v) for v in views])
    ok=delta(s,proposal,rows,names)
    opt=dict(chosen=chosen,changed=int(ok.sum()),support=int((support.max(0)>0).sum()),
             before=before,after=after,seconds=R.now()-tic,times=times,history=trace)
    return proposal,ok&(support.max(0)>0),opt
@torch.no_grad()
def protect(drv,X,prior,stable,rows,proposal,ok,limit=8):
    assert not stable[rows].any()
    prev=U.working(prior);n=len(stable)
    trace=[]
    def field(keep):
        return patch(prior,rows[keep],{k:v[keep] for k,v in proposal.items()})
    keep=ok.copy()
    for iteration in range(limit):
        if not keep.any():break
        current=field(keep);new=U.working(current)
        use=rows[keep];m=len(use)
        dom=mask.Domain(X.s,current,stable,'cuda')
        owner=np.full(n+m,-1,dtype='i4')
        owner[use]=owner[n:]=np.arange(m,dtype='i4')
        selected=sh.tensors({k:v[use] for k,v in current.field.items()})
        rejected=np.zeros(m,dtype=bool);unknown=0;failed=0
        for v in R.cameras(X):
            a=R.render(X.obj,v);b=R.render(new.obj,v)
            bad,proof=dom.run(a,b,False)
            if not bad.any():continue
            z,lost,c=U.sparse(drv,prev,selected,v,owner,bad,m)
            rejected|=z;unknown+=lost;failed+=int(bad.sum())
        erase,reason=guard.decide(rejected,m,unknown,iteration,limit)
        trace.append(dict(step=iteration,reason=reason,actions=m,failures=failed,unattributed=unknown,
                          removed=use[erase].tolist()))
        if reason=='pass':break
        keep[np.flatnonzero(keep)[erase]]=False
        if reason!='remove':assert not keep.any();break
    checked=field(keep)
    if keep.any():
        # A partial rollback can weaken originally observed contributors.
        v=fast.verify(X,U.working(checked),stable,False)
        if not all(r['passed'] for r in v):
            trace.append(dict(reason='whole-replay',removed=rows[keep].tolist()))
            keep[:]=False;checked=prior
    return checked,keep,trace
def code(*extra):
    return R.meta(__file__,*[w.__file__ for w in (mask,trial,fast,guard,U,F,T,J,A,B)],*extra)
def resolve(s,name,m,stable=None):
    ids=m['rows'];fields=ORDER[name]
    assert set(m)=={'rows',*fields}
    assert np.all(ids>=0) and np.all(ids<len(s.ids['uid']))
    if stable is not None:assert not stable[ids].any()
    assert delta(s,m,ids,fields).all()
    u=patch(s,ids,{k:m[k] for k in fields})
    assert u.next_id==s.next_id and all(np.array_equal(u.ids[k],z) for k,z in s.ids.items())
    assert all(np.array_equal(u.field[k],s.field[k]) for k in L.FIELDS if k not in fields)
    return u
def recover(b,n,name,s):
    r=b['request'];z=b['scenes'][str(n)]
    assert s.fingerprint==z['base'] and r['constant_count']
    spec=z['candidates'][name]
    d=folder(n,r['edit'],name)
    rec.match(d/'verified.json',spec['receipt']);v=rec.verify(d)
    assert v['request']['start']==s.fingerprint and v['request']['method']==name
    a=arr(d/'accepted.npz')
    assert L.digest(a)==v['delta'] and len(a['rows'])==spec['modified']
    out=resolve(s,name,a)
    assert out.fingerprint==spec['field']==v['end']
    return out
def quality(s,samples):
    o=R.gpu(s);ans=[]
    for v,photo in samples:
        r=R.render(o,v)
        t=torch.as_tensor(np.ascontiguousarray(photo),device='cuda').float()/255.
        ans.append(float((r['rgb']-t).square().mean()))
    return ans
def same(drv,X,part,lock,samples,select,name,tag,rays):
    d=folder(X.n,tag,name);stable=part['stable2']
    req=dict(parent=lock,method=name,tag=tag,start=X.s.fingerprint,selection=select.digest(),
             order='Gap',cap=select.budget,driver=drv.sha,phases=list(ORDER[name]),**code())
    if (d/'verified.json').exists():
        v=rec.verify(d,req);z=resolve(X.s,name,arr(d/'accepted.npz'),stable)
        assert z.fingerprint==v['end'];print('REUSE44SAME',X.n,name,flush=True);return
    assert not d.exists(),d
    rec.put(d/'request.json',req);pack(d/'selection.npz',**select.items())
    torch.cuda.reset_peak_memory_stats();tic=R.now();prior=X.s;accepted=[];stages=[]
    assert select.valid.all() and not stable[select.parents].any()
    assert np.all(part['eligible'][select.parents])
    for j in range(2):
        rows=select.batch(j).parents
        assert len(rows)==T.budgets(select.budget)[j]
        proposal,ok,opt=fit(prior,rows,samples,ORDER[name])
        out,keep,trace=protect(drv,X,prior,stable,rows,proposal,ok)
        assert (keep<=ok).all() and len(rows)==len(ok)
        context=dict(batch=j,total=len(rows),before=prior.fingerprint,after=out.fingerprint,
                     modified=int(keep.sum()),inactive=int((~ok).sum()),remaining=int(ok.sum()),
                     fit=opt,guards=trace)
        rec.put(d/f'phase{j}.json',context);stages.append(context)
        pack(d/f'phase{j}.npz',rows=rows,eligible=ok,keep=keep,**proposal)
        assert patch(prior,rows[keep],{k:z[keep] for k,z in proposal.items()}).fingerprint==out.fingerprint
        accepted.append(rows[keep]);prior=out
        print('FIT_SAME44',X.n,name,j,len(rows),int(ok.sum()),int(keep.sum()),opt['chosen'],flush=True)
    ids=np.concatenate(accepted)
    assert np.isin(ids,select.parents).all()
    data=dict(rows=ids,**{k:prior.field[k][ids] for k in ORDER[name]})
    pack(d/'accepted.npz',**data)
    back=arr(d/'accepted.npz')
    out=resolve(X.s,name,back,stable)
    assert out.fingerprint==prior.fingerprint and L.digest(data)==L.digest(back)
    support=F.evidence(out,ids,samples) if len(ids) else np.zeros((len(samples),0),'f4')
    pack(d/'support.npz',ids=ids,weight=support)
    controls=trial.same_protected(X,out,stable,d,rays)
    if name=='SameColor':
        assert not any(q[k] for q in controls.values() for k in ('all_z','swapped','gained','lost'))
    after=quality(out,samples)
    before=[w['mse'] for w in stages[0]['fit']['before']]
    t=R.now()-tic
    info=dict(scan=X.n,method=name,budget=select.budget,proposed=len(select.parents),
            start=X.s.fingerprint,end=out.fingerprint,constant_count=True,net=0,
            modified=len(ids),live=int((support.max(0)>0).sum()),guard=controls,
            inactive=sum(q['inactive'] for q in stages),
            revoked=sum(q['remaining']-q['modified'] for q in stages),
            choice=[q['fit']['chosen'] for q in stages],fit=sum(q['fit']['seconds'] for q in stages),
            elapsed=t,peak=torch.cuda.max_memory_allocated(),mse_before=before,mse_after=after)
    assert info['proposed']==info['modified']+info['inactive']+info['revoked']
    rec.put(d/'summary.json',info)
    rec.seal(d,req,sorted(z for z in d.iterdir() if z.is_file()),end=out.fingerprint,delta=L.digest(data))
    rec.verify(d,req)
    print('SAME44',X.n,name,len(ids),info['live'],round(t,2),sum(after)/6.,rec.sha(d/'verified.json'),flush=True)
def run(n,a):
    X,part,lock=B.ctx(n,a);d=B.tally_path(n,a.tag);v=rec.verify(d)
    assert all(v['request'][k]==x for k,x in lock.items())
    score,order=B.replay_data(X,part,d)
    select=A.propose(X,part,score,order,'Gap',a.budget)
    h=rec.read(R.location(n,a.parent)/'verified.json',lock['parent'])
    samples=F.examples(X)
    drv=J.engine(R.location(n,a.output,'44A-samedriver'))
    assert drv.sha==v['game']
    J.arithmetic(drv)
    for name in a.arms:
        same(drv,X,part,dict(**lock,votes=rec.sha(d/'verified.json')),samples,select,name,a.output,h['rays'])
        gc.collect();torch.cuda.empty_cache()
def seal(a):
    from . import r44_submit as base
    assert a.book=='anchor' and a.key=='Parent'
    b=base.prev.book_read(a.book)
    assert b['stamp']==a.seal and b['request']['arm']=='K'
    req=dict(tag=a.tag,parent=a.parent,book=a.book,key=a.key,seal=a.seal,order=a.order,edit=a.edit,
        cap=a.budget,arms=a.arms,scans=list(rec.DEV),constant_count=True,**code(base.__file__))
    dest=base.folder(a.tag);scenes={};table=[]
    for n in rec.DEV:
        s,parent=base.parent(n,a)
        h,u,part=R.load_saved(R.location(n,a.parent))
        assert h['request']['field']==u.fingerprint==s.fingerprint
        sel={};reference=None
        for k in a.arms:
            d=folder(n,a.edit,k);v=rec.verify(d);r=v['request']
            assert all(req['code'][f]==x for f,x in r['code'].items())
            assert r['method']==k and r['parent']==parent and r['start']==s.fingerprint
            assert r['cap']==a.budget and r['order']=='Gap' and r['phases']==list(ORDER[k])
            pick=arr(d/'selection.npz')
            assert L.digest(pick)==r['selection'] and len(pick['parents'])==a.budget
            if reference is None:reference=r['selection']
            assert reference==r['selection']
            info=rec.read(d/'summary.json')
            data=arr(d/'accepted.npz')
            assert np.isin(data['rows'],pick['parents']).all()
            z=resolve(s,k,data,part['stable2'])
            assert z.fingerprint==v['end']==info['end'] and L.digest(data)==v['delta']
            assert info['constant_count'] and info['net']==0
            assert len(data['rows'])==info['modified']
            checks=base.rows(d)
            assert len(checks)==36 and sum(int(z['stable']) for z in checks)==h['rays']
            assert all(y['passed']=='True' and int(y['bad'])==0 for y in checks)
            row=dict(scan=n,arm=k,receipt=rec.sha(d/'verified.json'),commit=r['commit'],field=z.fingerprint,
                depth_static=(k=='SameColor' or not info['modified']),selection=r['selection'],
                **{key:info[key] for key in ('net','proposed','modified','live','inactive','revoked','elapsed','peak','fit')})
            sel[k]=row;table.append(row)
            print('REGISTERSAME44',n,k,row['modified'],row['receipt'],flush=True)
        scenes[str(n)]=dict(parent=parent,base=s.fingerprint,candidates=sel)
    assert len(set(row['commit'] for row in table))==1
    rec.put(dest/'inventory.json',dict(request=req,scenes=scenes))
    rec.table(dest/'edits.csv',table)
    rec.seal(dest,req,[dest/'inventory.json',dest/'edits.csv'])
    z=base.read(a.tag);assert z['scenes']==scenes
    print('BOOK44',a.tag,len(table),z['stamp'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('run','seal'))
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    for j in ('book','key','seal','parent','tag','order','edit','output'):p.add_argument('--'+j)
    p.add_argument('--arms',nargs='+',choices=ORDER,required=True)
    p.add_argument('--budget',type=int,choices=T.BUDGETS,default=25401)
    a=p.parse_args();assert a.tag.isalnum() and len(set(a.arms))==len(a.arms)
    if a.action=='seal':seal(a)
    else:
        assert a.scan and a.output.isalnum()
        R.setup()
        for n in a.scan:run(n,a);gc.collect();torch.cuda.empty_cache()
