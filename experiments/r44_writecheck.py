"""R44D. Append sealed actions, jointly protect every source and test deletion.
No truth, extra photo or evaluation camera is requested by this program.
"""
import argparse,gc
import numpy as np
import torch
from . import r44_marginrun as m
from .r44_marginrun import B,R,f,L,rec,rk,sh,ind,task
from .r44_backlayer import query,cap,aperture,par
GROUP='1f5f50e5e9563562e7559ad70bfe9e458e25fb7726826f5f0bebede6cb91c455'
KEYS={'Null':'tasks1','Original':'tasks1','Marginal':'fixed2','Spread':'spread2'}
MODE=('Local',)

def original():
    a=m.book()
    return {'tasks1':a,**m.validate('compare2',GROUP)}
def dest(n,key,tag):
    assert key.isalnum()
    return rec.checked(R.location(n,tag,'44D-write')/key)
def root(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(44)/'results'/'44D-ready'/tag)
def source(n,tag,b):
    q,h,z=task.loadset(n,tag)
    assert b['book'][str(n)]['digest']==q['hash'] and b['anchor']==ind.ORIGIN
    assert tag in ('tasks1','fixed2','spread2','free2')
    return q,h,z
def common(n,tag):
    X,part,pin=ind.parent(n)
    w,_=ind.charts(X)
    dev=aperture.engine(n,tag);aperture.selftest(dev)
    return X,part['stable2'],pin,w,dev
def protocol(*extra):
    return B.meta(task.__file__,f.__file__,m.__file__,m.M.__file__,__file__,*extra)
def prepare(dev,X,stable,w,h,z,pick):
    # The immutable row number is the packed N/T alternate index; id is the base seed.
    assert pick.ndim==1 and pick.dtype==np.int64 and (pick>=0).all() and len(pick)<=f.CAP
    assert np.all(np.diff(pick)>0)
    assert np.all(h['legal'][pick]&(h['task'][pick]>=0)&(h['kind'][pick]!=2))
    assert len(np.unique(h['id'][pick]))==len(pick)
    ix=B.move(pick);depth=query.depth_behind(z[0][ix],w)
    denied=sh.numpy(~depth)
    ix=ix[depth]
    good=B.pick(z,ix)
    assert (good[4]==.86).all()
    rows=[];u=z[0].new_ones(4,len(ix))
    if len(ix):
        for v in X.actual:
            _,G=R.forward(X.obj,v)
            d=cap.bound35(dev,G,good,good,v.k,v.e,v.height,v.width,u)[0]
            rows.append(dict(view=v.key,limited=int((u[0]<1).sum()),**d))
        assert torch.equal(u[0],u[1])
    proxy=par.proxy36(w,good[0]) if len(ix) else z[0].new_empty((3,0,3),dtype=torch.float64)
    a=dict(layer=good,ix=ix,row=B.move(h['id'][pick].astype('i8'))[depth],base=u[0].clone(),
       proxy=proxy,scan=X.n,f=float(np.mean(w['K'][:,(0,1),(0,1)])))
    if len(ix):aperture.solve(dev,X,stable,a,'CapLive')
    return a,rows,denied
def restore(d,name,X,stable,dev,h,z):
    raw=rk.arr(d/name)
    a=B.restore(raw)
    if 'law' in a:
        assert a['law']=='CapLive'
        aperture.attach(a,X.obj,stable,dev)
    assert a['scan']==X.n and torch.equal(a['row'],B.move(h['id'])[a['ix']].long())
    assert len(torch.unique(a['row']))==len(a['ix'])
    assert all(torch.equal(x,y) for x,y in zip(B.pick(z,a['ix']),a['layer']))
    return a,L.digest(raw)
def task_counts(n,key,h,pick,a,evidence):
    active=sh.numpy(a['ix'])
    t=h['task'];hits=evidence['median_Local'];credit=evidence['weights_Local']
    assert hits.shape==credit.shape==(72,len(active)) and (credit.max(0)>0).all()
    out=[]
    for i in range(len(h['centres'])):
        w=t[active]==i
        k=active[w]
        out.append(dict(scan=n,arm=key,task=i,total=int((t==i).sum()),pick=int((t[pick]==i).sum()),
            live=int(w.sum()),N=int((h['kind'][k]==0).sum()),T=int((h['kind'][k]==1).sum()),
            median=int((hits[:,w].max(0)>0).sum()),rays=int(hits[:,w].sum()),
            views=int((hits[:,w].sum(1)>0).sum()),energy=float(credit[:,w].astype('f8').sum())))
    assert sum(x['live'] for x in out)==len(active) and sum(x['pick'] for x in out)==len(pick)
    return out
def zero(X,key):
    rows=[]
    for v in X.actual+X.virtual:
        before=R.render(X.obj,v)
        cam,G=R.forward(X.obj,v)
        # Delete the append-only layer by dropping it completely and exercising the second path.
        after=B.render(v,cam,G)
        sig=L.digest(R.cpu(before))
        assert sig==L.digest(R.cpu(after))
        rows.append(dict(view=v.key,arm=key,role=v.role,hit=int((after['id']>=0).sum()),pixels=v.height*v.width,hash=sig))
    assert len(rows)==84
    return rows
@torch.no_grad()
def write(context,tag,key,origin,h,z,pick,proof,extra=()):
    X,stable,pin,w,dev=context;n=X.n;d=dest(n,key,tag)
    torch.cuda.reset_peak_memory_stats();start=R.now()
    assert origin['request']['parent']==pin and origin['request']['source']==X.req
    req=dict(scan=n,tag=tag,key=key,pin=proof,parent=pin,actions=origin['hash'],input=origin['request']['tag'],
         selection=L.digest(dict(ix=pick)),keep=f.CAP,release='CapLive',**protocol(*extra))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSED44D',n,key,flush=True);return
    rec.put(d/'request.json',req)
    a,cost,denied=prepare(dev,X,stable,w,h,z,pick)
    safe=B.payload(a)
    checks=[];trace=[]
    print('READY44D',n,key,len(pick),len(a['ix']),flush=True)
    for stage in range(3):
        a,log,check=B.guardall(dev,X,stable,a,MODE)
        trace.extend(dict(phase=stage,**u) for u in log)
        checks.extend(dict(phase=stage,**u) for u in check)
        active,views,credit=B.admits(X,a,MODE)
        print('GUARD44D',n,key,stage,len(active),int(active.sum()),round(R.now()-start,2),flush=True)
        if bool(active.all()):break
        if stage==2:active=torch.zeros_like(active)
        trace.append(dict(phase=stage,reason='invisible-or-limit',rejected=sh.numpy(a['row'][~active]).tolist()))
        a=B.reduced(a,torch.where(active)[0])
    else:
        assert not len(a['ix'])
        active,views,credit=B.admits(X,a,MODE)
    def save(name):
        raw=B.payload(a);rk.pack(d/name,**raw);fresh,sig=restore(d,name,X,stable,dev,h,z)
        assert sig==L.digest(raw)
        return fresh,sig
    test,s0=save('pre.npz')
    initial=B.replay(X,stable,test,MODE)
    if not all(q['passed'] for q in initial):
        trace.append(dict(phase=3,reason='reload',rejected=sh.numpy(a['row']).tolist()))
        a=B.reduced(a,a['ix'][:0]);active,views,credit=B.admits(X,a,MODE)
    final,sig=save('layer.npz')
    if sig!=s0:
        assert not len(final['ix'])
        results=B.replay(X,stable,final,MODE)
    else:results=initial
    assert all(v['passed'] for v in results)
    removed=[i for v in trace for i in v['rejected']]
    live=sh.numpy(final['row'])
    assert np.array_equal(np.sort(np.r_[live,np.array(removed,'i8')]),np.sort(safe['row']))
    assert len(live)==len(active) and bool(active.all())
    summary=B.summary(n,key,MODE,f.CAP,pick,final,denied,results,views,credit)
    counts=task_counts(n,key,h,pick,final,credit)
    assert sum(x['rays'] for x in counts)==summary[0]['med_rays']
    deleted=zero(X,key)
    rk.pack(d/'proposal.npz',ix=pick,deny=denied,uid=h['id'][pick],initial=safe['row'],base=safe['base'])
    rk.pack(d/'credits.npz',uid=live,**credit)
    rec.put(d/'decisions.json',dict(guard=checks,changes=trace,cost=cost))
    for label,rows in [('attempt',initial),('tasks',counts),('reload',results),('virtual',views),('delete',deleted),('summary',summary)]:
        rec.table(d/(label+'.csv'),rows)
    files='request.json pre.npz proposal.npz layer.npz credits.npz decisions.json attempt.csv tasks.csv reload.csv virtual.csv delete.csv summary.csv'.split()
    run=dict(identity=sig,summary=summary[0],seconds=R.now()-start,device=dev.sha,peak=torch.cuda.max_memory_allocated(),
        delete=[k['hash'] for k in deleted],task_median=sum(x['median']>0 for x in counts))
    rec.seal(d,req,[d/k for k in files],**run);rec.verify(d,req)
    q=summary[0]
    print('WRITE44D',n,key,len(pick),len(live),q['median'],run['task_median'],q['med_rays'],q['gain_new'],q['gain_old'],q['lost'],round(run['seconds'],1),flush=True)
def finish(tag,keys,proof):
    records={};items=[];commits=set()
    for n in rec.DEV:
        checks=set()
        for key in keys:
            d=dest(n,key,tag)
            info=rec.verify(d);r=info['request'];s=info['summary']
            assert r['scan']==n and r['key']==key and r['tag']==tag and r['pin']==proof
            assert s['scan']==n and s['valid'] and s['live']==s['kept']<=s['proposed']<=f.CAP
            assert s['name']==key and s['inactive']==0 and s['source_all_z']==0
            assert len(info['delete'])==84 and L.digest(rk.arr(d/'layer.npz'))==info['identity']
            assert r['actions']==rec.verify(task.folder(n,r['input']))['hash']
            assert r['parent']==rec.sha(R.location(n,'run1')/'verified.json')
            checks.add(tuple(info['delete']));commits.add(r['commit'])
            items.append(dict(**s,median_tasks=info['task_median'],peak=info['peak'],seconds=info['seconds']))
            records[str(n)+'-'+key]=rec.sha(d/'verified.json')
        assert len(checks)==1
    assert len(commits)==1
    folder=root(tag);req=dict(tag=tag,arms=list(keys),pin=proof,sets=records,revision=next(iter(commits)),**protocol())
    rec.table(folder/'summary.csv',items);rec.seal(folder,req,[folder/'summary.csv']);rec.verify(folder,req)
    print('SEALED44D',tag,len(records),rec.sha(folder/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--tag',default='control1');p.add_argument('--seal',action='store_true')
    p.add_argument('--keys',choices=KEYS,nargs='+',default=list(KEYS))
    a=p.parse_args();books=original()
    if a.seal:
        assert not a.scan;finish(a.tag,KEYS,GROUP)
    else:
        assert a.scan;R.setup()
        for n in a.scan:
            c=common(n,a.tag)
            for key in a.keys:
                src=KEYS[key];o,h,z=source(n,src,books[src]);idx=np.flatnonzero(h['chosen']).astype('i8')
                if key=='Null':idx=idx[:0]
                if key=='Spread':
                    assert books['free2']['book'][str(n)]['digest']==o['hash']
                write(c,a.tag,key,o,h,z,idx,GROUP)
                del z,h;gc.collect();torch.cuda.empty_cache()
            del c;gc.collect();torch.cuda.empty_cache()
