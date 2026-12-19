"""R44C2. Freeze all input-only allocations before running any scoring module."""
import argparse,gc
import numpy as np
import torch
from . import r44_taskrun as task,r44_margin as M
from .r44_taskrun import B,f,R,O,rec,rk,L,ind,query,sh
PIN='d364c5bfc84afdfc01666e4fef4344f731ade912fef3893a9fd44f4b7655240a'
ARMS=('fixed2','spread2','free2')

def book():
    d=task.path('tasks1')
    rec.match(d/'verified.json',PIN)
    w=rec.verify(d)['request']
    assert w['anchor']==ind.ORIGIN and w['scans']==list(rec.DEV)
    for n in rec.DEV:
        side=task.folder(n,'tasks1')
        rec.match(side/'verified.json',w['book'][str(n)]['reference'])
        a=rec.verify(side)
        assert a['request']['code']==B.meta(task.__file__,f.__file__)['code'] and a['hash']==w['book'][str(n)]['digest']
    return w

def code():return B.meta(task.__file__,f.__file__,M.__file__,__file__)
def project(X,z,h):
    # Keep the original active-camera flags, never re-test opportunity on a target.
    legal=B.move(np.flatnonzero(h['legal']));P=z[0][legal]
    out=torch.full((len(h['x']),72),-1,device=P.device,dtype=torch.int32)
    for j,v in enumerate(X.virtual):
        assert v.width==M.WIDTH and v.height==M.HEIGHT
        uv,_=query.uvw35(P,v.k,v.e);x,y=(uv+.5).floor().long().T
        use=B.move(h['visible'][j])[legal]
        out[legal[use],j]=M.bins(x[use],y[use],j).int()
    return sh.numpy(out)
def describe(h):
    a=h['task'];out=[];key=h['centres'];m=h['kind']
    for i,j in enumerate(key):
        ids=np.flatnonzero(a==i)
        cells=np.unique(f.cells(h['x'][ids[m[ids]!=2]]),axis=0)
        out.append(dict(task=i,main=int(j),parent=int(h['id'][j]),kind=int(m[j]),cx=float(h['x'][j,0]),
            cy=float(h['x'][j,1]),cz=float(h['x'][j,2]),count=len(ids),N=int((m[ids]==0).sum()),
            T=int((m[ids]==1).sum()),F=int((m[ids]==2).sum()),unique_cells=len(cells),
            allotted=int(h['chosen'][ids].sum()),empty=True))
    return out
@torch.no_grad()
def create(n,book0):
    tic=R.now();torch.cuda.reset_peak_memory_stats()
    origin,h,z=task.loadset(n,'tasks1');X,_,source=ind.parent(n)
    assert origin['request']['parent']==source and origin['request']['source']==X.req
    stamp=book0['book'][str(n)]
    assert origin['hash']==stamp['digest']
    px=project(X,z,h)
    active,physical,rep=M.tokens(h,px,f)
    print('PIXEL44',n,len(rep),int(active.sum()),flush=True)
    target=M.baseline_order(h);cap=len(target)
    fixed=M.distribute(h,px,active,physical,h['task'],cap)
    new,centres,trace=M.centers(h,px,active,physical,rep,f)
    full=M.distribute(h,px,active,physical,new,f.CAP)
    print('FILL44',n,cap,len(fixed),len(full),len(centres),flush=True)
    assert cap>0 and len(fixed)>0 and len(full)>0
    dev=O.Device(R.location(n,'margin2','44C-driver'))
    for tag,ts,ct,order in [('fixed2',h['task'],h['centres'],fixed),('spread2',new,centres,full[:cap]),('free2',new,centres,full)]:
        d=task.folder(n,tag)
        req=dict(scan=n,pool='ind1',tag=tag,receipt=stamp['pool'],parent=source,source=X.req,reference=stamp,
           previous=PIN,grid=M.GRID,projection=L.digest(dict(px=px)),cap=f.CAP if tag=='free2' else cap,**code())
        if (d/'verified.json').exists():
            rec.verify(d,req);print('REUSED',n,tag,flush=True);continue
        rec.put(d/'request.json',req);start=R.now()
        chosen=np.zeros(len(ts),bool);chosen[order[:,0]]=True
        data=dict(h,task=ts,centres=ct,chosen=chosen,exclusions=f.exclusions(h['id'],ts,h['kind']))
        data.update(assignment=order,selection=trace if tag!='fixed2' else np.empty((0,3),dtype='i8'))
        f.verify(data,ts,ct,chosen);f.legal_bands(data)
        measured=M.stats(data,px,physical,chosen,order,target,f)
        if tag=='free2':
            other=task.folder(n,'spread2')
            rec.verify(other);rows=rk.arr(other/'actions.npz')
            assert np.array_equal(rows['task'],ts) and np.array_equal(rows['assignment'],order[:cap])
            shared=None
            for k in ('directions.csv',):
                with rec.produce(d/k) as stream:stream.write((other/k).read_bytes())
            data['overlap']=rows['overlap']
        else:
            shared=task.overlap(dev,X,z,data)
            rec.table(d/'directions.csv',shared)
        if tag=='fixed2':assert np.array_equal(data['overlap'],h['overlap'])
        levels=task.describe(n,data)
        rec.table(d/'levels.csv',levels);rec.put(d/'tasks.json',dict(tasks=describe(data)))
        rec.put(d/'tokens.json',measured)
        rec.table(d/'margins.csv',[dict(order=i,task=int(ts[j]),row=int(j),parent=int(h['id'][j]),
            kind=int(h['kind'][j]),rays=int(a),cells=int(b)) for i,(j,a,b) in enumerate(order)])
        rk.pack(d/'actions.npz',**data)
        stamp1=L.digest(data);back=rk.arr(d/'actions.npz')
        assert L.digest(back)==stamp1 and task.describe(n,back)==levels and describe(back)==describe(data)
        files='request.json levels.csv directions.csv tasks.json tokens.json margins.csv actions.npz'.split()
        rec.seal(d,req,[d/k for k in files],hash=stamp1,levels=levels,proxy=measured,ptx=dev.sha,
            seconds=R.now()-start,cumulative=R.now()-tic,peak=torch.cuda.max_memory_allocated())
        rec.verify(d,req);print('MARGIN44',n,tag,measured,round(R.now()-tic,2),flush=True)
def registry(name):
    assert name.isalnum()
    return rec.checked(rec.base(44)/'results'/'44C-combined'/name)
def close(name,source):
    allrows=[];arms={};commits=set()
    for tag in ARMS:
        rows=[];refs={}
        for n in rec.DEV:
            d=task.folder(n,tag);s=rec.verify(d);r=s['request'];h=rk.arr(d/'actions.npz')
            assert r['code']==code()['code'] and r['reference']==source['book'][str(n)] and r['previous']==PIN
            assert r['tag']==tag and r['scan']==n and s['hash']==L.digest(h)
            assert f.verify(h,h['task'],h['centres'],h['chosen']) and task.describe(n,h)==s['levels']
            assert s['proxy']==rec.read(d/'tokens.json') and describe(h)==rec.read(d/'tasks.json')['tasks']
            assert np.array_equal(f.exclusions(h['id'],h['task'],h['kind']),h['exclusions'])
            assert h['overlap'].shape==(84,len(h['centres']),len(h['centres']))
            assert s['proxy']['surfels']==int(h['chosen'].sum())<=r['cap']
            rows.extend(s['levels']);commits.add(r['commit'])
            refs[str(n)]=dict(reference=rec.sha(d/'verified.json'),pool=r['receipt'],digest=s['hash'],counts=s['levels'][-1])
            item=dict(scan=n,tag=tag,cap=r['cap'],**s['levels'][-1])
            for a,t in [('',s['proxy']),('base_',s['proxy']['base']),('matched_',s['proxy']['matched'])]:
                item.update({a+('proxy_'+k):t[k] for k in ('surfels','rays','cells','total')})
            allrows.append(item)
        assert len(commits)==1
        req=dict(tag=tag,pool='ind1',cap=f.CAP,scans=list(rec.DEV),anchor=ind.ORIGIN,book=refs,commit=next(iter(commits)))
        p=task.path(tag);rec.table(p/'summary.csv',rows);rec.seal(p,req,[p/'summary.csv']);rec.verify(p,req)
        arms[tag]=rec.sha(p/'verified.json')
    out=registry(name);req=dict(arms=arms,source=PIN,**code())
    rec.table(out/'totals.csv',allrows);rec.seal(out,req,[out/'totals.csv']);rec.verify(out,req)
    print('MARGINPIN44',name,len(allrows),rec.sha(out/'verified.json'),flush=True)
def validate(name,pin):
    d=registry(name);rec.match(d/'verified.json',pin)
    w=rec.verify(d)['request'];assert w['source']==PIN and w['code']==code()['code'] and set(w['arms'])==set(ARMS)
    allbooks={}
    for tag in ARMS:
        reg=task.path(tag);rec.match(reg/'verified.json',w['arms'][tag])
        s=rec.verify(reg)['request'];assert s['tag']==tag and s['scans']==list(rec.DEV) and s['anchor']==ind.ORIGIN
        for n in rec.DEV:
            path=task.folder(n,tag);q=s['book'][str(n)]
            rec.match(path/'verified.json',q['reference']);a=rec.verify(path)
            assert a['hash']==q['digest'] and a['request']['code']==code()['code']
            assert a['levels'][-1]==q['counts'] and a['request']['commit']==s['commit']
        allbooks[tag]=s
    return allbooks
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--name',default='compare2');p.add_argument('--seal',action='store_true')
    a=p.parse_args();w=book()
    if a.seal:
        assert not a.scan;close(a.name,w)
    else:
        assert a.scan;R.setup()
        for n in a.scan:create(n,w);gc.collect();torch.cuda.empty_cache()
