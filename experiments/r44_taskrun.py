"""R44C: acquire, group and seal an action universe using only original K."""
import argparse,gc
import numpy as np
import torch
from . import r44_front as f,r44_backlayer as B
from .r44_backlayer import ind,R,O,sh,rec,rk,L,query,surf
KEYS=('N','T','F')
def folder(n,tag):return R.location(n,tag,'44C-tasks')
def path(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(44)/'results'/'44C-register'/tag)
def unit_pool(n,tag):
    h=ind.pathsaved(n,tag)
    q=rec.verify(h)
    p=rk.arr(h/'pool.npz')
    assert q['source']==L.digest(p)
    return p,q,rec.sha(h/'verified.json')
def variants(raw):
    return [np.arange(len(raw['N0']),dtype='i8'),
            np.where(raw['ann_local']&(raw['ann_delta']!=0.)&(raw['T0']!=raw['N0']).any(1))[0].astype('i8'),
            np.where(raw['ann_far_ok'])[0].astype('i8')]
def stack(raw,indices):
    return tuple(torch.as_tensor(np.ascontiguousarray(np.concatenate(
        [raw[k+str(j)][ix] for k,ix in zip(KEYS,indices)])),device='cuda') for j in range(5))
def loadset(n,tag):
    d=folder(n,tag);e=rec.verify(d);h=rk.arr(d/'actions.npz')
    assert L.digest(h)==e['hash'] and e['request']['scan']==n
    assert f.verify(h,h['task'],h['centres'],h['chosen'])
    raw,q,proof=unit_pool(n,e['request']['pool'])
    assert proof==e['request']['receipt']
    ix=variants(raw)
    assert np.array_equal(np.concatenate(ix),h['row'])
    assert np.array_equal(np.concatenate([raw[k+'0'][ids] for k,ids in zip(KEYS,ix)]),h['x'])
    return e,h,stack(raw,ix)
def base_data(raw,ix,z):
    idx=np.concatenate(ix)
    parts=np.repeat(np.arange(3,dtype='i1'),[len(q) for q in ix])
    M=dict(x=sh.numpy(z[0]),row=idx,kind=parts)
    for k in ('id','src','dst','length','support','delta','gap','mm'):M[k]=raw['ann_'+k][idx]
    M['radius']=sh.numpy(z[2]).astype('f8').max(1)*np.sqrt(2.*np.log(255.*.86))
    assert len(z[0])==len(idx) and (M['radius']>0.).all() and (z[-1]==.86).all()
    assert len(np.unique(np.column_stack([M['id'],parts]),axis=0))==len(idx)
    return M
def describe(n,data):
    rows=[]
    for j,name in enumerate((*KEYS,'all')):
        keep=np.ones(len(data['x']),bool) if name=='all' else data['kind']==j
        codes=data['codes'][:,keep].min(0)
        base={name0:int((codes>=i+1).sum()) for i,name0 in enumerate(f.NAMES)}
        def count(k):return int((keep&k).sum())
        rows.append(dict(scan=n,kind=name,total=int(keep.sum()),**base,legal=count(data['legal']),
            potential=count(data['visible'].any(0)),task=count(data['task']>=0),select=count(data['chosen']),
            cells=len(np.unique(f.cells(data['x'][keep&data['legal']]),axis=0)),
            tasks=len(data['centres']),conflicts=len(data['exclusions'])))
    return rows

def evidence(X,z,part):
    fixed=[B.move(part[k].copy()) for k in ('stable2','stable3')]
    sensors=[v for v in X.actual if v.key.startswith('sensor-')]
    assert [v.source for v in sensors]==list(R.P.VIEW)
    info=[]
    for v in sensors:
        uv,a=query.uvw35(z[0],v.k,v.e)
        ref=R.render(X.obj,v)
        row=f.front(uv,a,ref,*fixed)
        info.append(tuple(sh.numpy(t) for t in row))
    cols={k:np.stack(v) for k,v in zip(('codes','margin','spread','min_alpha'),zip(*info))}
    cols['strict']=cols['codes'].min(0)>=6
    return cols
def footprint(dev,X,z,stable,data):
    good=B.move(np.flatnonzero(data['strict']))
    mask=B.move(stable.copy())
    flags=torch.zeros((12,len(z[0])),device='cuda',dtype=torch.bool)
    rows=[]
    for i,v in enumerate(X.actual):
        ref=R.render(X.obj,v)
        detail=dict(events=0,locked=0,crossings=0,conflict=0,free=0)
        if len(good):
            cand=B.pick(z,good)
            p,_=O.incidence(dev,v.k,v.e,v.height,v.width,cand,1)
            q,detail=B.screen(p,ref['id'],ref['z'],mask,len(good))
            flags[i,good]=q
            del p,cand
        rows.append(dict(scan=X.n,view=v.key,total=len(good),**detail))
    data['crossing']=sh.numpy(flags)
    data['legal']=data['strict']&~data['crossing'].any(0)
    return rows
def glimpses(X,z,data):
    ix=B.move(np.flatnonzero(data['legal']))
    point=z[0][ix]
    flags=torch.zeros((72,len(z[0])),device='cuda',dtype=torch.bool)
    if len(ix):
        for j,v in enumerate(X.virtual):
            uv,a=query.uvw35(point,v.k,v.e);x,y=(uv+.5).floor().long().T
            ok=(a>.2)&(x>=0)&(x<v.width)&(y>=0)&(y<v.height)
            dep=R.render(X.obj,v)['z'][y.clamp(0,v.height-1),x.clamp(0,v.width-1)]
            flags[j,ix]=ok&((dep<=.01)|(a+.005<=dep))
    data['visible']=sh.numpy(flags)
def overlap(dev,X,z,data):
    """Each matrix counts distinct shared pixels, regardless of actual gain."""
    ix=B.move(np.flatnonzero(data['task']>=0));J=len(data['centres'])
    a=B.pick(z,ix)
    labels=B.move(data['task'])[ix].long()
    row=[];mat=[]
    for v in X.actual+X.virtual:
        if len(ix):
            _,G=R.forward(X.obj,v)
            # A sparse, non-participating parent subset keeps empty views legal.
            ref=tuple(t[::128].contiguous() for t in G)
            p,_=O.incidence(dev,v.k,v.e,v.height,v.width,surf.fuse([ref,a]),1)
            ray,who,_=B.hitrays(p,len(ref[0]))
            bit=z[0].new_zeros((J,v.height*v.width))
            bit[labels[who],ray]=1
            pair=sh.numpy(bit@bit.T).astype('i8')
            total=int(bit.amax(0).sum())
            del p,ray,who,bit,G
        else:pair=np.zeros((J,J),'i8');total=0
        assert (pair==pair.T).all()
        mat.append(pair)
        row.append(dict(scan=X.n,view=v.key,role=v.role,tasks=J,union=total,
            unique_sum=int(np.trace(pair)),pairs=int((np.triu(pair,1)>0).sum()),shared=int(np.triu(pair,1).sum())))
    data['overlap']=np.stack(mat)
    return row

@torch.no_grad()
def create(n,args):
    from scipy.spatial import cKDTree
    tic=R.now();torch.cuda.reset_peak_memory_stats()
    X,part,pin=ind.parent(n)
    raw,q,digest=unit_pool(n,args.pool)
    assert q['request']['parent']==pin and q['request']['source']==X.req and q['request']['book']==ind.ORIGIN
    request=dict(scan=n,pool=args.pool,tag=args.tag,receipt=digest,parent=pin,source=X.req,
        limit=f.CAP,radius=f.RADIUS,pitch=f.PITCH,max_tasks=f.MAXTASK,**B.meta(__file__,f.__file__))
    d=folder(n,args.tag)
    if (d/'verified.json').exists():
        rec.verify(d,request);print('REUSE_TASK44',n,flush=True);return
    rec.put(d/'request.json',request)
    ix=variants(raw);z=stack(raw,ix);data=base_data(raw,ix,z)
    dev=O.Device(R.location(n,args.tag,'44C-driver'))
    data.update(evidence(X,z,part))
    print('FRONT44',n,len(data['x']),data['strict'].sum(),flush=True)
    screens=footprint(dev,X,z,part['stable2'],data)
    glimpses(X,z,data)
    print('ACTION44',n,int(data['legal'].sum()),int(data['visible'].any(0).sum()),flush=True)
    task,ids,chosen,report=f.assign(data,cKDTree)
    data.update(task=task,centres=ids,chosen=chosen,exclusions=f.exclusions(data['id'],task,data['kind']))
    f.verify(data,task,ids,chosen);f.legal_bands(data)
    print('REGION44',n,len(ids),int(chosen.sum()),flush=True)
    shared=overlap(dev,X,z,data)
    rows=describe(n,data)
    rec.table(d/'levels.csv',rows);rec.table(d/'directions.csv',shared);rec.table(d/'screen.csv',screens)
    rec.put(d/'tasks.json',dict(tasks=report))
    rk.pack(d/'actions.npz',**data)
    stamp=L.digest(data);back=rk.arr(d/'actions.npz')
    assert L.digest(back)==stamp and describe(n,back)==rows and f.verify(back,task,ids,chosen)
    files='request.json levels.csv directions.csv screen.csv tasks.json actions.npz'.split()
    rec.seal(d,request,[d/k for k in files],hash=stamp,levels=rows,ptx=dev.sha,
       seconds=R.now()-tic,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,request);print('LEGAL44',n,rows[-1],round(R.now()-tic,2),flush=True)
def close(args):
    rows=[];books={};commits=set()
    for n in rec.DEV:
        d=folder(n,args.tag)
        a=rec.verify(d);m=rk.arr(d/'actions.npz')
        r=a['request'];commits.add(r['commit'])
        assert r['scan']==n and r['tag']==args.tag and r['pool']==args.pool
        assert r['receipt']==rec.sha(ind.pathsaved(n,args.pool)/'verified.json')
        assert r['parent']==rec.sha(R.location(n,'run1')/'verified.json')
        assert r['source']['prediction']=='Parent' and r['source']['lock']==ind.ORIGIN
        assert B.meta(__file__,f.__file__)['code']==r['code']
        assert f.verify(m,m['task'],m['centres'],m['chosen'])
        assert L.digest(m)==a['hash'] and describe(n,m)==a['levels']
        assert len(m['centres'])==len(rec.read(d/'tasks.json')['tasks']) and m['overlap'].shape==(84,len(m['centres']),len(m['centres']))
        assert np.array_equal(f.exclusions(m['id'],m['task'],m['kind']),m['exclusions'])
        rows.extend(a['levels'])
        books[str(n)]=dict(reference=rec.sha(d/'verified.json'),pool=r['receipt'],digest=a['hash'],counts=a['levels'][-1])
    assert len(commits)==1
    req=dict(tag=args.tag,pool=args.pool,cap=f.CAP,scans=list(rec.DEV),anchor=ind.ORIGIN,book=books,commit=commits.pop())
    p=path(args.tag)
    rec.table(p/'summary.csv',rows)
    rec.seal(p,req,[p/'summary.csv']);rec.verify(p,req)
    print('TASKPIN44',args.tag,len(rows),rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--pool',default='ind1');p.add_argument('--tag',required=True)
    p.add_argument('--seal',action='store_true')
    args=p.parse_args()
    if args.seal:
        assert not args.scan;close(args)
    else:
        assert args.scan;R.setup()
        for n in args.scan:create(n,args);gc.collect();torch.cuda.empty_cache()
