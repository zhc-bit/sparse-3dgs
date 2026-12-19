"""R44D1b: independent privileged depth surfaces inside the 96 previously fixed balls.
Only donors 46 and 42 are available here. No checks, scoring or scanner data.
"""
import argparse, gc, time
import numpy as np
from scipy.spatial import cKDTree
import torch
from . import r44_pairgate as P
from .r44_pairgate import W,task,ind,B,R,L,sh,rec,rk,f,side
from .r44_taskrun import surf
SCALE=.0007
RADIUS=SCALE*np.sqrt(2*np.log(255.*.86))
def where(n,tag,phase):
    assert phase in ('fit','check') and tag.isalnum()
    if phase=='fit':return task.folder(n,tag)
    return R.location(n,tag,'44D-volume')/phase
def registry(tag,stage):
    assert tag.isalnum() and stage in ('fit','check')
    return rec.checked(rec.base(44)/'results'/'44D-volume-ready'/tag/stage)
def unit(a):
    return a/np.maximum(1.e-15,np.linalg.norm(a,axis=1,keepdims=True))
def proposal(z,k,e,rgb,centres,j):
    # Bounding boxes are conservative projections of the task cubes.
    h,w=z.shape
    mask=np.zeros((h,w),bool)
    offsets=(np.indices((2,2,2)).reshape(3,-1).T*2.-1.)*f.RADIUS
    C=(centres[:,None]+offsets[None]).reshape(-1,3)
    u,d=R.P.project(C,k,e);assert (d>.1).all()
    for t in u.reshape(-1,8,2):
        lo=np.floor(t.min(0)).astype(int);hi=np.ceil(t.max(0)).astype(int)
        if lo[0]<w-1 and lo[1]<h-1 and hi[0]>0 and hi[1]>0:
            mask[max(lo[1],1):min(hi[1]+1,h-1),max(lo[0],1):min(hi[0]+1,w-1)]=True
    y,x=np.where(mask)
    a=np.stack([z[y+b,x+c] for b,c in ((0,0),(0,-1),(0,1),(-1,0),(1,0))],1)
    ok=(a.min(1)>200.)&((a.max(1)-a.min(1))<=6.)
    x,y,a=x[ok],y[ok],a[ok]
    u=np.column_stack((x,y))[:,None]+np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]])[None]
    p=R.P.unproject(u.reshape(-1,2),a.reshape(-1).astype('f8')*.001,k,e).reshape(-1,5,3)
    xyz=p[:,0];dist,label=cKDTree(centres).query(xyz)
    keep=dist+RADIUS<=f.RADIUS-1.e-7
    x,y,p,dist,label=(t[keep] for t in (x,y,p,dist,label))
    xyz=p[:,0];ex=unit(p[:,2]-p[:,1]);normal=unit(np.cross(ex,p[:,4]-p[:,3]))
    ey=unit(np.cross(normal,ex))
    err=np.max(np.abs(((p[:,1:]-xyz[:,None])*normal[:,None]).sum(2)),1)
    cosine=np.abs((unit(xyz-R.P.center(e))*normal).sum(1))
    rot=np.stack([ex,ey,normal],2).astype('f4')
    assert np.all(np.abs(np.linalg.det(rot)-1)<1.e-5)
    v,dep=R.P.project(xyz,k,e)
    if len(v):
        assert np.max(np.abs(v-np.column_stack((x,y))))<.05
        assert np.max(np.abs(dep*1000.-z[y,x]))<.05
    return dict(x=xyz.astype('f4'),rot=rot,color=rgb[y,x].astype('f4'),id=(j*h*w+y*w+x).astype('i8'),
        task=label.astype('i4'),dist=dist,err=err,cos=cosine,donor=np.full(len(x),j,'i2'))
def collapse(views):
    raw={k:np.concatenate([s[k] for s in views]) for k in views[0]}
    n=len(raw['x']);c=np.floor(raw['x'].astype('f8')/.001).astype('i8')
    order=np.lexsort((raw['id'],-raw['cos'],raw['err']))
    _,ix=np.unique(c[order],axis=0,return_index=True)
    k=order[np.sort(ix)]
    a={name:v[k] for name,v in raw.items()}
    assert len(np.unique(a['id']))==len(k)
    return a,n
def pick(h):
    active=h['legal']&h['visible'].any(0)
    # Within each task favour distinct virtual exposures and then fit ordering.
    groups=[]
    for i in range(len(h['centres'])):
        ix=np.flatnonzero(active&(h['task']==i))
        order=np.argsort(-h['visible'][:,ix].sum(0),kind='stable')
        groups.append(ix[order])
    ii=np.concatenate(groups);r=np.concatenate([np.arange(len(g)) for g in groups])
    take=ii[np.argsort(r,kind='stable')[:f.CAP]]
    mask=np.zeros(len(active),bool);mask[take]=True
    return mask
def layer(h):
    return tuple(B.move(np.ascontiguousarray(h[k])) for k in ('x','quat','scale','color','alpha'))
def read(n,tag):
    d=where(n,tag,'fit');r=rec.verify(d)
    a=rk.arr(d/'actions.npz');assert r['hash']==L.digest(a)
    assert r['request']['tag']==tag and r['request']['scan']==n and r['request']['cameras']==[46,42]
    assert len(a['centres'])==24 and a['centres'].shape==(24,3)
    assert np.array_equal(a['chosen'],pick(a)) and np.unique(a['id']).size==len(a['x'])
    assert np.all(np.linalg.norm(a['x'].astype('f8')-a['centres'][a['task']],axis=1)+RADIUS<=f.RADIUS)
    return r,a
@torch.no_grad()
def fit(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    origin,h,_=W.source(n,'tasks1',P.controls())
    centres=h['x'][h['centres']].astype('f8');assert centres.shape==(24,3)
    X,part,pin=ind.parent(n);assert pin==origin['request']['parent'] and X.req==origin['request']['source']
    k,e,z,truth,extras=P.actual(n,'fit','D1');ki,ei,rgb,phot,_=P.actual(n,'fit','D2a')
    assert torch.equal(k,ki) and torch.equal(e,ei)
    req=dict(scan=n,tag=tag,stage='fit',source=X.req,parent=pin,anchors=origin['hash'],cameras=list(P.PAIRS['fit']),
         truth=truth,rgb=phot,places=P.CAMPIN,scale=SCALE,radius=f.RADIUS,pitch=.001,limit=f.CAP,
         **W.protocol(__file__,P.__file__,surf.__file__,*extras))
    d=where(n,tag,'fit')
    if (d/'verified.json').exists():rec.verify(d,req);read(n,tag);return
    rec.put(d/'request.json',req)
    views=[proposal(sh.numpy(z[j]),sh.numpy(k[j]),sh.numpy(e[j]),sh.numpy(rgb[j]),centres,j) for j in range(2)]
    a,count=collapse(views)
    a['centres']=centres
    rot=B.move(a.pop('rot'))
    a.update(quat=sh.numpy(surf.quat(rot)),scale=np.full((len(rot),2),SCALE,'f4'),
        alpha=np.full((len(rot),1),.86,'f4'),kind=np.full(len(rot),3,'i1'))
    assert np.isfinite(a['color']).all() and (a['color']>=0).all() and (a['color']<=1).all()
    old=h['legal']&(h['task']>=0)&(h['kind']!=2)&h['visible'].any(0)
    assert old.any()
    a['near']=cKDTree(h['x'][old].astype('f8')).query(a['x'].astype('f8'))[0]*1000.
    Z=layer(a)
    print('OFFER44D',n,count,len(rot),int((a['near']>5.).sum()),flush=True)
    a.update(task.evidence(X,Z,part))
    dev=task.O.Device(R.location(n,tag,'44C-driver'))
    screens=task.footprint(dev,X,Z,part['stable2'],a)
    task.glimpses(X,Z,a)
    a['chosen']=pick(a)
    summaries=[]
    for i in range(24):
        w=a['task']==i
        def ct(flag):return int((w&flag).sum())
        summaries.append(dict(scan=n,task=i,points=int(w.sum()),stable=ct(a['strict']),safe=ct(a['legal']),
            active=ct(a['legal']&a['visible'].any(0)),fit=ct(a['chosen']),outside=ct(a['chosen']&(a['near']>5.)),
            donorL=ct(a['chosen']&(a['donor']==0)),donorR=ct(a['chosen']&(a['donor']==1))))
    rk.pack(d/'actions.npz',**a)
    rec.table(d/'tasks.csv',summaries);rec.table(d/'screen.csv',screens)
    rec.seal(d,req,[d/k for k in ('request.json','actions.npz','tasks.csv','screen.csv')],
        hash=L.digest(a),raw=count,summary=summaries,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    read(n,tag)
    print('D1B_FIT',n,len(rot),a['strict'].sum(),a['legal'].sum(),a['chosen'].sum(),sum(x['outside'] for x in summaries),round(time.monotonic()-start,2),flush=True)
def seal(tag):
    index={};rows=[]
    for n in rec.DEV:
        d=where(n,tag,'fit');q,a=read(n,tag);index[str(n)]=rec.sha(d/'verified.json')
        assert q['request']['commit']==W.protocol()['commit'] and q['request']['anchors']==P.controls()['book'][str(n)]['digest']
        rows.extend(q['summary'])
    dest=registry(tag,'fit')
    req=dict(tag=tag,book=index,stage='fit',cameras=[46,42],**W.protocol(__file__,P.__file__))
    rec.table(dest/'tasks.csv',rows)
    rec.seal(dest,req,[dest/'tasks.csv']);rec.verify(dest,req)
    print('D1B_FIT_LOCK',tag,len(rows),rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='donor1')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup()
        for n in a.scan:fit(n,a.tag);gc.collect();torch.cuda.empty_cache()
