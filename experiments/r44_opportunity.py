"""R44E2. Select independently inspectable regions from frozen three-view geometry and camera poses only."""
from . import r44_hold as H,r44_pairgate as P
from .r44_hold import J,B,rec,R,rk,sh,L,W,torch,cKDTree,SimpleNamespace,np,argparse,time,gc
from .r44_pairgate import f
IDS=(46,42,47,43)
def folder(n,t):return R.location(n,t,'44E-balls')
def book(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44E-balls-lock'/t)
def selection(n):return 'Low' if n==37 else 'Mid'
def project(ctx,b,v,x):
    cam,g=R.forward(ctx.X.obj,v)
    a=B.weights(b,v,('Local',))['Local']
    z=B.render(v,cam,B.combine(g,b,a))['z']
    uv,d=B.query.uvw35(x,v.k,v.e);u,w=(uv+.5).floor().long().T
    inside=(d>.2)&(u>=0)&(u<v.width)&(w>=0)&(w<v.height)
    dep=z[w.clamp(0,v.height-1),u.clamp(0,v.width-1)]
    return sh.numpy(inside&((dep<=.01)|(d+.005<=dep))),sh.numpy(inside&(dep<=.01))
def rank(h,x,ix,avail,empty):
    paired=(avail[0]&avail[2])|(avail[1]&avail[3])
    rooms=empty.sum(0);free=rooms>=2
    support=free&paired
    assert np.all(free>=support)
    key=np.lexsort((ix,h['kind'][ix],h['id'][ix],-rooms,-free.astype(int),-paired.astype(int),-support.astype(int)))
    _,first=np.unique(f.cells(x[key]),axis=0,return_index=True)
    j=key[first];pts=x[j];tree=cKDTree(pts)
    radii=h['radius'][ix[j]].astype('f8')
    def features(c,nn):
        s=np.asarray(nn,'i8')
        s=s[np.linalg.norm(pts[s]-c,axis=1)+radii[s]<=f.RADIUS]
        idx=j[s]
        az=empty[:,idx].any(1).reshape(3,3,8).any((0,1))
        return tuple(map(int,(support[idx].sum(),paired[idx].sum(),free[idx].sum(),az.sum(),len(idx))))
    ranking=[]
    for start in range(0,len(j),512):
        batch=pts[start:start+512]
        for off,nn in enumerate(tree.query_ball_point(batch,f.RADIUS,workers=2)):
            i=start+off;idx=ix[j[i]];metrics=features(pts[i],nn)
            assert metrics[-1]>=1
            ranking.append((tuple(-x for x in metrics)+(int(h['id'][idx]),int(h['kind'][idx]),int(idx)),int(idx)))
    centres=[]
    for _,idx in sorted(ranking):
        if centres and np.linalg.norm(h['x'][centres].astype('f8')-h['x'][idx].astype('f8'),axis=1).min()<2*f.RADIUS:continue
        centres.append(idx)
        if len(centres)==f.MAXTASK:break
    assert len(centres)==24
    rows=[]
    for label,ids in [('Density',h['centres']),('Opportunity',centres)]:
        for t,i in enumerate(ids):
            point=h['x'][i].astype('f8')
            counts=features(point,tree.query_ball_point(point,f.RADIUS))
            rows.append(dict(group=label,task=t,index=int(i),x=point[0],y=point[1],z=point[2],
                priority=counts[0],paired=counts[1],free=counts[2],dirs=counts[3],cells=counts[4],qualified=int(counts[0]>=4)))
    return np.asarray(centres,'i8'),rows,j
@torch.no_grad()
def run(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    origin,h,_=W.source(n,'tasks1',P.controls());X,stable,pin,w,dev=W.common(n,t);key=selection(n)
    assert pin==origin['request']['parent'] and X.req==origin['request']['source']
    ctx=SimpleNamespace(n=n,X=X,stable=stable,dev=dev,pin=pin)
    b=H.parent(ctx,key);K,E=P.cams(n,IDS)
    d=folder(n,t)
    req=dict(scan=n,tag=t,seed=origin['hash'],parent=pin,arm=key,geometry=J.SEALS[H.CHOICES[key]],
        cameras=list(IDS),calibration=P.CAMPIN,**R.meta(__file__,W.__file__,P.__file__,H.__file__,J.__file__,B.__file__,f.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    ix=np.flatnonzero(h['legal']&(h['kind']!=2)&(h['radius'].astype('f8')<f.RADIUS)&h['visible'].any(0))
    x=h['x'][ix].astype('f8');xyz=B.move(x.astype('f4'))
    seen=[];empty=[]
    for i,(k,e) in enumerate(zip(K,E)):
        v=R.P.View('potential',k,e,1200,1600,'readout',-1)
        a,_=project(ctx,b,v,xyz);seen.append(a)
    for j,v in enumerate(X.virtual):
        _,z=project(ctx,b,v,xyz);empty.append(z)
    avail=np.stack(seen);free=np.stack(empty)
    assert avail.shape==(4,len(ix)) and free.shape==(72,len(ix))
    cent,rows,reps=rank(h,x,ix,avail,free)
    for r in rows:r.update(scan=n,arm=key)
    arr=dict(centres=cent,xyz=h['x'][cent],old=h['centres'],index=ix,cell=reps,pose=avail,open=free)
    rk.pack(d/'balls.npz',**arr);assert L.digest(arr)==L.digest(rk.arr(d/'balls.npz'))
    rec.table(d/'tasks.csv',rows)
    sums=[]
    for label in ('Density','Opportunity'):
        z=[a for a in rows if a['group']==label]
        sums.append(dict(scan=n,arm=key,group=label,possible=len(ix),unique=len(reps),
            **{k:sum(r[k] for r in z) for k in ('priority','paired','free','cells','qualified')}))
    rec.seal(d,req,[d/f for f in ('request.json','balls.npz','tasks.csv')],summary=sums,identity=L.digest(arr),
        seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('REACH',n,len(ix),len(reps),*[x['qualified'] for x in sums],flush=True)
def seal(t):
    d=book(t);pins={};rows=[]
    for n in rec.DEV:
        p=folder(n,t);v=rec.verify(p);a=v['request'];assert a['arm']==selection(n) and a['commit']==R.meta(__file__)['commit']
        assert a['seed']==P.controls()['book'][str(n)]['digest'] and a['scan']==n and a['tag']==t
        pins[str(n)]=rec.sha(p/'verified.json');rows+=v['summary']
        for x in v['summary']:print('SUPPORT',n,x['group'],*[x[q] for q in ('cells','paired','free','priority','qualified')],flush=True)
    count=sum(r['qualified']>=2 for r in rows if r['group']=='Opportunity')
    req=dict(tag=t,book=pins,qualifying=count,**R.meta(__file__,P.__file__))
    rec.table(d/'summary.csv',rows);rec.seal(d,req,[d/'summary.csv']);rec.verify(d,req)
    print('REACH_LOCK',rec.sha(d/'verified.json'),count,flush=True)
def read(n,t,pin):
    d=book(t);rec.match(d/'verified.json',pin);q=rec.verify(d)['request']
    assert q['qualifying']>=2
    p=folder(n,t);rec.match(p/'verified.json',q['book'][str(n)]);r=rec.verify(p);a=rk.arr(p/'balls.npz')
    assert L.digest(a)==r['identity'] and r['request']['arm']==selection(n)
    return a
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);a=p.parse_args()
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
