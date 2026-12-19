"""44F1. Estimate jointly occluded volume using three source cameras, the fixed parent and independently known poses only."""
from . import r44_airmath as M,r44_opportunity as O
from .r44_opportunity import H,J,W,B,R,P,L,sh,rk,f,rec,IDS,torch,np,argparse,SimpleNamespace,time,gc
PRIOR='33b3b8c326488dc53456b95f14f04cff07137ea032f956cd01005904180b186d'
AXIS=np.arange(8,129,4,dtype='i4')
def dest(n,t):return R.location(n,t,'44F-volume')
def lock(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-volume-lock'/t)
def grid(X,part):
    cameras=[v for v in X.actual if v.key.startswith('sensor-')]
    assert [c.source for c in cameras]==[22,25,28];v=cameras[1]
    assert v.width==1600 and v.height==1200
    z=sh.numpy(R.render(X.obj,v)['z'])
    row,col=np.mgrid[3:1199:6,3:1599:6];good=z[row,col]>.2
    uv=np.column_stack([col[good],row[good]]);base=z[row[good],col[good]].astype('f8')
    assert len(uv)>0 and np.isfinite(base).all()
    rays=np.repeat(np.arange(len(uv),dtype='i4'),len(AXIS));mm=np.tile(AXIS,len(uv))
    x=R.P.unproject(uv[rays],base[rays]+mm*.001,v.k,v.e).astype('f4')
    p,d=R.P.project(x,v.k,v.e)
    assert np.max(abs(p-uv[rays]))<.01 and np.max(abs(d-base[rays]-mm*.001))<.000003
    xyz=B.move(x)
    fixed=[B.move(part[k].copy()) for k in ('stable2','stable3')]
    values=[]
    for v in cameras:
        rt=R.render(X.obj,v);each=[]
        for piece in xyz.split(120000):
            uv0,dep=B.query.uvw35(piece,v.k,v.e)
            each.append(sh.numpy(f.front(uv0,dep,rt,*fixed)[0]))
        values.append(np.concatenate(each))
    code=np.stack(values);ids=np.flatnonzero(code.min(0)>=6)
    return dict(x=x[ids],ray=rays[ids],mm=mm[ids],row=uv.astype('i4'),base=base,code=code,ix=ids)
def look(ctx,b,grid):
    k,e=P.cams(ctx.n,IDS)
    assert IDS==(46,42,47,43)
    pts=grid['x']
    visible=[]
    if len(pts):
        xyz=B.move(pts)
        for a,u in zip(k,e):
            v=R.P.View('potential',a,u,1200,1600,'readout',-1)
            visible.append(O.project(ctx,b,v,xyz)[0])
    vis=np.stack(visible) if visible else np.zeros((4,0),bool)
    pair=vis[:2]&vis[2:]
    ids=np.flatnonzero(pair.any(0));x=pts[ids]
    boxes=np.full((len(ids),2),-1,'i4')
    for j in (0,1):
        ok=pair[j,ids]
        if ok.any():
            u,d=R.P.project(x[ok],k[j],e[j]);a=np.floor(u+.5).astype('i8')
            # Identical floating-point projection and nearest-pixel rounding to the visibility gate.
            q,_=B.query.uvw35(B.move(x[ok]),k[j],e[j]);p=sh.numpy((q+.5).floor().long())
            assert abs(p-a).max()<=1 and (p>=0).all() and p[:,0].max()<1600 and p[:,1].max()<1200
            boxes[ok,j]=(p[:,1]//4)*400+(p[:,0]//4)
    assert len(ctx.X.virtual)==72
    if len(ids):
        u=B.move(x);room=np.stack([O.project(ctx,b,v,u)[1] for v in ctx.X.virtual])
    else:room=np.zeros((72,0),bool)
    ix=np.flatnonzero(room.sum(0)>=2)
    return dict(vis=vis,paired=ids,boxes=boxes,room=room,clear=ix)
def data(n,t):
    p=dest(n,t);r=rec.verify(p);a=rk.arr(p/'volume.npz')
    assert r['identity']==L.digest(a) and r['request']['prior']==PRIOR and r['request']['scan']==n
    old=O.read(n,'reach1',PRIOR)
    assert np.array_equal(old['xyz'],a['orig']) and np.array_equal(a['xyz'],a['pool'][a['take']])
    return r,a
@torch.no_grad()
def run(n,t):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    previous=O.read(n,'reach1',PRIOR)
    origin,h,_=W.source(n,'tasks1',P.controls());X,part,pin=W.ind.parent(n)
    assert pin==origin['request']['parent'] and X.req==origin['request']['source']
    dev=W.aperture.engine(n,t);W.aperture.selftest(dev)
    ctx=SimpleNamespace(n=n,X=X,stable=part['stable2'],dev=dev,pin=pin)
    arm=O.selection(n);b=H.parent(ctx,arm)
    req=dict(scan=n,tag=t,source=origin['hash'],arm=arm,prior=PRIOR,parent=pin,extra=P.CAMPIN,
             solid=J.SEALS[H.CHOICES[arm]],step=6,axis=AXIS.tolist(),poses=list(IDS),minimum=6,
             **R.meta(__file__,M.__file__,O.__file__,f.__file__,P.__file__,W.__file__,H.__file__))
    folder=dest(n,t)
    if (folder/'verified.json').exists():rec.verify(folder,req);data(n,t);return
    rec.put(folder/'request.json',req)
    a=grid(X,part)
    print('VOLUME',n,a['code'].shape[1],len(a['x']),flush=True)
    g=look(ctx,b,a);use=g['clear'];keep=g['paired'][use]
    legal=np.flatnonzero(h['legal']&(h['kind']!=2)&(h['radius'].astype('f8')<f.RADIUS)&h['visible'].any(0))
    assert np.array_equal(legal,previous['index'])
    rows,summary,picks=M.centres(a['x'][keep],a['ray'][keep],g['boxes'][use],g['room'][:,use].sum(0),previous['xyz'],h['x'][legal])
    for row in rows:row.update(scan=n,arm=arm)
    for r in summary:
        r.update(scan=n,arm=arm,sampled=a['code'].shape[1],strict=len(a['ix']),paired=len(g['paired']),clear=len(keep))
    pack=dict(**{('grid_'+k):v for k,v in a.items()},**g,**picks,orig=previous['xyz'])
    rk.pack(folder/'volume.npz',**pack);digest=L.digest(pack);assert digest==L.digest(rk.arr(folder/'volume.npz'))
    rec.table(folder/'tasks.csv',rows);rec.table(folder/'summary.csv',summary)
    rec.seal(folder,req,[folder/k for k in ('request.json','volume.npz','tasks.csv','summary.csv')],
         identity=digest,summary=summary,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(folder,req);data(n,t)
    print('AIRS',n,len(g['paired']),len(keep),*[r[k] for r in summary for k in ('tasks','qualified','distinct')],flush=True)
def seal(t):
    table=[];pins={};inc=0;scene=0
    for n in rec.DEV:
        q,a=data(n,t);prev,new=q['summary']
        assert q['request']['commit']==R.meta()['commit'] and q['request']['arm']==O.selection(n)
        assert prev['group']=='E2' and new['group']=='Volume'
        pins[str(n)]=rec.sha(dest(n,t)/'verified.json')
        table+=[prev,new];inc+=int(new['distinct']>prev['distinct']);scene+=int(new['qualified']>=2)
        for r in (prev,new):
            print('VOLUME44',n,r['group'],*[r[k] for k in ('sampled','strict','paired','clear','tasks','reused','qualified','distinct','blocks_union','outside5')])
    d=lock(t);req=dict(tag=t,prior=PRIOR,scenes=scene,improved=inc,pins=pins,advance=bool(inc>=2 and scene>=2),**R.meta(__file__,M.__file__))
    rec.table(d/'summary.csv',table);rec.seal(d,req,[d/'summary.csv']);rec.verify(d,req)
    print('VOLUME_LOCK',rec.sha(d/'verified.json'),scene,inc,int(req['advance']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['test','fit','seal']);p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    p.add_argument('--tag',required=True);a=p.parse_args();M.validate()
    if a.stage=='test':
        assert hasattr(W,'ind') and hasattr(W,'aperture') and hasattr(B.query,'uvw35')
        print('CHECK_AIR_GEOM',len(AXIS))
    elif a.stage=='seal':seal(a.tag)
    else:
        assert a.scan;R.setup()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
