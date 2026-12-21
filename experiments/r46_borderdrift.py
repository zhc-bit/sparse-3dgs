"""46T3B. Signed increases in plane residuals along shortest same-camera paths. Lock before scoring."""
from . import r46_surfpaths as C
from .r46_surfpaths import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm,W,V,D,dijkstra
PIN="467d25485097b7316e7b78d4ded32c85f476d107f90d92c4eed3e403c386eabe"
ROOT=rec.checked(rec.base(46)/"results/46T3B-drift/v1")
ARMS=("Adjusted","Random","Raw","End")
SEED=463204
def params():
    return dict(prior=PIN,code=rec.sha(Path(__file__)),seed=SEED,quantiles=4,frac=[.25,.50,.75],arms=list(ARMS))
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(C.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**C.params())
    d=C.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,ray,use,p,a,b,opp=C.read(n);rec.verify(d,cfg)
    planes=rec.read(D.path(n)/"verified.json",cfg["parent"])["request"]["planes"]
    tilt=np.array(planes["Tilt"]);assert abs(np.linalg.norm(tilt[:3])-1.)<1.e-7
    doc=dict(scan=n,parent=h["pins"][str(n)],mesh=cfg["mesh"],**params())
    return doc,x,t,cam,ray,use,p,a,b,tilt
def drift(adj,x,src,ids,tilt):
    dist,prev,roots=dijkstra(adj,directed=False,indices=np.flatnonzero(src).astype("i4"),min_only=True,return_predecessors=True)
    ok=np.isfinite(dist[ids])&(dist[ids]>0.)
    base=ids[ok];a=roots[base]
    assert (a>=0).all() and src[a].all() and (dist[a]==0.).all()
    verts=np.flatnonzero((prev>=0)&np.isfinite(dist))
    par=prev[verts]
    assert (dist[verts]>dist[par]).all()
    assert np.allclose(dist[verts]-dist[par],norm(x[verts]-x[par]),rtol=1.e-7,atol=1.e-7)
    steps=np.arange(len(x),dtype="i4")
    steps[verts]=par
    levels=[steps]
    while not np.array_equal(levels[-1][levels[-1][base]],levels[-1][base]):
        levels.append(levels[-1][levels[-1]])
        assert len(levels)<30
    assert np.array_equal(levels[-1][base],a)
    height=x@tilt[:3]+tilt[3];values=[]
    for frac in params()["frac"]:
        target=dist[base]*frac
        u=base.copy()
        for jump in reversed(levels):
            k=jump[u];u=np.where(dist[k]>=target,k,u)
        v=prev[u];assert (v>=0).all() and (dist[v]<=target).all() and (dist[u]>=target).all()
        w=(target-dist[v])/(dist[u]-dist[v])
        h=(1.-w)*height[v]+w*height[u]
        assert (w>=0.).all() and (w<=1.).all()
        values.append(h-height[a])
    stations=np.column_stack([*values,height[base]-height[a]])
    assert np.isfinite(stations).all()
    return dist[ids],ok,stations,a
def strata(index,source,dist,q,n):
    def bins(rows,x):return np.array_split(rows[np.lexsort((index[rows],x[rows]))],4)
    risk=abs(q[:,:3].mean(axis=1));last=abs(q[:,-1]);rng=np.random.default_rng(SEED+n)
    band=np.full(len(q),-1,"i1");levels=np.full((len(q),len(ARMS)),-1,"i1")
    for i in range(3):
        rows=np.flatnonzero(source==i)
        for r,v in enumerate(bins(rows,dist)):
            for c,f in enumerate(bins(v,last)):
                band[f]=4*r+c
                for k,u in enumerate(bins(f,risk)):levels[u,0]=k
                for k,u in enumerate(np.array_split(rng.permutation(f),4)):levels[u,1]=k
        for j,y in enumerate([risk,last],2):
            for k,u in enumerate(bins(rows,y)):levels[u,j]=k
    assert (levels>=0).all() and (band>=0).all() and (band<=15).all()
    return band,levels
def predict(n):
    tic=time.monotonic()
    doc,x,t,cam,ray,use,p,_,_,tilt=read(n)
    _,other,camera,role,normal,dirs=V.B.read(n)
    assert np.array_equal(x,other) and np.array_equal(camera,cam) and np.array_equal(ray,dirs)
    same=(abs(x@p[:3]+p[3])<=6.)&(abs(normal@p[:3])>=np.cos(np.deg2rad(25.)))&(abs(ray@p[:3])>=.25)
    assert np.array_equal(use,same&(role==5))
    adj=C.graph(x,t,cam,same,p);ids=np.flatnonzero(use)
    length,valid,heights,anchor=drift(adj,x,same&(role<=1),ids,tilt)
    with np.load(C.path(n)/"reach.npz",allow_pickle=False) as f:
        assert np.array_equal(f["index"],ids) and np.array_equal(f["pathG"],length)
    idx=ids[valid];view=cam[idx]
    assert np.array_equal(view,cam[anchor])
    band,level=strata(idx,view,length[valid],heights,n)
    d=path(n);rec.put(d/"request.json",doc);rows=[]
    with rec.produce(d/"drift.npz") as f:
        np.savez_compressed(f,ids=ids,valid=valid,length=length[valid],heights=heights,anchor=anchor,band=band,level=level)
    for i in range(3):
        take=view==i;h=heights[take];part=length[valid][take]
        rows.append(dict(scan=n,source=i,total=int((cam[ids]==i).sum()),n=int(take.sum()),path=part.sum(),
            risk=abs(h[:,:3].mean(1)).sum(),absolute=abs(h[:,:3]).mean(1).sum(),end=abs(h[:,-1]).sum(),
            consistent=int(((h.min(1)>0.)|(h.max(1)<0.)).sum())))
    rec.table(d/"summary.csv",rows)
    rec.seal(d,doc,[d/f for f in ("request.json","drift.npz","summary.csv")],timing=time.monotonic()-tic)
    rec.verify(d,doc);print("T3B_FROZEN",n,len(ids),int(valid.sum()),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def score(n,pin):
    tic=time.monotonic();dest=path(n,"score")
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**params())
    d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,ray,use,p,a,b,tilt=read(n);rec.verify(d,cfg)
    with np.load(d/"drift.npz",allow_pickle=False) as f:
        ids=f["ids"];v=f["valid"];level=f["level"];band=f["band"];length=f["length"];heights=f["heights"]
        assert np.array_equal(ids,np.flatnonzero(use))
    i1=ids[v];views=cam[i1]
    g,r=strata(i1,views,length,heights,n)
    assert np.array_equal(g,band) and np.array_equal(r,level)
    doc=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",doc)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    vis=U.P.visible(obs,x)[ids];view=cam[ids]
    def dist(q):return tree.query(x[ids]+q[:,None]*ray[ids],workers=2)[0]
    prior=dist(a*0.);old=dist(a);new=dist(b)
    assert (abs(new-old)<=abs(a-b)+1.e-8).all()
    if n==40:assert np.array_equal(new,old)
    checks=[dict(scan=n,visible=int(vis.sum()),paired=int(vis[v].sum()),old=old[vis].sum(),new=new[vis].sum(),
         delta=(new[vis]-old[vis]).sum(),pairedDelta=(new[v]-old[v])[vis[v]].sum())]
    stats=[];risk=abs(heights[:,:3].mean(1));last=abs(heights[:,-1]);eligible=vis[v]
    actual=old[v];test=new[v]
    for i in range(3):
        subset=eligible&(views==i)
        for j,arm in enumerate(ARMS):
            for l in (range(16) if j<2 else [-1]):
                zone=subset if l<0 else subset&(band==l)
                for k in range(4):
                    m=zone&(level[:,j]==k)
                    stats.append(dict(scan=n,source=i,arm=arm,band=l,level=k,n=int(m.sum()),risk=risk[m].sum(),
                        last=last[m].sum(),path=length[m].sum(),base=actual[m].sum(),trial=test[m].sum(),
                        delta=(test[m]-actual[m]).sum(),one=int((test[m]<=1.).sum()-(actual[m]<=1.).sum()),
                        five=int((test[m]<=5.).sum()-(actual[m]<=5.).sum())))
    rec.table(dest/"pairs.csv",stats);rec.table(dest/"checks.csv",checks)
    rec.seal(dest,doc,[dest/f for f in ("request.json","pairs.csv","checks.csv")],seconds=time.monotonic()-tic);rec.verify(dest,doc)
    print("T3B_SCORE",n,int(vis.sum()),int(eligible.sum()),flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
