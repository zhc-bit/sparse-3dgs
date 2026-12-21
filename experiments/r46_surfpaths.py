"""46T3A. Continuity within the original camera mesh. No cross-view shortcuts, no evaluation files before lock."""
from . import r46_rayplane as D
from .r46_rayplane import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm,W,V
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
PIN="310874ae44a7ff1c43c0000be3978770904950f05468ad11ccb48e28b6f63204"
ROOT=rec.checked(rec.base(46)/"results/46T3A-surface/v1")
ARMS=("Photo","Geom","Direct")
def params():
    return dict(prior=PIN,code=rec.sha(Path(__file__)),angle=25.,width=6.,facing=.25,arms=list(ARMS))
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(D.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**D.params())
    d=D.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,ray,use,base=D.read(n);rec.verify(d,cfg)
    p=np.array(cfg["planes"]["Self"])
    with np.load(d/"steps.npz",allow_pickle=False) as f:
        assert np.array_equal(f["chosen"],use)
        a,b=f["steps"][:,:2].T;opp=f["opposed"][use];assert np.array_equal(a,base[use])
    g=W.G.path(n);rec.match(g/"verified.json",W.ANCHORS[str(n)]);rec.verify(g)
    doc=dict(scan=n,parent=h["pins"][str(n)],train=W.ANCHORS[str(n)],mesh=cfg["mesh"],**params())
    return doc,x,t,cam,ray,use,p,a,b,opp
def graph(x,t,cam,ok,p):
    size=len(x);good=ok[t];allEdges=[]
    for j in range(3):
        active=good[:,j]&good[:,(j+1)%3]
        a=t[active,j].astype("i8");b=t[active,(j+1)%3].astype("i8")
        assert np.array_equal(cam[a],cam[b])
        allEdges.append(np.minimum(a,b)*size+np.maximum(a,b))
    links=np.unique(np.concatenate(allEdges));a,b=np.divmod(links,size)
    step=x[b]-x[a];weight=norm(step)
    keep=(weight>0.)&(abs(step@p[:3])<=weight*np.sin(np.deg2rad(25.)))
    a,b,weight=a[keep],b[keep],weight[keep]
    adj=csr_matrix((weight,(a,b)),shape=(size,size))
    assert adj.nnz==int(keep.sum())
    return adj
def distance(adj,x,cam,ids,support):
    roots=np.flatnonzero(support)
    assert len(roots)>0
    path=dijkstra(adj,directed=False,indices=roots.astype("i4"),min_only=True,return_predecessors=False)[ids]
    direct=np.full(len(ids),np.inf);rank=np.full(len(ids),-1,"i1")
    for v in range(3):
        targets=np.flatnonzero(cam[ids]==v);src=roots[cam[roots]==v]
        if len(src):
            direct[targets]=cKDTree(x[src]).query(x[ids[targets]],workers=2)[0]
        order=targets[np.lexsort((ids[targets],direct[targets]))]
        for k,u in enumerate(np.array_split(order,4)):rank[u]=k
    assert (rank>=0).all() and (path>=direct-1.e-6).all()
    return path,direct,rank
def predict(n):
    tic=time.monotonic()
    doc,x,t,cam,ray,use,p,_,_,_=read(n)
    _,other,camera,role,normal,dirs=V.B.read(n)
    assert np.array_equal(x,other) and np.array_equal(camera,cam) and np.array_equal(ray,dirs)
    ok=(abs(x@p[:3]+p[3])<=6.)&(abs(normal@p[:3])>=np.cos(np.deg2rad(25.)))&(abs(ray@p[:3])>=.25)
    assert np.array_equal(use,ok&(role==5))
    geom=ok&(role<=1);photo=np.zeros(len(x),bool)
    with np.load(W.G.path(n)/"anchors.npz") as f:photo[f["data"][:,1].astype("i8")]=True
    assert not (photo&~geom).any()
    adj=graph(x,t,cam,ok,p);ids=np.flatnonzero(use)
    pathP,nearP,levelP=distance(adj,x,cam,ids,photo)
    pathG,nearG,levelG=distance(adj,x,cam,ids,geom)
    assert (pathP>=pathG-1.e-6).all()
    info=dict(index=ids,pathP=pathP,nearP=nearP,levelP=levelP,pathG=pathG,nearG=nearG,levelG=levelG)
    d=path(n);rec.put(d/"request.json",doc);rows=[]
    with rec.produce(d/"reach.npz") as f:np.savez_compressed(f,**info)
    for h,anchor,w,near in (("Photo",photo,pathP,nearP),("Geom",geom,pathG,nearG)):
        for i in range(3):
            group=cam[ids]==i;valid=np.isfinite(w)&group
            rows.append(dict(scan=n,arm=h,source=i,total=int(group.sum()),seeds=int((anchor&(cam==i)).sum()),connected=int(valid.sum()),path=w[valid].sum(),direct=near[valid].sum()))
    rec.table(d/"coverage.csv",rows)
    rec.seal(d,doc,[d/f for f in ("request.json","reach.npz","coverage.csv")],edge=int(adj.nnz),timing=time.monotonic()-tic)
    rec.verify(d,doc);print("T3A_FROZEN",n,len(ids),int(np.isfinite(pathP).sum()),int(np.isfinite(pathG).sum()),flush=True)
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
    cfg,x,t,cam,ray,use,p,a,b,opp=read(n);rec.verify(d,cfg)
    with np.load(d/"reach.npz") as f:
        ids=f["index"];near=f["nearP"];pathP=f["pathP"];pathG=f["pathG"];lvl=f["levelP"]
        assert np.array_equal(ids,np.flatnonzero(use))
    doc=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",doc)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    vis=U.P.visible(obs,x)[ids];view=cam[ids]
    def dist(q):return tree.query(x[ids]+q[:,None]*ray[ids],workers=2)[0]
    prior=dist(a*0.);old=dist(a);new=dist(b)
    assert (abs(new-old)<=abs(a-b)+1.e-8).all()
    if n==40:assert np.array_equal(new,old)
    stats=[]
    for i in range(3):
        for name,keep in (("Full",vis),("Oppose",vis&opp)):
            subset=keep&(view==i)
            for arm,method,levels in (("Photo",np.isfinite(pathP),(-1,0,1,2,3)),("Geom",np.isfinite(pathG),(-1,)),("Direct",lvl<=1,(-1,))):
                for l in levels:
                    filt=subset if l<0 else subset&(lvl==l)
                    for state in (0,1):
                        m=filt&(method==bool(state))
                        stats.append(dict(scan=n,source=i,group=name,arm=arm,band=l,reach=state,n=int(m.sum()),prior=prior[m].sum(),
                            base=old[m].sum(),trial=new[m].sum(),delta=(new[m]-old[m]).sum(),net1=int((new[m]<=1.).sum()-(old[m]<=1.).sum()),
                            net5=int((new[m]<=5.).sum()-(old[m]<=5.).sum())))
    rec.table(dest/"pairs.csv",stats)
    rec.seal(dest,doc,[dest/f for f in ("request.json","pairs.csv")],seconds=time.monotonic()-tic);rec.verify(dest,doc)
    print("T3A_SCORE",n,int(vis.sum()),int((vis&np.isfinite(pathP)).sum()),flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
