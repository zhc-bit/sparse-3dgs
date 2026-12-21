"""46T2E. Predict relative risk from deleted groups of source anchors before evaluating geometry."""
from . import r46_rayplane as D
from .r46_rayplane import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm,W
from .r46_tileplane import G,PAIRS,robust,split
PIN="310874ae44a7ff1c43c0000be3978770904950f05468ad11ccb48e28b6f63204"
ROOT=rec.checked(rec.base(46)/"results/46T2E-jackplane/v1")
SEED=462041
ARMS=("Rms","Near","Radius","Gap","Disagree","Residual","Random")
def params():
    return dict(prior=PIN,code=rec.sha(Path(__file__)),arms=list(ARMS),seed=SEED,minpts=32,mincells=3,minvotes=4)
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def data(n):
    book=rec.read(D.path(None,"lock")/"verified.json",PIN)["request"]
    assert book==dict(pins=book["pins"],**D.params())
    d=D.path(n);rec.match(d/"verified.json",book["pins"][str(n)])
    cfg,x,t,cam,ray,use,origin=D.read(n);rec.verify(d,cfg)
    with np.load(d/"steps.npz",allow_pickle=False) as z:
        assert np.array_equal(z["chosen"],use)
        a,b=z["steps"][:,:2].T;opposite=z["opposed"][use]
        assert np.array_equal(origin[use],a) and ((a*b<0.)<=opposite).all()
        pick=a*b<0.;ids=np.flatnonzero(use)[pick];a=a[pick];b=b[pick]
    assert (a*b<0.).all()
    req=dict(scan=n,fit=cfg["fit"],parent=book["pins"][str(n)],**params())
    return req,x,cam,ray,ids,a,b,cfg["planes"]
def refit(n,p,K,e,pairs,x,data):
    rr=data[:,0].astype(int);ids=data[:,1].astype("i8")
    cell=np.floor(x[ids]/30.).astype("i8");b=data[:,6]
    assert np.array_equal(cell,data[:,2:5]) and not split(cell).any()
    if len(ids)<32 or len(np.unique(cell,axis=0))<3:return None
    loc=np.zeros((len(rr),3));w=np.zeros(len(rr));pair=np.zeros(len(rr))

    for r,(i,j,num,code,hold,uv) in enumerate(pairs):
        u=rr==r
        if not u.any():continue
        z=np.searchsorted(code,ids[u])
        assert np.array_equal(ids[u],code[z]) and not hold[z].any()
        assert len(set(ids[u]))==int(u.sum())
        ray=np.column_stack((uv[z],np.ones(len(z))))@np.linalg.inv(K[i]).T@e[i,:3,:3]
        org=-e[i,:3,3]@e[i,:3,:3]*1000.
        loc[u]=org-ray*((org@p[:3]+p[3])/(ray@p[:3]))[:,None]
        _,group,count=np.unique(cell[u],axis=0,return_inverse=True,return_counts=True)
        w[u]=1./(len(count)*count[group.reshape(-1)])
        pair[u]=1./u.sum()
        assert abs(w[u].sum()-1.)<1.e-10
    assert abs(loc@p[:3]+p[3]).max()<1.e-6 and (w>0.).all()
    w/=w.sum();pair/=pair.sum();ctr=w@loc
    a=p[:3];u=np.cross(a,np.eye(3)[np.argmin(abs(a))]);u/=norm(u);v=np.cross(a,u)
    one=np.ones((len(b),1));M=np.column_stack((one,(loc-ctr)@u,(loc-ctr)@v))
    span=float(np.sqrt(max(0.,np.linalg.eigvalsh((M[:,1:].T*w)@M[:,1:])[0])))
    beta,ok=robust(M,b,w)
    if not ok or span<1.e-8:return None
    angle=beta[1]*u+beta[2]*v
    t=np.r_[a-angle,p[3]-beta[0]+angle@ctr];t=t/norm(t[:3])
    return t,loc,ctr,np.stack((u,v)),np.linalg.inv((M[:,1:].T*w)@M[:,1:])
def shift(x,v,t):
    a=v@t[:3]
    if (abs(a)<1.e-6).any():return None
    return -(x@t[:3]+t[3])/a
def predict(n):
    tic=time.monotonic();d=path(n)
    cfg,x,cam,ray,ids,a,b,hp=data(n)
    doc,p,ref,old,K,e,Y,pairs,z,k,mesh,status=W.read(n)
    assert np.array_equal(x,mesh)
    src=W.path(n);rec.match(src/"verified.json",cfg["fit"])
    summary=rec.verify(src,doc);active=summary["info"]["active"]
    replay,_=W.fit(n,p,ref,old,K,e,pairs,x,status)
    assert all(np.allclose(q,hp[key],rtol=0.,atol=1.e-10) for key,q in replay.items())
    tests={};pool=[];notes=[];ranks=np.full((len(ids),len(ARMS)),255,dtype="u1");feat=np.zeros_like(ranks,dtype=float)
    if active:
        with np.load(G.path(n)/"anchors.npz",allow_pickle=False) as f:z=f["data"]
        target,loc,ctr,basis,inv=refit(n,p,K,e,pairs,x,z)
        assert np.allclose(target,hp["Tilt"],rtol=0.,atol=1.e-9)
        code=np.array([sum(PAIRS[int(r)]) for r in z[:,0]])
        for c in np.unique(code):tests["pair"+str(c)]=code!=c
        group=z[:,2:5].astype("i8")@np.array([73856093,19349663,83492791])%5
        for c in np.unique(group):tests["block"+str(c)]=group!=c
        y=x[ids];v=ray[ids]
        base=shift(y,v,p);now=shift(y,v,target)
        assert (base*now<0).all()
        for tag,keep in tests.items():
            r=refit(n,p,K,e,pairs,x,z[keep])
            f=shift(y,v,r[0]) if r is not None else None
            if f is not None:pool.append(f)
            notes.append(dict(group=tag,n=int(keep.sum()),ok=f is not None,plane=r[0].tolist() if r is not None else []))
        if len(pool)>=4:
            votes=np.stack(pool)
            rms=np.sqrt(((votes-now)**2).mean(0))
            s=(y-ctr)@basis.T
            near=cKDTree((loc-ctr)@basis.T).query(s,workers=2)[0]
            rad=np.sqrt(np.maximum(0.,((s@inv)*s).sum(1)))
            rng=np.random.default_rng(SEED+n)
            feat=np.column_stack((rms,near,rad,abs(now-base),(votes*now<0.).mean(0),abs(base),rng.random(len(ids))))
            assert np.isfinite(feat).all()
            for i in range(3):
                g=np.flatnonzero(cam[ids]==i)
                for j in range(feat.shape[1]):
                    order=g[np.lexsort((feat[g,-1],feat[g,j]))]
                    for l,r in enumerate(np.array_split(order,4)):ranks[r,j]=l
            assert (ranks<4).all()
    else:assert not len(ids)
    rec.put(d/"request.json",cfg)
    with rec.produce(d/"rank.npz") as f:np.savez_compressed(f,index=ids,features=feat,rank=ranks)
    rec.seal(d,cfg,[d/"request.json",d/"rank.npz"],active=active,votes=len(pool),notes=notes,selected=len(ids),timing=time.monotonic()-tic)
    rec.verify(d,cfg);print("T2E_FROZEN",n,active,len(pool),len(ids),flush=True)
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
    cfg,x,cam,ray,ids,a,b,hp=data(n);info=rec.verify(d,cfg)
    with np.load(d/"rank.npz") as f:
        assert np.array_equal(ids,f["index"]);feat=f["features"];ranks=f["rank"]
    doc=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",doc);files=[dest/"request.json"];stats=[];ret=0
    if info["votes"]>=4:
        root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
        pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
        keep=U.P.visible(obs,x)[ids];ret=int(keep.sum())
        def dist(s):return tree.query(x[ids]+ray[ids]*s[:,None],workers=2)[0]
        s=dist(a);t=dist(b);prior=dist(a*0.)
        assert (abs(s-t)<=abs(a-b)+1.e-8).all()
        for i in range(3):
            for j,arm in enumerate(ARMS):
                for q in range(4):
                    sel=(cam[ids]==i)&(ranks[:,j]==q)
                    g=sel&keep;f=feat[g,j]
                    row=dict(scan=n,source=i,arm=arm,bin=q,total=int(sel.sum()),visible=int(g.sum()),
                        value=f.sum(),old=prior[g].sum(),raw=s[g].sum(),trial=t[g].sum(),delta=(t[g]-s[g]).sum(),win=int((t[g]<s[g]).sum()))
                    for th in (1,5):row["net"+str(th)]=int((t[g]<=th).sum()-(s[g]<=th).sum())
                    stats.append(row)
        rec.table(dest/"buckets.csv",stats);files.append(dest/"buckets.csv")
    rec.seal(dest,doc,files,measured=ret,seconds=time.monotonic()-tic);rec.verify(dest,doc)
    print("T2E_SCORE",n,len(stats),ret,flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
