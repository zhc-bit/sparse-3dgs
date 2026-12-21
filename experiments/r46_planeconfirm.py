"""46T1B. Propose a plane in weakly supported regions and calibrate on disjoint supported vertices."""
from . import r46_planeprior as V
from .r46_planeprior import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,unitplane,compare,norm,GROUP
PIN="6088e9b4b28ff711b15d6fd6395255dbbbf55e0f2ba80e7c7d65b48ef350413d"
ROOT=rec.checked(rec.base(46)/"results/46T1B-calplane/v1")
SEED=461128
BASE=("Self","Refit","Bias")
ARMS=BASE+tuple(k+s for k in BASE for s in ("Inv","Mix"))+("SelfEq","RefitEq")
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,fit_width=2.,gate=6.,angle=25.,maximum=1.,seed=SEED,views=[22,25,28],
           cameras=2,minimum=500,rank=15.,turn=5.,arms=list(ARMS))
def path(n=None,k="pred"):
    assert k in ("pred","score","lock") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    book=rec.read(V.path(None,"lock")/"verified.json",PIN)["request"]
    assert book==dict(pins=book["pins"],**V.params())
    d=V.path(n);rec.match(d/"verified.json",book["pins"][str(n)])
    cfg,x,cam,role,v,dirs=V.read(n)
    meta=rec.verify(d,cfg)
    with np.load(d/"probe.npz",allow_pickle=False) as h:assert np.array_equal(role,h["role"]) and np.array_equal(cam,h["camera"])
    self=meta["planes"]["Self"]
    req=dict(scan=n,mesh=cfg["mesh"],parent=book["pins"][str(n)],candidate=self,**params())
    return req,x,cam,role,v,dirs
def refit(seed,x,cam,use):
    p=seed.copy();keep=use.copy();valid=True;basis=0.;iters=0
    for j in range(7):
        t=x@p[:3]+p[3];kernel=np.maximum(0.,1.-(t/2.)**2)**2
        weights=np.zeros(len(x));groups=0
        for i in range(3):
            h=keep&(cam==i)
            if h.sum()<500 or kernel[h].sum()<1.e-6:continue
            groups+=1;weights[h]=kernel[h]/kernel[h].sum()
        if groups<2:valid=False;break
        w=weights/weights.sum()
        c=w@x;u=x-c
        eig,vec=np.linalg.eigh((u.T*w)@u)
        basis=float(np.sqrt(max(0.,eig[1])))
        q=unitplane(np.r_[vec[:,0],-c@vec[:,0]])
        if basis<15. or compare(q,seed)>5.:valid=False;break
        p=q;iters+=1
    if not valid:p=seed.copy()
    return p,dict(active=bool(valid),iterations=iters,groups=groups,basis=basis,tilt=compare(p,seed))
def err(x,dirs,p):
    dist=x@p[:3]+p[3];d=dirs@p[:3]
    return np.divide(-dist,d,out=np.zeros_like(dist),where=abs(d)>1.e-8),dist,abs(d)
def estimate(n,x,camera,role,v,dirs,seed):
    self,dist,co=err(x,dirs,seed)
    eligible=(abs(dist)<=6.)&(abs(v@seed[:3])>=np.cos(np.deg2rad(25.)))&(co>=.25)
    support=eligible&(role<=1);choose=eligible&(role>=2)
    assert not (support&choose).any()
    q,status=refit(seed,x,camera,support)
    cal,_,turn=err(x,dirs,q)
    assert (turn[choose]>.15).all()
    movements={}
    for name,move in zip(BASE,(self,cal,cal-self)):
        a=np.clip(move,-1.,1.)
        if not status["active"] and name!="Self":a[:]=0.
        a[~choose]=0.
        movements[name]=a;movements[name+"Inv"]=-a
        movements[name+"Mix"]=np.zeros_like(a)
    movements["SelfEq"]=np.zeros(len(x));movements["RefitEq"]=np.zeros(len(x))
    rng=np.random.default_rng(SEED+n)
    for i in range(3):
        for code in (2,3,4,5):
            m=choose&(camera==i)&(role==code)
            if not m.any():continue
            for name in BASE:
                u=movements[name][m];movements[name+"Mix"][m]=abs(u)*rng.permutation(np.where(u>=0.,1.,-1.))
            u,z=[movements[a][m] for a in ("Self","Refit")]
            t=min(abs(u).sum(),abs(z).sum())
            for name,g in (("SelfEq",u),("RefitEq",z)):
                movements[name][m]=g*(t/max(1.e-14,abs(g).sum()))
            assert abs(abs(movements["SelfEq"][m]).sum()-abs(movements["RefitEq"][m]).sum())<1.e-7
    for key in BASE:assert np.array_equal(abs(movements[key]),abs(movements[key+"Mix"]))
    shift=np.column_stack([movements[k][choose] for k in ARMS])
    assert np.isfinite(shift).all() and (abs(shift)<=1.+1.e-12).all()
    rows=[]
    for i in (-1,0,1,2):
        h=camera==i if i>=0 else np.ones(len(camera),bool)
        m=support&h;selected=choose&h
        rows.append(dict(scan=n,camera=i,**status,support=int(m.sum()),selected=int(selected.sum()),
                  med=float(np.median(abs(cal[selected]-self[selected]))) if selected.any() else -1.,
                  sumval=float(abs(cal[selected]-self[selected]).sum())))
    return {"Anchor":seed,"Cal":q},rows,dict(role=role,camera=camera,chosen=choose,distance=dist,shift=shift)
def predict(n):
    tic=time.monotonic();d=path(n)
    req,x,camera,role,v,dirs=read(n)
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    bank,rows,info=estimate(n,x,camera,role,v,dirs,np.array(req["candidate"]))
    with rec.produce(d/"probe.npz") as f:np.savez_compressed(f,**info)
    with np.load(d/"probe.npz",allow_pickle=False) as h:assert all(np.array_equal(h[k],a) for k,a in info.items())
    rec.table(d/"planes.csv",rows)
    rec.seal(d,req,[d/j for j in ("request.json","planes.csv","probe.npz")],planes={k:a.tolist() for k,a in bank.items()},seconds=time.monotonic()-tic)
    rec.verify(d,req)
    print("T1_FROZEN",n,np.bincount(role[info["chosen"]],minlength=6).tolist(),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def score(n,pin):
    tic=time.monotonic();d=path(n,"score");p=path(n)
    book=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert book==dict(pins=book["pins"],**params())
    req,x,cam,role,v,dirs=read(n)
    rec.match(p/"verified.json",book["pins"][str(n)]);meta=rec.verify(p,req)
    r=dict(scan=n,pin=pin,prior=book["pins"][str(n)],code=params()["code"],truth=E.ground(n))
    if (d/"verified.json").exists():rec.verify(d,r);return
    rec.put(d/"request.json",r)
    with np.load(p/"probe.npz",allow_pickle=False) as f:
        assert np.array_equal(f["role"],role) and np.array_equal(f["camera"],cam)
        mask=f["chosen"];dist=f["distance"];shift=f["shift"]
    anchor=np.array(meta["planes"]["Anchor"])
    assert np.max(abs((x@anchor[:3]+anchor[3])-dist))<1.e-7
    loc=E.dataset(n);obs=U.loadmat(loc/f"ObsMask/ObsMask{n}_10.mat")
    visible=U.P.visible(obs,x)
    plane=unitplane(np.ravel(U.loadmat(loc/f"ObsMask/Plane{n}.mat")["P"]).astype(float))
    sp=x@plane[:3]+plane[3]
    truth=np.array(o.io.read_point_cloud(str(loc/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(truth)
    pred=x[visible];old,j=tree.query(pred,workers=2,eps=0.)
    near=truth[j];pt=np.abs(near@anchor[:3]+anchor[3]);pg=np.abs(near@plane[:3]+plane[3])
    state=role[visible];ok=mask[visible];gap=abs(dist[visible]);sel=visible[mask]
    assert np.array_equal(pred[ok],x[mask][sel])
    bins=[];groups=[];summary=[]
    for code,name in enumerate(GROUP):
        g=state==code
        def write(out,band,a):
            out.append(dict(scan=n,role=name,band=band,n=int(a.sum()),chosen=int(ok[a].sum()),cap=float(np.minimum(old[a],20.).sum()),
                raw=old[a].sum(),hit1=int((old[a]<=1.).sum()),hit5=int((old[a]<=5.).sum()),
                nearest2=int((pt[a]<=2.).sum()),separation=float(abs(sp[visible][a]).sum()),
                floor2=int((pg[a]<=2.).sum()),floor10=int((pg[a]<=10.).sum())))
        write(groups,"All",g);write(groups,"Chosen",g&ok)
        index=np.searchsorted([1.5,6.,10.],gap,side="left")
        for i in range(4):write(bins,str(i),g&(index==i))
    assert sum(t["n"] for t in bins)==len(old)
    sta=state[ok];base=old[ok];rays=dirs[visible][ok];probes=shift[sel]
    for k,arm in enumerate(ARMS):
        amount=probes[:,k]
        alt=tree.query(pred[ok]+rays*amount[:,None],workers=2,eps=0.)[0]
        delta=alt-base
        assert (abs(delta)<=abs(amount)+1.e-8).all()
        for i,name in enumerate(GROUP):
            m=sta==i
            summary.append(dict(scan=n,arm=arm,role=name,n=int(m.sum()),eligible=len(pred),
                 raw=delta[m].sum(),cap=float((np.minimum(alt[m],20.)-np.minimum(base[m],20.)).sum()),
                 before=base[m].sum(),move=abs(amount[m]).sum(),signed=amount[m].sum(),
                 better=int((delta[m]<0.).sum()),net1=int((alt[m]<=1.).sum()-(base[m]<=1.).sum()),
                 net5=int((alt[m]<=5.).sum()-(base[m]<=5.).sum())))
    files=[d/"request.json"]
    for name,part in [("probe",summary),("groups",groups),("bins",bins)]:
        dest=d/(name+".csv");rec.table(dest,part);files.append(dest)
    angle=compare(anchor,plane);ht=abs(sp[visible][ok])
    rec.seal(d,r,files,angle=angle,gap=float(np.median(ht)) if len(ht) else -1.,
             count=int(visible.sum()),used=int(ok.sum()),seconds=time.monotonic()-tic)
    rec.verify(d,r)
    print("T1_SCORE",n,int(ok.sum()),round(angle,3),*[round(u["raw"],3) for u in summary if u["role"]=="Outside"],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
