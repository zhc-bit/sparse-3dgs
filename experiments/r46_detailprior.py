"""46T1D. Separate smooth plane bias from residual relief in camera-local plane coordinates."""
from . import r46_heightcap as V
from .r46_heightcap import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
from scipy.ndimage import gaussian_filter
PIN="41b86270727a32f236ce49ced65f140c70b87b73110b1c7a20fedb881730ce64"
ROOT=rec.checked(rec.base(46)/"results/46T1D-detail/v1")
ARMS=("Full","Detail","Trend","Reverse","FullEq","DetailEq")
LIMIT=V.LIMIT
STEP=2.
SIGMA=8.
def params():
    return dict(prior=PIN,code=rec.sha(Path(__file__)),edge=LIMIT,arms=list(ARMS),state="Outside",max_mm=1.,step=STEP,sigma=SIGMA)
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(V.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**V.params())
    d=V.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,dirs,use,raw=V.read(n);rec.verify(d,cfg)
    with np.load(d/"steps.npz",allow_pickle=False) as f:
        assert np.array_equal(use,f["chosen"]) and np.array_equal(raw[use],f["steps"][:,0])
        baseline=np.zeros(len(x));baseline[use]=f["steps"][:,1]
    q=rec.read(V.B.path(n)/"verified.json",cfg["parent"])["request"]
    req=dict(scan=n,mesh=cfg["mesh"],parent=h["pins"][str(n)],candidate=q["candidate"],**params())
    return req,x,t,cam,dirs,use,baseline
def kernel(q,r):
    u=(q-q.min(0))/STEP+2.
    ij=np.floor(u).astype("i4");a,b=(u-ij).T
    shape=tuple(ij.max(0)+4);fac=[];w=np.zeros(shape);f=np.zeros(shape)
    for i,j in ((0,0),(0,1),(1,0),(1,1)):
        ix=ij[:,0]+i,ij[:,1]+j
        c=(a if i else 1.-a)*(b if j else 1.-b)
        np.add.at(w,ix,c);np.add.at(f,ix,c*r);fac.append((ix,c))
    assert abs(w.sum()-len(r))<1.e-6 and abs(f.sum()-r.sum())<1.e-6
    def blur(v):
        y=gaussian_filter(v,sigma=SIGMA/STEP,mode="constant",cval=0.,truncate=4.)
        return sum(c*y[ix] for ix,c in fac)
    den=blur(w);assert (den>0.).all()
    z=blur(f)/den
    assert np.isfinite(z).all() and z.min()>=r.min()-1.e-10 and z.max()<=r.max()+1.e-10
    return z
def propose(x,t,cam,dirs,use,baseline,p):
    a=p[:3];u=np.eye(3)[abs(a).argmin()];h=np.cross(a,u);h/=norm(h);k=np.cross(a,h)
    assert np.max(abs(np.stack((h,k,a))@np.stack((h,k,a)).T-np.eye(3)))<1.e-10
    r=x@a+p[3];v=dirs@a
    assert (abs(v[use])>=.25).all()
    trend=np.zeros(len(x));notes=[]
    for i in range(3):
        m=use&(cam==i)
        if not m.any():continue
        q=x[m]@np.stack((h,k)).T
        trend[m]=kernel(q,r[m])
        notes.append(dict(source=i,n=int(m.sum()),raw_rms=float(np.sqrt(np.mean(r[m]**2))),
            trend_rms=float(np.sqrt(np.mean(trend[m]**2))),detail_rms=float(np.sqrt(np.mean((r[m]-trend[m])**2)))))
    curves=[]
    for value in (r,r-trend,trend):
        raw=np.zeros(len(x));raw[use]=np.clip(-value[use]/v[use],-1.,1.)
        step,record=V.contract(x,t,cam,dirs,use,raw);curves.append(step[:,1].copy())
    full,detail,low=curves
    assert np.array_equal(full,baseline)
    mass=full.copy();fine=detail.copy()
    for i in range(3):
        m=use&(cam==i)
        tot=min(abs(full[m]).sum(),abs(detail[m]).sum())
        for w in (mass,fine):
            w[m]*=tot/max(1.e-12,abs(w[m]).sum())
        assert abs(abs(mass[m]).sum()-abs(fine[m]).sum())<1.e-7
    return np.column_stack([full,detail,low,-detail,mass,fine]),notes
def predict(n):
    d=path(n);tic=time.monotonic();cfg,x,t,cam,dirs,use,raw=read(n)
    if (d/"verified.json").exists():rec.verify(d,cfg);return
    rec.put(d/"request.json",cfg)
    steps,record=propose(x,t,cam,dirs,use,raw,np.array(cfg["candidate"]))
    near=t[use[t].any(1)];checks=[]
    for j,key in enumerate(ARMS):
        a=steps[:,j];q=V.audit(x,near,a[:,None]*dirs)
        if key in ARMS:
            assert q["maxedge"]<=LIMIT+1.e-8 and q["jac"]<=2.*LIMIT+1.e-8 and q["flip"]==q["over60"]==q["zero"]==0
            assert q["turn"]<=np.degrees(np.arcsin(2.*LIMIT))+1.e-5
        checks.append(dict(scan=n,arm=key,count=int(use.sum()),moved=int((a!=0.).sum()),total=abs(a).sum(),reduced=int((abs(a)<abs(raw)-1.e-10).sum()),**q))
    rec.table(d/"shape.csv",checks)
    with rec.produce(d/"steps.npz") as z:np.savez_compressed(z,steps=steps[use],chosen=use)
    rec.seal(d,cfg,[d/z for z in ("request.json","steps.npz","shape.csv")],timing=time.monotonic()-tic,diagnostics=record)
    rec.verify(d,cfg);print("T1D_FROZEN",n,len(record),round(checks[1]["total"]/checks[0]["total"],4),round(checks[1]["turn"],3),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def score(n,pin):
    import csv
    tic=time.monotonic();dest=path(n,"score")
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**params())
    d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,ray,use,raw=read(n);rec.verify(d,cfg)
    with np.load(d/"steps.npz",allow_pickle=False) as f:
        assert np.array_equal(use,f["chosen"])
        steps=np.zeros((len(x),len(ARMS)));steps[use]=f["steps"]
    assert np.array_equal(steps[:,0],raw) and np.array_equal(steps[:,1],-steps[:,3])
    prior=V.path(n,"score");check=rec.verify(prior)
    assert check["request"]["pin"]==PIN
    with (prior/"full.csv").open() as a:refs={r["kind"]:r for r in csv.DictReader(a) if r["arm"]=="Bound"}
    doc=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n),check=rec.sha(prior/"verified.json"))
    if (dest/"verified.json").exists():rec.verify(dest,doc);return
    rec.put(dest/"request.json",doc)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    limited=abs(steps[:,1])<abs(steps[:,0])-1.e-10
    rows=[];total=[]
    for kind in ("vertex","face"):
        if kind=="vertex":
            base=x;select=use;reduced=limited
        else:
            base=x[t].mean(1);select=use[t].any(1);reduced=limited[t].any(1)
        visible=U.P.visible(obs,base);ids=np.flatnonzero(visible&select)
        loc=base[ids];old=tree.query(loc,k=1,workers=2,eps=0.)[0]
        whole=int(visible.sum());eligible=len(ids)
        ref=refs[kind];assert eligible==int(ref["n"]) and whole==int(ref["eligible"])
        for j,arm in enumerate(ARMS):
            motion=ray*steps[:,j,None]
            m=motion[ids] if kind=="vertex" else motion[t[ids]].mean(1)
            dst=tree.query(loc+m,k=1,workers=2,eps=0.)[0]
            change=dst-old;dist=norm(m)
            assert (abs(change)<=dist+1.e-8).all()
            def result(label,h):
                out=dict(scan=n,kind=kind,arm=arm,part=label,eligible=whole,n=int(h.sum()),
                   raw=change[h].sum(),cap=(dst[h].clip(max=20.)-old[h].clip(max=20.)).sum(),move=dist[h].sum(),pre=old[h].sum())
                for th in (1,5):
                    enter=int(((old[h]>th)&(dst[h]<=th)).sum())
                    leave=int(((old[h]<=th)&(dst[h]>th)).sum())
                    out.update({"enter"+str(th):enter,"exit"+str(th):leave,"net"+str(th):enter-leave})
                return out
            r=result("All",np.ones(len(loc),bool));total.append(r)
            for subset,k in (("Limited",reduced[ids]),("Unchanged",~reduced[ids])):
                rows.append(result(subset,k))
            rows.append(result("Protected",dist==0.))
            if arm=="Full":
                assert abs(r["raw"]-float(ref["raw"]))<1.e-6 and all(r[h]==int(ref[h]) for h in ("net1","net5"))
    rec.table(dest/"parts.csv",rows);rec.table(dest/"full.csv",total)
    rec.seal(dest,doc,[dest/z for z in ("request.json","parts.csv","full.csv")],seconds=time.monotonic()-tic);rec.verify(dest,doc)
    print("T1D_SCORE",n,[(round(r["raw"]/r["eligible"],6),r["net1"]) for r in total[:3]],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
