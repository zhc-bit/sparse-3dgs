"""46T2D. Source-calibrated plane probe outside both other cameras. Fixed rays and same distortion budget."""
from . import r46_heightcap as V,r46_tileplane as W
from .r46_heightcap import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
PIN="38b8acf98a549859a052be3454c2c812799db1e04058e35649cabeb4cf357d30"
HEIGHT="41b86270727a32f236ce49ced65f140c70b87b73110b1c7a20fedb881730ce64"
ROOT=rec.checked(rec.base(46)/"results/46T2D-rayplane/v1")
ARMS=("Self","Tilt","Refit","Old","Move","TiltPair","Shuffle","Mirror","Reverse","Delta")
LIMIT=V.LIMIT
def params():
    return dict(prior=PIN,height=HEIGHT,code=rec.sha(Path(__file__)),edge=LIMIT,arms=list(ARMS),state="Outside",max_mm=1.,parallel=.1)
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(V.path(None,"lock")/"verified.json",HEIGHT)["request"]
    assert h==dict(pins=h["pins"],**V.params())
    d=V.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,dirs,use,raw=V.read(n);rec.verify(d,cfg)
    with np.load(d/"steps.npz",allow_pickle=False) as f:
        assert np.array_equal(use,f["chosen"]) and np.array_equal(raw[use],f["steps"][:,0])
        baseline=np.zeros(len(x));baseline[use]=f["steps"][:,1]
    book=rec.read(W.path(None,"lock")/"verified.json",PIN)["request"]
    assert book==dict(pins=book["pins"],**W.params())
    src=W.path(n);rec.match(src/"verified.json",book["pins"][str(n)]);p=rec.verify(src)
    assert p["request"]["model"]==cfg["mesh"] and set(p["planes"])==set(ARMS[:8])
    q=rec.read(V.B.path(n)/"verified.json",cfg["parent"])["request"]
    assert np.array_equal(q["candidate"],p["planes"]["Self"])
    req=dict(scan=n,mesh=cfg["mesh"],parent=h["pins"][str(n)],fit=book["pins"][str(n)],planes=p["planes"],**params())
    return req,x,t,cam,dirs,use,baseline
def propose(x,t,cam,dirs,use,baseline,bank):
    steps=[];notes=[];full={}
    for arm in ARMS:
        near=0
        if arm=="Reverse":steps.append(-steps[1]);notes.append(dict(arm=arm,parallel=0));continue
        if arm=="Delta":
            disp=full["Tilt"]-full["Self"]
            den=dirs@np.array(bank["Tilt"])[:3];disp[abs(den)<.1]=0.;near=int((use&(abs(den)<.1)).sum())
        else:
            p=np.array(bank[arm]);r=x@p[:3]+p[3];v=dirs@p[:3]
            ok=use&(abs(v)>=.1);near=int(use.sum()-ok.sum())
            disp=np.divide(-r,v,out=np.zeros_like(r),where=ok)
            if arm in ("Self","Tilt"):full[arm]=disp
        proposed=np.clip(disp,-1.,1.)
        step,record=V.contract(x,t,cam,dirs,use,proposed)
        assert not np.any(step[~use,1])
        steps.append(step[:,1].copy())
        notes.append(dict(arm=arm,parallel=near,iterations=record["iterations"],reduced=int((abs(step[:,1])<abs(proposed)-1.e-10).sum())))
    assert np.array_equal(steps[0],baseline)
    oppose=full["Tilt"]*full["Self"]<0.
    assert not oppose[~use].any()
    return np.column_stack(steps),notes,oppose
def predict(n):
    d=path(n);tic=time.monotonic();cfg,x,t,cam,dirs,use,raw=read(n)
    if (d/"verified.json").exists():rec.verify(d,cfg);return
    rec.put(d/"request.json",cfg)
    steps,record,opposed=propose(x,t,cam,dirs,use,raw,cfg["planes"])
    near=t[use[t].any(1)];checks=[]
    for j,key in enumerate(ARMS):
        a=steps[:,j];q=V.audit(x,near,a[:,None]*dirs)
        if key in ARMS:
            assert q["maxedge"]<=LIMIT+1.e-8 and q["jac"]<=2.*LIMIT+1.e-8 and q["flip"]==q["over60"]==q["zero"]==0
            assert q["turn"]<=np.degrees(np.arcsin(2.*LIMIT))+1.e-5
        checks.append(dict(scan=n,arm=key,count=int(use.sum()),moved=int((a!=0.).sum()),total=abs(a).sum(),reduced=record[j].get("reduced",record[1]["reduced"]),parallel=record[j]["parallel"],**q))
    rec.table(d/"shape.csv",checks)
    with rec.produce(d/"steps.npz") as z:np.savez_compressed(z,steps=steps[use],chosen=use,opposed=opposed)
    rec.seal(d,cfg,[d/z for z in ("request.json","steps.npz","shape.csv")],timing=time.monotonic()-tic,diagnostics=record)
    rec.verify(d,cfg);print("T2D_FROZEN",n,len(record),round(checks[1]["total"]/checks[0]["total"],4),round(checks[1]["turn"],3),flush=True)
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
        steps=np.zeros((len(x),len(ARMS)));steps[use]=f["steps"];opposed=f["opposed"]
    assert np.array_equal(steps[:,0],raw) and np.array_equal(steps[:,1],-steps[:,8])
    prior=V.path(n,"score");check=rec.verify(prior)
    assert check["request"]["pin"]==HEIGHT
    with (prior/"full.csv").open() as a:refs={r["kind"]:r for r in csv.DictReader(a) if r["arm"]=="Bound"}
    doc=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n),check=rec.sha(prior/"verified.json"))
    if (dest/"verified.json").exists():rec.verify(dest,doc);return
    rec.put(dest/"request.json",doc)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    limited=opposed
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
            for subset,k in (("Oppose",reduced[ids]),("Other",~reduced[ids])):
                rows.append(result(subset,k))
            rows.append(result("Protected",dist==0.))
            if arm=="Self":
                assert abs(r["raw"]-float(ref["raw"]))<1.e-6 and all(r[h]==int(ref[h]) for h in ("net1","net5"))
    rec.table(dest/"parts.csv",rows);rec.table(dest/"full.csv",total)
    rec.seal(dest,doc,[dest/z for z in ("request.json","parts.csv","full.csv")],seconds=time.monotonic()-tic);rec.verify(dest,doc)
    print("T2D_SCORE",n,[(round(r["raw"]/r["eligible"],6),r["net1"]) for r in total[:3]],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
