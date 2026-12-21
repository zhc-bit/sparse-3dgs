"""46U4. Replay sealed bounded occlusion shifts on both independently resampled and transported full surfaces."""
from . import r46_signhit as P, dtu_fast_samples as D
from .r46_signhit import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
from .r6_dtu_nvrtc import Engine
from .dtueval_chunked import fingerprint
ROOT=rec.checked(rec.base(46)/"results/46U4-resample/v1")
PIN="649d548d88da3f72fbf5965dab65a58e0c7a51dd8dc6af55c2907a7213f4dc6d"
ARMS=("Direct","Reverse","Closer")
SEEDS=(23,47,79)
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,arms=list(ARMS),seeds=list(SEEDS),maxedge=.30,grid=rec.sha(Path(U.__file__)),thin=rec.sha(Path(D.__file__)))
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(P.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**P.params())
    d=P.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    v,x,t,cam,role,dirs,_=P.read(n);rec.verify(d,v)
    req=dict(scan=n,mesh=v["mesh"],parent=h["pins"][str(n)],**params())
    return req,x,t,dirs,d
def predict(n):
    tic=time.monotonic()
    cfg,x,t,dirs,p=read(n);d=path(n)
    if (d/"verified.json").exists():rec.verify(d,cfg);return
    rec.put(d/"request.json",cfg)
    with np.load(p/"signs.npz",allow_pickle=False) as a:
        idx=a["idx"];moves=a["moves"][:,P.MODES.index("Bound")]
    coords=[];sums={}
    for arm in ARMS:
        delta=moves[:,P.ARMS.index(arm)]
        metre=(x[idx]+dirs[idx]*delta[:,None])*.001
        xyz=metre*1000.
        assert np.max(abs(norm(xyz-x[idx])-abs(delta)))<1.e-8
        coords.append(metre);full=x.copy();full[idx]=xyz
        sums[arm]=fingerprint(full)
    with rec.produce(d/"update.npz") as f:
        np.savez_compressed(f,idx=idx,metres=np.stack(coords))
    rec.seal(d,cfg,[d/"request.json",d/"update.npz"],inputs=fingerprint(x),faces=fingerprint(t),vertices=sums,seconds=time.monotonic()-tic)
    rec.verify(d,cfg);print("U4_PRED",n,len(idx),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def metrics(engine,raw,obs,stl,valid,touched,trace=None):
    bb=obs["BB"].astype(np.float32)
    ok=((raw>=bb[:1]-60)&(raw<bb[1:]+120)).all(1)
    inside=raw[ok];grid=np.around((inside-bb[:1])/obs["Res"]).astype("i4")
    mask=obs["ObsMask"];yes=((grid>=0)&(grid<np.array(mask.shape)[None])).all(1)
    vis=mask[tuple(grid[yes].T)].astype(bool)
    query=inside[yes][vis];rise=touched[ok][yes][vis]
    del grid
    rows=[];finger={}
    for name,ref,z in [("d2s",stl,query),("s2d",inside,stl[valid])]:
        d=engine.fit(ref).kneighbors(z,n_neighbors=1,return_distance=True)[0].ravel()
        if trace is not None:
            want=trace["dist_"+name];assert fingerprint(d.reshape(*want["shape"]))==want
        finger[name]=fingerprint(d)
        r=U.hist(d)
        rows.append(dict(which=name,n=len(d),keep=r["keep"],mean=r["mean"],cap=r["cap20"],bad=r["bad"],F1=r["F1"],F5=r["F5"],
            changed=int(rise.sum()) if name=="d2s" else 0,local=float(d[rise].sum()) if name=="d2s" else 0.))
    return rows,finger
def one(n,pin,arm,seed,base,t,other,obs,stl,valid,engine,head):
    dest=path(n,"score")/f"{arm}-{seed}"
    req=dict(**head,arm=arm,seed=seed)
    if (dest/"verified.json").exists():rec.verify(dest,req);return rec.sha(dest/"verified.json")
    rec.put(dest/"request.json",req);tic=time.monotonic()
    rows=[];proof={};samplers=["K5",arm]
    for s in samplers:
        a,b=(base["x"],other) if s=="K5" else (other,base["x"])
        raw,moved=U.pairgrid(a,t,b)
        order=np.arange(len(raw),dtype=np.int64);np.random.default_rng(seed).shuffle(order)
        yes,key=D.thin(raw[order],ROOT/"support"/f"scan{n}")
        index=order[yes];del order
        ring=fingerprint(raw[index])
        if s=="K5" and seed==23:
            assert len(raw)==base["trace"]["raw_sample_count"] and ring==base["trace"]["data_down"]
            with np.load(base["comp"],allow_pickle=False) as r:assert np.array_equal(yes,np.unpackbits(r["bits"],count=len(raw)))
        proof[s]=dict(points=ring,index=fingerprint(index),compiler=key,count=len(raw),kept=len(index),distances={})
        mask=np.any(raw[index]!=moved[index],axis=1)
        for geom,loc in [(s,raw),("K5" if s!="K5" else arm,moved)]:
            trace=base["trace"] if seed==23 and s==geom=="K5" else None
            r,f=metrics(engine,loc[index],obs,stl,valid,mask,trace)
            for row in r:
                if trace:assert abs(row["keep"]-base["row"][row["which"]+"_keep"])<1.e-10
                rows.append(dict(scan=n,seed=seed,arm=arm,sampler=s,surface=geom,**row))
            proof[s]["distances"][geom]=f
            print("U4_CELL",n,seed,s,geom,round(.5*(r[0]["keep"]+r[1]["keep"]),9),flush=True)
        del raw,moved,loc,mask,index,yes;gc.collect()
    rec.table(dest/"full.csv",rows)
    rec.seal(dest,req,[dest/"request.json",dest/"full.csv"],proof=proof,seconds=time.monotonic()-tic)
    rec.verify(dest,req);return rec.sha(dest/"verified.json")
def score(n,pin):
    tic=time.monotonic();dest=path(n,"score")
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**params())
    d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    v=rec.verify(d);assert v["request"]["scan"]==n and all(v["request"][k]==a for k,a in params().items())
    req=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",req)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    plane=U.loadmat(root/f"ObsMask/Plane{n}.mat")["P"]
    stl=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points)
    valid=((plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0)
    base=U.readout(n,"K5")
    assert fingerprint(base["t"])==v["faces"] and fingerprint(base["x"])==v["inputs"]
    with np.load(d/"update.npz",allow_pickle=False) as bank:
        idx=bank["idx"];coords=bank["metres"]
    engine=Engine("cuda",dest);audit={}
    for seed in SEEDS:
        for j,arm in enumerate(ARMS if seed==23 else ARMS[:1]):
            y=base["x"].copy();y[idx]=coords[j]*1000.
            assert fingerprint(y)==v["vertices"][arm]
            audit[arm+"-"+str(seed)]=one(n,pin,arm,seed,base,base["t"],y,obs,stl,valid,engine,req)
    rec.seal(dest,req,[dest/"request.json"],pins=audit,seconds=time.monotonic()-tic)
    rec.verify(dest,req);print("U4_SCORE",n,len(audit),round(time.monotonic()-tic,3),flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
