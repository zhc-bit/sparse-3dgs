"""45B4e. Counterfactual localization checks. Never export poses or write to the generative branch."""
from . import r45_motionerror as X
from .r45_motionerror import T,V,B,np,Path,cv2,sha,json,csv,argparse,time,gc,S
SCHEMES=("Observed","IdealFit","IdealTest","IdealBoth","All")
PRE="6ff6da0199fbeeee4fedfc820beae60c9e8ef3b7766e0e3261458f6515a48fc7"
def counter(a,i,flow,mode,kind,seed,n,name,ref):
    c=a["E"][i];e=a["eligible"][i];fit=a["fit"]
    uv,h=V.proj(a["anchor"],a["K"],c[:3,:3],c[:3,3])
    assert (h[e]>.01).all()
    keep=flow[mode][:16].copy();z=keep[i]&e
    ids=z&fit
    ncell=len(np.unique(a["cell"][ids],axis=0))
    ready=bool(ids.sum()>=12 and ncell>=4 and (z&~fit).sum()>=8)
    out=dict(scan=n,arm=name,seed=seed,model=kind,mode=mode,frame=i+1,planned=int(e.sum()),
        fit=int(ids.sum()),cells=ncell,test=int((z&~fit).sum()),can=int(ready),fewfit=int(ids.sum()<12),
        fewtest=int((z&~fit).sum()<8),fewcells=int(ncell<4),matched=int(z.sum()))
    for key in SCHEMES:
        y=flow["uv"][:16].astype("f8").copy();used=keep.copy()
        if key=="IdealFit":y[i,fit]=uv[fit]
        if key=="IdealTest":y[i,~fit]=uv[~fit]
        if key in ("IdealBoth","All"):y[i]=uv
        if key=="All":used[i]=e
        r,_=V.pose(a,i,dict(uv=y,keep=used))
        if key!="All":assert r["good"]<=int(ready)
        if key=="Observed" and ref is not None:
            assert all(r[s]==int(ref[s]) for s in ("frame","good","fit","test","inliers","cells","track"))
        out[key]=r["good"];out[key+"In"]=r["inliers"];out[key+"Hold"]=r["holdmed"]
        out[key+"Ratio"]=r["ratio"]
    return out
def collect(n):
    orig,_=T.base(n);p=B.ROOT/"extend1/track"/f"scan{n}";u=X.read(p,S.PINS[str(n)])
    assert u["request"]["code"]==sha(Path(T.__file__).resolve())
    control=B.ROOT/"motion/graph1"/f"scan{n}"/"control";X.read(control,X.CONTROL[str(n)])
    with (p/"frames.csv").open() as f:
        rows={(z["arm"],int(z["seed"]),z["model"],z["trackmode"],int(z["frame"])):z for z in csv.DictReader(f)}
    assert len(rows)==288
    for name in B.ARMS[:2]:
        a=V.get(n,name)
        cases=[("Geometry",0,control/f"Geometry-{name}-0.npz")]
        for sd in B.SEEDS:
            cases += [("Native",sd,orig/f"viewcrafter-{name}-{sd}.npz"),("Extend",sd,p/f"{name}-{sd}.npz")]
        for kind,sd,file in cases:
            with np.load(file,allow_pickle=False) as r:flow={k:r[k] for k in ("uv","keep","keep2")}
            for mode in ("keep","keep2"):
                for i in range(1,16):
                    ref=rows[name,sd,kind,mode,i+1] if sd else None
                    yield counter(a,i,flow,mode,kind,sd,n,name,ref)
        del a;gc.collect()
def group(rows,y):
    assert len(rows)>0
    return dict(**y,n=len(rows),**{k:sum(int(a[k]) for a in rows) for k in
        ("can","fewfit","fewtest","fewcells",*SCHEMES,"fit","test","matched","planned")})
def run(t):
    assert t.isalnum()
    cv2.setNumThreads(1);st=time.monotonic()
    base=B.ROOT/"extend1";X.read(base/"ahead1",PRE)
    d=base/t;d.mkdir(exist_ok=False)
    req=dict(tag=t,parent=PRE,ctrl=X.CONTROL,orig=T.LOCK,new=S.PINS,code={Path(k).name:sha(Path(k).resolve())
                for k in (__file__,X.__file__,V.__file__,S.__file__,T.__file__)})
    files=[d/"request.json"];B.write(files[0],req)
    rows=[r for n in B.SCANS for r in collect(n)]
    assert len(rows)==600
    total=[];clips=[]
    for mode in ("keep","keep2"):
        for model in ("Native","Extend","Geometry"):
            for stage,domain in (("early",range(2,11)),("late",range(11,17)),("end",[16])):
                part=[r for r in rows if r["mode"]==mode and r["model"]==model and r["frame"] in domain]
                v=dict(mode=mode,model=model,stage=stage)
                total.append(group(part,v))
                for n,name,seed in sorted({(r["scan"],r["arm"],r["seed"]) for r in part}):
                    clips.append(group([r for r in part if (r["scan"],r["arm"],r["seed"])==(n,name,seed)],
                                       dict(**v,scan=n,arm=name,seed=seed)))
    assert len(total)==18 and len(clips)==120
    for name,items in [("frames",rows),("summary",total),("clips",clips)]:
        file=d/(name+".csv");V.table(file,items);files.append(file)
    B.write(d/"verified.json",dict(request=req,files={f.name:sha(f) for f in files},seconds=time.monotonic()-st))
    print("POSE_BOUND",sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="bound1");a=p.parse_args();assert __debug__;run(a.tag)
