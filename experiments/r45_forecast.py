"""45B4d. Early fit only. Evaluate raw, fixed, speed trend, alternate seed, and reversed trend.
Do not update any cameras or apply to the actual video or generated geometry."""
from . import r45_motionerror as X
from .r45_motionerror import T,V,B,np,Path,cv2,sha,json,csv,argparse,time,gc,S
EP="cba7f154818bc90fedda079e0a20b8e312c831735cf862982545ae408b36fb01"
MODELS=("Native","Extend")
def basis(t):
    x,y=((t-[512,288])/256.).T
    return np.stack([np.c_[np.ones(len(x)),np.zeros(len(x)),x,-y],np.c_[np.zeros(len(x)),np.ones(len(x)),y,x]],axis=1)
def fit(a,flow):
    blocks=[];diff=[]
    for i in range(1,10):
        u,d,L,ok=X.camera(a,i)
        # Use potential training correspondences only, even if the held group is large.
        active=ok&a["eligible"][i]&flow["keep"][i]&a["fit"]
        k=np.flatnonzero(active)
        blocks.append(dict(x=basis(u[active]),idx=k,rate=i/15.));diff.append(flow["uv"][i,active]-u[active])
    ids=np.unique(np.concatenate([b["idx"] for b in blocks]))
    cells=len(np.unique(a["cell"][ids],axis=0))
    residual=np.concatenate(diff)
    params=dict(n=len(residual),unique=len(ids),cells=cells,active=int(len(ids)>=12 and cells>=4))
    def solve(v):
        U=np.concatenate([h["x"]*(h["rate"] if v else 1.) for h in blocks])
        wt=np.ones(len(U))
        for i in range(8):
            mat=(U*wt[:,None,None]).reshape(-1,4)
            p=np.linalg.lstsq(mat,(residual*wt[:,None]).ravel(),rcond=None)[0]
            err=np.linalg.norm(U@p-residual,axis=1)
            wt=np.sqrt(np.minimum(1.,3./np.maximum(err,1.e-8)))
        return p
    for name in ("static","speed"):
        p=solve(name=="speed") if params["active"] else np.zeros(4)
        assert np.isfinite(p).all()
        params[name]=p
    return params
def inspect(a,flow,p,q):
    result=[]
    for i in range(10,16):
        u,d,L,ok=X.camera(a,i);g=ok&a["eligible"][i]&~a["fit"];w=g&flow["keep"][i]
        actual=flow["uv"][i,w]-u[w];rate=i/15.;mat=basis(u[w])
        estimates=dict(raw=np.zeros(4),fixed=p["static"],trend=p["speed"]*rate,peer=q["speed"]*rate,reverse=-p["speed"]*rate)
        for label,h in estimates.items():
            dist=np.linalg.norm(actual-mat@h,axis=1)
            result.append(dict(frame=i+1,arm=label,valid=int(p["active"]),alternate=int(q["active"]),
                 available=int(g.sum()),matched=int(w.sum()),wins=int((dist<=3).sum()),
                 median=float(np.median(dist)) if len(dist) else -999.,mae=float(dist.mean()) if len(dist) else -999.,
                 total=float(dist.sum())))
    return result
def run(t):
    assert t.isalnum();base=B.ROOT/"extend1";prior=base/"epi1";X.read(prior,EP)
    dest=base/t;dest.mkdir(exist_ok=False)
    q=dict(pin=EP,tag=t,code=sha(Path(__file__).resolve()),producer=sha(Path(X.__file__).resolve()),fit="2-10",eval="11-16")
    assert X.read(prior,EP)["request"]["code"]["r45_motionerror.py"]==q["producer"]
    files=[dest/"request.json"];B.write(files[0],q);frames=[];params=[];summary=[]
    for n in B.SCANS:
        orig,_=T.base(n);new=base/"track"/f"scan{n}"
        X.read(new,S.PINS[str(n)])
        for name in B.ARMS[:2]:
            a=V.get(n,name)
            for model in MODELS:
                f=[X.extract((orig/f"viewcrafter-{name}-{s}.npz") if model=="Native" else (new/f"{name}-{s}.npz")) for s in B.SEEDS]
                coef=[fit(a,v) for v in f]
                for i,seed in enumerate(B.SEEDS):
                    p=coef[i]
                    key=dict(scan=n,direction=name,seed=seed,model=model)
                    params.append(dict(**key,**{k:(v.tolist() if type(v)==np.ndarray else v) for k,v in p.items()}))
                    for x in inspect(a,f[i],p,coef[1-i]):frames.append(dict(**key,**x))
    assert len(params)==16 and len(frames)==480
    for part in ("late","end"):
        for model in MODELS:
            for label in ("raw","fixed","trend","peer","reverse"):
                v=[x for x in frames if x["model"]==model and x["arm"]==label and (part=="late" or x["frame"]==16)]
                s=lambda k:sum(x[k] for x in v)
                med=[x["median"] for x in v if x["median"]>=0.]
                summary.append(dict(part=part,model=model,arm=label,valid=s("valid"),alt=s("alternate"),available=s("available"),
                  matched=s("matched"),close=s("wins"),frames=len(v),nonempty=len(med),median=float(np.median(med)),mean=s("total")/s("matched")))
    for key,rows in [("summary",summary),("coefficients",params),("frames",frames)]:
        p=dest/(key+".csv");V.table(p,rows);files.append(p)
    B.write(dest/"verified.json",dict(request=q,files={f.name:sha(f) for f in files}))
    print("FUTURE_BIAS",sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;p=argparse.ArgumentParser();p.add_argument("--tag",default="ahead1")
    run(p.parse_args().tag)
