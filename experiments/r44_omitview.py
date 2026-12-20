"""44G18. Exact full-view re-render and score after independent locks."""
from . import r44_omitsrc as O,r44_rowview as A
from .r44_omitsrc import D,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from statistics import mean
MODES=("Low","Geo","RawFit","Local","Shift","Shuffle","Mean")
def state(sc,h):
    d=P.root(sc,"omit1");rec.match(d/"verified.json",h);v=rec.verify(d,O.request(sc,"omit1"))
    f=rec.read(d/"fit.json")
    pin,meta,geo,draw=P.model(sc,D.KMODEL[sc+str(N)])
    assert pin==f["source"] and f["geometry"]==sh.geo_digest(geo)
    prior=P.root(sc,"common1");rec.match(prior/"verified.json",A.F.REF[sc+str(N)])
    q=rec.verify(prior)["request"];assert q["k"]==D.KMODEL[sc+str(N)]
    mu=D.D.X.color_prior(sc,pin);assert mu.tolist()==f["mu"]
    return pin,meta,geo,draw,mu,f["models"],P.record(sc,pin),H.U.table(prior/"sealed.csv")
def evaluate(X,p,arm,base):
    row=p["Geo" if arm=="RawFit" else arm]
    theta=1. if arm=="RawFit" else row["gamma"]
    w=np.array(row["weight"],dtype="f4")
    assert w.shape==(20 if arm=="Local" else 34,3) and 0<=theta<=1
    d=np.einsum("ij,jk->ik",X[:,:len(w)],w,optimize=False)
    return np.clip(base+np.float32(theta)*d,0.,1.)
def predict(s,j):
    pin,meta,geo,draw,mu,fit,cams,old=s;cam,hw=cams[j]
    h,w=hw;k,e=B.camera(cam,w,h);e=Q.invert_unit(e,meta["unit"])
    _,u=H.direct(geo,draw,k,e,h,w)
    v,z,l,a=D.options(u["rgb"],u["alpha"],mu)
    assert B.sha(a)==old[j]["Kalpha"] and int(old[j]["idx"])==cam["idx"]
    for key in ("Raw","Cond","Both","Mean"):
        assert B.sha(v[key])==old[j]["K"+key]
    x=v["Cond"];low=v["Both"][z];ids=np.arange(len(low))
    images={"Low":low,"Mean":v["Mean"][z]}
    sig=dict(index=j,idx=cam["idx"],mask=B.sha(z),n=int(z.sum()),base=B.sha(v["Both"]))
    if len(low):X=O.feat(x,z,low,mu,ids,k,e)
    for k in MODES:
        if k not in images:images[k]=evaluate(X,fit,k,low) if len(low) else low.copy()
        assert images[k].dtype==np.float32 and np.isfinite(images[k]).all()
        full=x.copy();full[z]=images[k]
        assert np.array_equal(full[~z],v["Both"][~z])
        sig[k]=B.sha(full)
    assert sig["Low"]==sig["base"] and sig["Mean"]==old[j]["KMean"]
    return sig,cam,x,z,images
def request(sc,h,t):
    return dict(scene=sc,inputs=N,pin=h,tag=t,policies=list(MODES),old=A.F.REF[sc+str(N)],
        code={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,D.__file__,O.__file__,P.__file__,H.__file__,B.__file__)})
def lock(sc,h,t):
    d=P.root(sc,t);cfg=request(sc,h,t)
    if not (d/"verified.json").exists():
        s=state(sc,h);rec.put(d/"request.json",cfg)
        rows=[predict(s,j)[0] for j in range(10)]
        rec.table(d/"sealed.csv",rows)
        rec.seal(d,cfg,[d/"request.json",d/"sealed.csv"])
    rec.verify(d,cfg);print("OMIT_VIEW",sc,N,rec.sha(d/"verified.json"),flush=True)
def collect(j,q,cam,x,z,images,gt):
    assert gt.dtype==np.uint8 and q["idx"]==cam["idx"]
    y=gt.astype("f4")/255.
    b=x.copy();b[z]=images["Low"];p=H.psnr(b,gt);rows=[]
    pairs=[]
    for axis in (0,1):
        old=z[:-1] if axis==0 else z[:,:-1];new=z[1:] if axis==0 else z[:,1:]
        pairs.append((old&new,old^new))
    for arm in MODES:
        im=x.copy();im[z]=images[arm];psnr=H.psnr(im,gt)
        err=im-y;totals=np.zeros(2,"f8");den=np.zeros(2,"i8")
        for a,group in enumerate(pairs):
            e=(np.diff(err,axis=a)**2).mean(2)
            for i,mask in enumerate(group):
                totals[i]+=np.sum(e,where=mask,dtype="f8");den[i]+=mask.sum()
        frac=totals/np.maximum(den,1);e0=err[z].astype("f8")
        pixel=float((e0**2).mean()) if e0.size else 0.
        rows.append(dict(index=j,idx=cam["idx"],arm=arm,psnr=psnr,ref=p,delta=psnr-p,n=int(z.sum()),
            mse=pixel,inside=float(frac[0]),edge=float(frac[1]),g1=int(den[0]),g2=int(den[1]),
            change=float(abs(im[z]-b[z]).mean()) if z.any() else 0.))
    return rows
def score(sc,h,t):
    p=P.root(sc,t);rec.match(p/"verified.json",h);src=rec.verify(p)["request"]["pin"]
    rec.verify(p,request(sc,src,t));old=H.U.table(p/"sealed.csv");s=state(sc,src)
    test=P.dest(sc)/"test";assert rec.verify(test)["request"]["lock"]==s[0]
    d=B.folder(sc,t);q=dict(scene=sc,inputs=N,seal=h,train=src,gt=rec.sha(test/"verified.json"),code=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",q);data=[];summary=[]
        for j in range(10):
            r,cam,x,z,images=predict(s,j)
            assert old[j]=={k:str(v) for k,v in r.items()}
            gt=B.imgread(test/cam["name"])
            data+=collect(j,r,cam,x,z,images,gt)
            del x,z,images,gt;gc.collect()
        for arm in MODES:
            v=[r for r in data if r["arm"]==arm];assert len(v)==10
            summary.append(dict(arm=arm,**{k:mean(z[k] for z in v) for k in ("psnr","ref","delta","mse","inside","edge","change")},
                wins=sum(z["delta"]>0. for z in v),minimum=min(z["delta"] for z in v),maximum=max(z["delta"] for z in v),
                first=mean(z["delta"] for z in v[:5]),last=mean(z["delta"] for z in v[5:])))
        rec.table(d/"views.csv",data);rec.table(d/"summary.csv",summary)
        rec.seal(d,q,[d/f for f in ("request.json","views.csv","summary.csv")])
    rec.verify(d,q);print("OMIT_SCORE",sc,N,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    p.add_argument("--tag",default="omitview1");p.add_argument("--score",action="store_true")
    a=p.parse_args();assert __debug__;T.setup();cv2.setNumThreads(1)
    with torch.no_grad():
        for sc,h in zip(SCENES,[a.bonsai,a.garden]):
            (score if a.score else lock)(sc,h,a.tag);gc.collect();torch.cuda.empty_cache()
