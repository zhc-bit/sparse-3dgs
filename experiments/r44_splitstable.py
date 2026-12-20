"""44G19. Decompose the very same fixed residual into mean, luminance, centered and shuffled terms."""
from scipy.ndimage import distance_transform_edt
from . import r44_omitview as A
from .r44_omitview import D,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,mean
PINS={"bonsai3":"b2072140c847ef727617c4c39f4ca57e2a0f41fc222a49f5206f7aa2d473fb69","garden3":"49f7a74aa9be0c1480565fb5b4e1152289789c1e81b86694be7933a03ca29233","bonsai5":"0a9b70c787f657c5d851ef5144e1cbfd9d80178c8d699cb0d62085a46ad283e6","garden5":"fe26a5a26236edff55815035a0f6e2a47d6dffd0e1e1df90aea3528430c913e6"}
MODES=("Low","RawFit","DC","Gray","Centered","ShuffleImage","ShuffleDelta","TaperDC","TaperAll")
SEED=441901
def state(sc,h):
    key=sc+str(N);assert PINS[key]==h
    p=P.root(sc,"omitview1");rec.match(p/"verified.json",h);train=rec.verify(p)["request"]["pin"]
    rec.verify(p,A.request(sc,train,"omitview1"))
    return A.state(sc,train),H.U.table(p/"sealed.csv")
def predict(s,j):
    st,ref=s;q,cam,x,z,images=A.predict(st,j)
    assert {k:str(v) for k,v in q.items()}==ref[j]
    base=images["Low"];full=images["RawFit"];d=full.astype("f8")-base
    assert len(d)>0 and z.any() and (~z).any()
    mu=d.mean(0);color=np.repeat(mu[None,:],len(d),axis=0)
    gray=mu.mean();rest=d-mu
    assert abs(rest.mean(0)).max()<1.e-10
    seed=SEED+N*1000+int(cam["idx"])
    idx=np.random.default_rng(seed).permutation(len(d))
    distance=distance_transform_edt(z)[z]
    sq=np.rint(distance**2).astype("i8");assert abs(distance**2-sq).max()<1.e-6
    distance=np.sqrt(sq.astype("f8"))
    other=cv2.distanceTransform(z.astype("u1"),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[z]
    assert abs(np.minimum(distance,32.)-np.minimum(other,32.)).max()<1.e-4
    w=np.minimum(distance[:,None].astype("f8")/32.,1.)
    fill=lambda inc:np.ascontiguousarray(np.clip(base+inc,0.,1.),dtype="f4")
    out=dict(Low=base,RawFit=full,DC=fill(color),Gray=fill(gray),Centered=fill(rest),
        ShuffleImage=full[idx],ShuffleDelta=fill(mu+rest[idx]),TaperDC=fill(w*color),TaperAll=fill(w*d))
    assert tuple(out)==MODES
    sig=dict(idx=cam["idx"],count=len(d),mask=B.sha(z),base=q["base"],rr=mu[0],gg=mu[1],bb=mu[2],
        dc=float(np.mean(mu**2)),local=float(np.mean(rest**2)),energy=float(np.mean(d**2)),taper=float(w.mean()))
    assert abs(sig["dc"]+sig["local"]-sig["energy"])<1.e-10
    for k,y in out.items():
        whole=x.copy();whole[z]=y
        assert np.array_equal(whole[~z],x[~z]) and np.isfinite(y).all()
        sig[k]=B.sha(whole)
    assert sig["Low"]==q["Low"] and sig["RawFit"]==q["RawFit"]
    return sig,cam,x,z,out
def request(sc,h,t):
    return dict(scene=sc,inputs=N,tag=t,pin=h,code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,A.__file__)},
      taper=32,seed=SEED,modes=list(MODES))
def lock(sc,h,t):
    d=P.root(sc,t);cfg=request(sc,h,t)
    if not (d/"verified.json").exists():
        s=state(sc,h);rec.put(d/"request.json",cfg)
        rows=[predict(s,j)[0] for j in range(10)]
        original=P.root(sc,"splitdc1")
        pri={"bonsai3":"e37707eab53f06e8dd0058afdd5137fa766aa646ecc949660bf5ecdaaa0d20cd","garden3":"97d25ab3875316a03624e1c7957cad4ee7f89f8a24ebe38a791ed87cbaee5671","bonsai5":"a00eb673d78e02f7e3d9ffa85de9a572f6f87effc8b8c5c756859e620e7d218c","garden5":"7391ec8419ab62ff1ca24122f33a2ff821c8e2f18aeffd30d1db8b5e95171332"}
        rec.match(original/"verified.json",pri[sc+str(N)])
        assert rec.verify(original)["request"]["pin"]==h
        first=H.U.table(original/"sealed.csv");assert len(first)==10
        for old,new in zip(first,rows):
            assert abs(float(old["taper"])-new["taper"])<1.e-6
            assert all(old[k]==str(v) for k,v in new.items() if k not in ("taper","TaperAll","TaperDC"))
        rec.table(d/"sealed.csv",rows)
        rec.seal(d,cfg,[d/"request.json",d/"sealed.csv"])
    rec.verify(d,cfg);print("DCSPLIT_VIEW",sc,N,rec.sha(d/"verified.json"),flush=True)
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
    test=P.dest(sc)/"test";assert rec.verify(test)["request"]["lock"]==s[0][0]
    d=B.folder(sc,t);q=dict(scene=sc,inputs=N,seal=h,train=src,gt=rec.sha(test/"verified.json"),code=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",q);data=[];summary=[]
        for j in range(10):
            r,cam,x,z,images=predict(s,j)
            assert old[j]=={k:str(v) for k,v in r.items()},(sc,j,[k for k,v in r.items() if old[j][k]!=str(v)])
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
    rec.verify(d,q);print("DCSPLIT_SCORE",sc,N,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    p.add_argument("--tag",default="splitdc2");p.add_argument("--score",action="store_true")
    a=p.parse_args();assert __debug__;T.setup();cv2.setNumThreads(1)
    with torch.no_grad():
        for sc,h in zip(SCENES,[a.bonsai,a.garden]):
            (score if a.score else lock)(sc,h,a.tag);gc.collect();torch.cuda.empty_cache()
