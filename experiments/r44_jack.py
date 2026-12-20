"""44G20. Cross-image jackknife on the whole-void correction; fixed geometry; no target training."""
from scipy.ndimage import distance_transform_edt
from . import r44_splitstable as U,r44_omitsrc as O,r44_omitview as A
from .r44_omitsrc import D,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from statistics import mean
PINS={"bonsai3":"caadc79be445cf2486a447fed296591e8fb22089da3358bb55a605564721c8a6","garden3":"604eede2e32574fce070af39fe571436652d8f3ac7b714b90eb17f7d44cea86d","bonsai5":"8d03bebdad7fcb360f030cd1869554887b597cd5c52b6f6e2929ad4714149f9d","garden5":"8070f09923d97f6590873a94290aac96084d5894b9c437d2d1a32c00bb832ab1"}
MODES=("Low","TaperDC","Jack","Half","Gray","Shift","Shuffle","Source")
def state(sc,h):
    assert h==PINS[sc+str(N)]
    d=P.root(sc,"splitdc2");rec.match(d/"verified.json",h)
    pin18=rec.verify(d)["request"]["pin"];rec.verify(d,U.request(sc,pin18,"splitdc2"))
    orig=A.state(sc,rec.verify(P.root(sc,"omitview1"))["request"]["pin"])
    pin,meta,geo,draw,mu,fit,cams,old=orig
    p=P.root(sc,"omitview1");rec.match(p/"verified.json",pin18)
    mask=H.U.table(P.root(sc,"omit1")/"masks.csv")
    (K,E,images,_),sig=Q.read(sc,pin);assert sig==meta
    scale=2 if sc in B.data.INDOOR else 4
    rows=[]
    for j,y in enumerate(images):
        h0,w=[int(math.ceil(v/scale)) for v in y.shape[:2]]
        k=Q.cal.resize(K[j],y.shape[:2],(h0,w))
        im=cv2.resize(y.astype("f4")/255.,(w,h0),interpolation=cv2.INTER_AREA)
        z,alpha=O.omitted(j,geo,draw,k,E[j],h0,w)
        assert mask[j]["alpha"]==alpha and mask[j]["zero"]==B.sha(z) and mask[j]["image"]==B.sha(im)
        rows.append(O.sample(j,im,z,mu,k,E[j]))
    assert len(rows)==N and all(len(r[0])>0 for r in rows)
    w,g,_=O.learn(rows,"Geo");assert w.tolist()==fit["Geo"]["weight"] and g==fit["Geo"]["gamma"]
    sub=np.stack([O.learn(rows[:k]+rows[k+1:],"Geo")[0] for k in range(N)])
    avg=np.mean([r[1].astype("f8").mean(0) for r in rows],axis=0)
    return orig,sub,avg,H.U.table(d/"sealed.csv")
def predict(s,j):
    st,sub,avg,old=s
    q,cam,x,z,m=A.predict(st,j)
    base=m["Low"];assert q["Low"]==old[j]["Low"] and q["RawFit"]==old[j]["RawFit"]
    dc=(m["RawFit"].astype("f8")-base).mean(0)
    assert dc.tolist()==[float(old[j][key]) for key in ("rr","gg","bb")]
    h,w=z.shape;k,e=B.camera(cam,w,h);e=Q.invert_unit(e,st[1]["unit"])
    X=O.feat(x,z,base,st[4],np.arange(len(base)),k,e)
    def delta(w):
        r=np.einsum("ij,jk->ik",X,np.asarray(w,dtype="f4"),optimize=False)
        return (np.clip(base+r,0.,1.).astype("f8")-base).mean(0)
    loo=np.stack([delta(w) for w in sub])
    signal=float(dc@dc);risk=float(((loo-loo.mean(0))**2).sum()*(N-1)/N)
    gain=signal/(signal+risk) if signal+risk>0 else 0.
    sq=np.rint(distance_transform_edt(z)[z]**2).astype("i8");t=np.minimum(np.sqrt(sq.astype("f8"))[:,None]/32.,1.)
    fill=lambda v:np.ascontiguousarray(np.clip(base+t*v,0.,1.),dtype="f4")
    out=dict(Low=base,TaperDC=fill(dc),Jack=fill(dc*gain),Half=fill(dc*.5),Gray=fill(dc.mean()),
             Shift=fill(delta(st[5]["Shift"]["weight"])),Shuffle=fill(delta(st[5]["Shuffle"]["weight"])),Source=fill(avg))
    sig=dict(idx=cam["idx"],count=len(base),mask=B.sha(z),signal=signal,risk=risk,gain=gain,loo=B.sha(loo),
             r=float(avg[0]),g=float(avg[1]),b=float(avg[2]))
    assert tuple(out)==MODES
    for k,y in out.items():
        whole=x.copy();whole[z]=y
        assert np.array_equal(whole[~z],x[~z]) and np.isfinite(y).all()
        sig[k]=B.sha(whole)
    for k in ("mask","Low","TaperDC"):assert sig[k]==old[j][k]
    return sig,cam,x,z,out
def request(sc,h,t):
    return dict(scene=sc,inputs=N,tag=t,pin=h,code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,A.__file__,U.__file__,O.__file__)},
      taper=32,modes=list(MODES))
def lock(sc,h,t):
    d=P.root(sc,t);cfg=request(sc,h,t)
    if not (d/"verified.json").exists():
        s=state(sc,h);rec.put(d/"request.json",cfg)
        rows=[predict(s,j)[0] for j in range(10)]
        rec.table(d/"sealed.csv",rows)
        rec.seal(d,cfg,[d/"request.json",d/"sealed.csv"])
    rec.verify(d,cfg);print("JACK_VIEW",sc,N,rec.sha(d/"verified.json"),flush=True)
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
    rec.verify(d,q);print("JACK_SCORE",sc,N,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    p.add_argument("--tag",default="jack1");p.add_argument("--score",action="store_true")
    a=p.parse_args();assert __debug__;T.setup();cv2.setNumThreads(1)
    with torch.no_grad():
        for sc,h in zip(SCENES,[a.bonsai,a.garden]):
            (score if a.score else lock)(sc,h,a.tag);gc.collect();torch.cuda.empty_cache()
