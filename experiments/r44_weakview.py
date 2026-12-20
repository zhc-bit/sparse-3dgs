"""44G17. Predict all 10 original cameras before scoring the sealed weak-pixel methods."""
from . import r44_weakfit as W, r44_rowview as A
from .r44_rowview import F,R,U,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp,C,D,mean,cv2
MODE=("Raw","Cond","Both")
PINS={"bonsai3":"d6c5acdbb14ecb49585aa8382be0a167473334384c6cb1dddbcb1e9cc78ba686","garden3":"aad1b71e93ecbf574fd556b9b4ddd701373b5a2a1d7e039db20b0a5044dbddb6","bonsai5":"55d15dbb403cc9def70b1799765331de4e648b8c374f0183ef2ca97ba4fbfea0","garden5":"a9738bd97af534515cc3282bd7113a813eac392c35c19cf66c24e1ea280ea1f7"}
def load(sc,h):
    assert h==PINS[sc+str(N)]
    k=U.dest(sc,"weak1","K")
    rec.match(k/"verified.json",h);cfg=rec.verify(k);q=cfg["request"]
    stock=W.PINS[sc+str(N)];src,_=W.F.ticket(sc,"K","weak1",stock)
    assert q==W.request(sc,"weak1",stock,src) and q["source"]["model"]==D.KMODEL[sc+str(N)]
    pin,meta,geo,draw=P.model(sc,q["source"]["model"])
    assert pin==q["source"]["pin"] and sh.geo_digest(geo)==cfg["geometry"]
    xyz=geo["xyz"]
    readers=dict(Prior=draw)
    for arm in W.ARMS:
        readers[arm]=C.runner(C.load(),xyz,C.stream(k/(arm+".bin"),len(xyz),cfg["geometry"]))
    d=P.root(sc,"common1");prior=F.REF[sc+str(N)];rec.match(d/"verified.json",prior)
    v=rec.verify(d)
    assert v["request"]["k"]==q["source"]["model"]
    return geo,meta,readers,P.record(sc,pin),H.U.table(d/"sealed.csv"),D.D.X.color_prior(sc,pin)
def render(j,state):
    geo,meta,readers,cams,cert,mu=state;cam,hw=cams[j]
    h,w=hw;k,e=B.camera(cam,w,h);mat=Q.invert_unit(e,meta["unit"])
    q=dict(index=j,idx=cam["idx"]);images={}
    assert cam["idx"]==int(cert[j]["idx"])
    for arm,f in readers.items():
        _,u=H.direct(geo,f,k,mat,h,w)
        photos,z,low,alpha=D.options(u["rgb"],u["alpha"],mu)
        assert B.sha(alpha)==cert[j]["Kalpha"]
        if arm=="Prior":
            assert all(B.sha(photos[m])==cert[j]["K"+m] for m in MODE)
            zz=z;ll=low;q["alpha"]=B.sha(alpha)
        else:assert np.array_equal(z,zz) and np.array_equal(low,ll)
        for m in MODE:
            q[arm+m]=B.sha(photos[m]);images[arm,m]=photos[m]
    a=zz.astype("u1");kernel=np.ones((3,3),"u1")
    edge=cv2.dilate(a,kernel)!=cv2.erode(a,kernel)
    return cam,q,images,dict(zero=zz,weak=ll,strong=~(zz|ll),border=edge)
def request(sc,h,t):
    return dict(scene=sc,inputs=N,tag=t,pin=h,original=F.REF[sc+str(N)],
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,W.__file__,F.__file__,D.__file__,R.__file__,H.__file__)})
def lock(sc,h,t):
    d=P.root(sc,t);q=request(sc,h,t)
    if not (d/"verified.json").exists():
        state=load(sc,h);rec.put(d/"request.json",q)
        proofs=[render(j,state)[1] for j in range(10)]
        rec.table(d/"sealed.csv",proofs)
        rec.seal(d,q,[d/"request.json",d/"sealed.csv"])
    rec.verify(d,q);print("WEAK_VIEW",sc,N,rec.sha(d/"verified.json"),flush=True)

def compare(j,cam,images,masks,gt):
    rows=[]
    assert gt.dtype==np.uint8
    truth=gt.astype("f8")/255.
    def measure(x):
        diff=x.astype("f8")-truth
        mse=(diff*diff).mean(-1)
        return H.psnr(x,gt),mse
    for mode in MODE:
        a=images["Base",mode];r,old=measure(a)
        for arm in ("Prior","Base","Linear","Squared"):
            im=images[arm,mode];p,e=measure(im)
            d=e-old
            row=dict(index=j,idx=cam["idx"],arm=arm,mode=mode,psnr=p,prior=r,dp=p-r,worst=float(abs(im-a).max()),
                     mse=float(e.mean()),dm=float(d.mean()),wins=int(p>r))
            assert abs(10.**(-p/10.)-e.mean())<1.e-10
            for key,w in masks.items():
                row[key+"_n"]=int(w.sum())
                row[key+"_mse"]=float(e[w].sum()/e.size)
                row[key+"_diff"]=float(d[w].sum()/e.size)
                row[key+"_bias"]=float((im[w]-truth[w]).mean()) if w.any() else 0.
            assert abs(sum(row[k+"_diff"] for k in ("zero","weak","strong"))-row["dm"])<1.e-11
            if mode!="Both":assert row["zero_diff"]==0.
            if arm=="Prior":assert abs(p-r)<.002 and row["worst"]<.001
            rows.append(row)
    return rows
def score(sc,h,t):
    src=P.root(sc,t);rec.match(src/"verified.json",h)
    pin=rec.verify(src)["request"]["pin"];rec.verify(src,request(sc,pin,t))
    state=load(sc,pin);proofs=H.U.table(src/"sealed.csv")
    test=P.dest(sc)/"test";assert rec.verify(test)["request"]["lock"]==state[1]["lock"]
    q=dict(scene=sc,inputs=N,seal=h,pin=pin,implementation=rec.sha(Path(__file__)),gt=rec.sha(test/"verified.json"))
    out=B.folder(sc,t)
    if not (out/"verified.json").exists():
        rec.put(out/"request.json",q);rows=[];summary=[]
        for j in range(10):
            cam,proof,images,masks=render(j,state)
            assert {k:str(v) for k,v in proof.items()}==proofs[j]
            gt=B.imgread(test/cam["name"]);rows+=compare(j,cam,images,masks,gt)
            del gt,masks,images;gc.collect()

        assert len(rows)==120
        for arm in ("Prior","Base","Linear","Squared"):
            for mode in MODE:
                lines=[r for r in rows if r["arm"]==arm and r["mode"]==mode]
                assert len(lines)==10
                summary.append(dict(arm=arm,mode=mode,count=len(lines),
                      **{k:mean(v[k] for v in lines) for k in lines[0] if k not in ("index","idx","mode","arm","wins","worst")},
                      wins=sum(z["wins"] for z in lines),minimum=min(z["dp"] for z in lines),maximum=max(z["dp"] for z in lines),
                      max_drift=max(abs(z["dp"]) for z in lines),max_rgb=max(z["worst"] for z in lines)))
        for k,items in [("views",rows),("summary",summary)]:rec.table(out/(k+".csv"),items)
        rec.seal(out,q,[out/f for f in ("request.json","views.csv","summary.csv")])
    v=rec.verify(out,q);print("WEAK_SCORE",sc,N,rec.sha(out/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;T.setup()
    p=argparse.ArgumentParser();p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    p.add_argument("--tag",default="weakview1");p.add_argument("--score",action="store_true")
    a=p.parse_args()
    with torch.no_grad():
        for sc,h in zip(SCENES,[a.bonsai,a.garden]):
            (score if a.score else lock)(sc,h,a.tag);gc.collect();torch.cuda.empty_cache()
