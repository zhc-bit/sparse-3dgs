"""46K3. Seal K, native replay and sparse operator replay before reading test targets."""
from . import r44_commonview as F,r44_rowtime as R
from .r44_commonview import U,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp,C,D,mean
import cv2
MODE=("Raw","Both")
def load(sc,h):
    k=U.dest(sc,"rowtime2","K")
    rec.match(k/"verified.json",h);cfg=rec.verify(k);q=cfg["request"]
    assert cfg["passed"] and q["scene"]==sc and q["inputs"]==N and q["compact"]==D.KMODEL[sc+str(N)]
    for f,r in q["codes"].items():rec.match(Path(__file__).resolve().parent/f,r)
    pin,meta,geo,draw=P.model(sc,q["compact"])
    assert pin==q["source"] and sh.geo_digest(geo)==cfg["geometry"]
    xyz=geo["xyz"]
    readers=dict(Prior=draw)
    for arm in ("Native","Rows"):
        readers[arm]=C.runner(C.load(),xyz,C.stream(k/(arm+".bin"),len(xyz),cfg["geometry"]))
    d=P.root(sc,"common1");prior=F.REF[sc+str(N)];rec.match(d/"verified.json",prior)
    v=rec.verify(d)
    assert v["request"]["k"]==q["compact"]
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
    return cam,q,images,dict(zero=zz,weak=ll,border=edge)
def request(sc,h,t):
    return dict(scene=sc,inputs=N,tag=t,pin=h,original=F.REF[sc+str(N)],
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,D.__file__,R.__file__,H.__file__)})
def lock(sc,h,t):
    d=P.root(sc,t);q=request(sc,h,t)
    if not (d/"verified.json").exists():
        state=load(sc,h);rec.put(d/"request.json",q)
        proofs=[render(j,state)[1] for j in range(10)]
        rec.table(d/"sealed.csv",proofs)
        rec.seal(d,q,[d/"request.json",d/"sealed.csv"])
    rec.verify(d,q);print("ROW_VIEW",sc,N,rec.sha(d/"verified.json"),flush=True)
def compare(j,cam,images,masks,gt):
    rows=[]
    for target,ref in (("Rows","Native"),("Native","Prior"),("Rows","Prior")):
        for mode in MODE:
            a,b=images[target,mode],images[ref,mode];d=np.abs(a.astype("f8")-b)*255.
            p=H.psnr(a,gt);r=H.psnr(b,gt)
            row=dict(index=j,idx=cam["idx"],target=target,ref=ref,mode=mode,psnr=p,reference=r,delta=p-r,
                    peak=float(d.max()),mae=float(d.mean()),over=int((d.max(2)>1.).sum()))
            for k,w in masks.items():
                x=d[w];row[k+"Count"]=int(w.sum());row[k+"MAE"]=float(x.mean()) if x.size else 0.
                row[k+"Peak"]=float(x.max()) if x.size else 0.
            rows.append(row)
    return rows
def score(sc,h,t):
    src=P.root(sc,t);rec.match(src/"verified.json",h)
    pin=rec.verify(src)["request"]["pin"];rec.verify(src,request(sc,pin,t))
    state=load(sc,pin);proofs=H.U.table(src/"sealed.csv")
    test=P.dest(sc)/"test";assert rec.verify(test)["request"]["lock"]==state[1]["lock"]
    q=dict(scene=sc,inputs=N,seal=h,pin=pin,gt=rec.sha(test/"verified.json"))
    out=B.folder(sc,t)
    if not (out/"verified.json").exists():
        rec.put(out/"request.json",q);rows=[];summary=[]
        for j in range(10):
            cam,proof,images,masks=render(j,state)
            assert {k:str(v) for k,v in proof.items()}==proofs[j]
            gt=B.imgread(test/cam["name"]);rows+=compare(j,cam,images,masks,gt)
            del gt,masks,images;gc.collect()
        for target,ref,mode in sorted(set((x["target"],x["ref"],x["mode"]) for x in rows)):
            v=[x for x in rows if (x["target"],x["ref"],x["mode"])==(target,ref,mode)]
            assert len(v)==10 and all(np.isfinite(x["delta"]) for x in v)
            summary.append(dict(target=target,ref=ref,mode=mode,mean=mean(x["delta"] for x in v),psnr=mean(x["psnr"] for x in v),
                reference=mean(x["reference"] for x in v),worst=max(abs(x["delta"]) for x in v),
                peak=max(x["peak"] for x in v),mae=mean(x["mae"] for x in v),over=sum(x["over"] for x in v),
                **{k:max(x[k] for x in v) for k in ("borderMAE","borderPeak","zeroMAE","weakMAE")}))
        for k,items in [("views",rows),("summary",summary)]:rec.table(out/(k+".csv"),items)
        ok=all(x["worst"]<.002 and x["borderMAE"]<.1 for x in summary if x["ref"]=="Native")
        rec.seal(out,q,[out/f for f in ("request.json","views.csv","summary.csv")],passed=bool(ok))
    v=rec.verify(out,q)
    print("ROW_TEST",sc,N,rec.sha(out/"verified.json"),v["passed"],flush=True)
if __name__=="__main__":
    assert __debug__;T.setup()
    p=argparse.ArgumentParser();p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    p.add_argument("--tag",default="rowview1");p.add_argument("--score",action="store_true")
    a=p.parse_args()
    with torch.no_grad():
        for sc,h in zip(SCENES,[a.bonsai,a.garden]):
            (score if a.score else lock)(sc,h,a.tag);gc.collect();torch.cuda.empty_cache()
