"""46S2: independent source depth scoring after all amplitude maps are sealed."""
from . import r46_edgestep as S,r46_edgeread as M,r43_record as rec
from pathlib import Path
import torch,numpy as np,sys,os,time
A=S.A
def check(pin,n,g):
    d=S.folder(None,"lock");rec.match(d/"verified.json",pin)
    r=rec.verify(d)["request"];assert r==dict(pins=r["pins"],**S.static()) and set(map(int,r["pins"]))==set(A.DEV)
    a=S.folder(n);rec.match(a/"verified.json",r["pins"][str(n)])
    q,z,k,e,data=S.inputs(n,g)
    v=rec.verify(a,q)
    for i in range(3):
        with np.load(a/f"step-{i}.npz",allow_pickle=False) as b:
            assert S.proof(n,i,data[i],b["step"],b["geom"])==v["hashes"][i]
    return r,v,z,data
def run(pin,n,g):
    tic=time.monotonic();r,v,z,data=check(pin,n,g);d=S.folder(n,"score")
    rows=[];groups=[];paths=[];truths={}
    for i,camera in enumerate(A.L.VIEWS):
        ids,uv,dd,order=data[i]
        with np.load(S.folder(n)/f"step-{i}.npz",allow_pickle=False) as f:
            a=f["step"];b=f["geom"];valid=f["valid"]
        assert (a>=.25).all() and (a<=.75).all() and (a[~valid]==.5).all()
        t,h=M.referee(n,camera);truths[str(camera)]=h
        raw=z[i].reshape(-1)[ids].astype(float)*1.e3
        for rule,(ok,y) in M.truth(t,uv).items():
            x=raw-y
            ref=dict(scan=n,view=camera,mode="Plane",depth=rule,pool=len(x),valid=int(ok.sum()),base=float(np.minimum(abs(x[ok]),20.).sum()))
            for rate in S.RATES:
                j,arms=S.design(n,i,rate,data[i],a,b)
                m=ok[j];w=x[j][m]
                for k,delta in arms.items():
                    u=delta[m];assert np.isfinite(u).all()
                    rows.append(dict(**ref,rate=rate,method=k,sign=1,count=len(j),evaluated=len(w),**M.metric(w,u)))
                    if rate==20 and rule=="Smooth" and k in ("Adaptive","Half","Full","Geometry"):
                        for name,m0 in [("fallback",~valid[j]),("long",a[j]>.5),("short",a[j]<.5),("equal",valid[j]&(a[j]==.5))]:
                            use=m&m0
                            groups.append(dict(**ref,rate=rate,method=k,part=name,evaluated=int(use.sum()),**M.metric(x[j][use],delta[use])))
    assert len(rows)==162 and len(groups)==48
    req=dict(scan=n,lock=pin,receipt=r["pins"][str(n)],truth=truths,readout=rec.sha(Path(__file__)),views=list(A.L.VIEWS))
    for name,vals in [("metrics",rows),("groups",groups)]:
        f=d/(name+".csv");rec.table(f,vals);paths.append(f)
    rec.put(d/"request.json",req);paths.append(d/"request.json")
    rec.seal(d,req,paths,elapsed=time.monotonic()-tic);rec.verify(d,req)
    line=[]
    for method in S.METHODS:
        s=[e for e in rows if e["rate"]==20 and e["method"]==method and e["depth"]=="Smooth"]
        assert len(s)==3
        line.append(round(sum(x["dl"] for x in s)/sum(x["valid"] for x in s),6))
    print("S2_DELTA",n,*line,flush=True)
if __name__=="__main__":
    pin=sys.argv[1];assert __debug__ and len(pin)==64 and not os.environ["CUDA_VISIBLE_DEVICES"]
    torch.set_num_threads(2)
    for g,ns in A.GP.items():
        for n in ns:check(pin,n,g)
    for g,ns in A.GP.items():
        for n in ns:run(pin,n,g)
