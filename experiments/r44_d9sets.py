"""45D9. Locked set comparison only. No target-camera information passed to either selector."""
from . import r44_crossrecheck as A0,r44_crosswide as B0
from .r44_crosswide import Y,X,D,M,T,A,N,G,B,R,sh,rec,rk,L,DEV,np,torch,Path,cKDTree,gc,argparse,mean,V
STUDY=[(A0,"Recheck","f13read1","gateF13","332f11570d00ffcfa84665837a615fc9037ef6af49044ffc9b68172db86965de"),(B0,"Wide","f15read1","gateF15","90a72c725a6a0b5db141cbacd27ba3917c301f178ec623afd69c29e62fc17e48")]
def unpack(n,gt,v,st):
    e,k,t,h,pin=st
    d=Y.root(t)/k
    rec.match(d/"all/verified.json",e.SCORE)
    cert=rec.verify(d/"all")["request"];assert cert["arms"]["Long"]==e.ADD
    p=d/f"scan{n}"
    rec.match(p/"verified.json",cert["pins"][str(n)])
    r=rec.verify(p)["request"]
    assert r["scan"]==n and r["coverage"]==A0.COVER==B0.COVER
    tab=rk.arr(p/"Long/points.npz")
    z=e.root(h);rec.match(z/"all/verified.json",pin)
    h0=rec.verify(z/"all")["request"]["pins"][str(n)]
    q=z/f"scan{n}"
    rec.match(q/"verified.json",h0)
    cfg=rec.verify(q)["request"]
    assert cfg["direct"]==e.SCORE and cfg["added"]==e.ADD and cfg["records"][e.KEY]==cert["pins"][str(n)]
    arr=rk.arr(q/"masks.npz");assert set(arr)=={e.KEY,"Full","Mid","Low"}
    base=np.unpackbits(arr["Mid"],axis=1,count=len(gt))[0].astype(bool)
    own=np.unpackbits(arr[e.KEY],axis=1,count=len(gt))[1].astype(bool)
    out={}
    for name in ["fix","strong","exact","risk","riskInside","fixTask","strongTask","exactTask"]:
        x=tab["Union"+name]
        assert len(np.unique(x))==len(x) and np.all((x>=0)&(x<len(gt)))
        if not name.startswith("risk"):
            assert np.all(own[x])
            x=x[~base[x]]
        if name.endswith(("Task","Inside")):assert np.all(v[x]<24)
        out[name]=x
    for a,b in [("exact","fix"),("strong","fix"),("fixTask","fix"),("strongTask","strong"),("riskInside","risk")]:
        assert np.isin(out[a],out[b]).all(),(k,a,b)
    return out,{k:arr[k] for k in ("Full","Mid","Low")},X.rows(q/"cases.csv")
def run(n):
    gt,k,w,raw=Y.M.meters(n);grids=A.H.weights(gt,w)
    _,task=cKDTree(V.centres(n,"Long")[0]*1000.).query(gt,workers=2,distance_upper_bound=15.00000001)
    a,b=[unpack(n,gt,task,st) for st in STUDY]
    for key in a[1]:assert np.array_equal(a[1][key],b[1][key])
    scores=[];pairs=[];u=a[0];v=b[0]
    for name in u:
        both=np.intersect1d(u[name],v[name])
        pairs.append((name,both,np.setdiff1d(u[name],both),np.setdiff1d(v[name],both)))
    for rule,g in grids.items():
        sum0=lambda x:float(g[x].sum())
        for j in [-1]+list(range(24)):
            def take(x):return x if j<0 else x[task[x]==j]
            row=dict(scan=n,task=j,rule=rule)
            for name,both,s,t in pairs:
                for label,x in (("common",both),("Ronly",s),("Wonly",t)):
                    row[label+name]=sum0(take(x))
            for p,q,h in [(a,b,"R"),(b,a,"W")]:
                p0,q0=p[0],q[0]
                row[h+"conflict"]=sum0(take(np.intersect1d(p0["fix"],q0["risk"])))
                if j<0:
                    row[h+"net"]=sum0(p0["fix"])-sum0(p0["risk"])
                else:
                    f=sum0(take(p0["fixTask"]));r=sum0(take(p0["riskInside"]));s=sum0(take(p0["strongTask"]))
                    old=next(x for x in p[2] if int(x["task"])==j and x["rule"]==rule and x["peer"]=="Mid")
                    assert all(abs(float(old[k])-x)<1.e-6 for k,x in [("fix",f),("risk",r),("robust",s)])
                    row[h+"net"]=f-r
            f="fix" if j<0 else "fixTask";r="risk" if j<0 else "riskInside"
            row["union"]=sum(row[label+f]-row[label+r] for label in ["common","Ronly","Wonly"])
            row["overlap"]=row["common"+f]-row["common"+r]
            assert abs(row["Rnet"]+row["Wnet"]-row["union"]-row["overlap"])<1.e-6
            scores.append(row)
    assert len(scores)==150
    print("D9_SET",n,len(u["fix"]),len(v["fix"]),len(np.intersect1d(u["fix"],v["fix"])),flush=True)
    return scores
def main(t):
    d=A0.root(t)/"all";q=dict(tag=t,pins=[s[-1] for s in STUDY],codes={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,A0.__file__,B0.__file__)})
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",q);rows=[]
        for n in DEV:rows+=run(n);gc.collect()
        rec.table(d/"compare.csv",rows);rec.seal(d,q,[d/"request.json",d/"compare.csv"])
    rec.verify(d,q);print("D9_LOCK",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument("--tag",default="d9sets1")
    main(p.parse_args().tag)
