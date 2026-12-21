"""46V4b: post hoc attribution only. Compare source evidence to the per-ray truth and isolate actual single-view regions."""
import numpy as np,cv2,time,csv,sys
from pathlib import Path
from . import r46_ethselectread as R
from .r46_ethselectread import C,rec,I,HW,sample,pinned
BASE=rec.base(46)/"results"
ROOT=BASE/"46V4-gate/g1/pipes"
LOCK="89da6127f924cf9a463b43272d31297a9817d746ecc1fb0878ad5964b0611c64"
SCORE="4f55471584707712d0abeee0e171ab6096117c14a618d871383b6ed14b697a80"
ARMS=("C1","M1","Frame","Support","Uniform")
def where(a):
    return BASE/"46V2-factor/v1/pipes"/a if a in ("C1","M1") else ROOT/a
def rows(k):
    with (ROOT/"score"/(k+".csv")).open() as f:return list(csv.DictReader(f))
def support(src,poses,E,K,raw,ref,source):
    # Classify the reference point using the three source reference maps only. No predictions.
    h,w=HW
    y,x=np.nonzero(np.isfinite(ref));z=ref[y,x].astype(float)
    rays=np.column_stack([x,y,np.ones_like(x)])@np.linalg.inv(K).T
    xyz=(z[:,None]*rays-E[:3,3])@E[:3,:3]
    seen=np.zeros(len(y),np.int8);inside=seen.copy();blocked=seen.copy()
    for dep,B in zip(src,poses):
        s=xyz@B[:3,:3].T+B[:3,3]
        u,v=(s[:,:2]/np.maximum(1.e-8,s[:,2:])).T
        i=u*K[0,0]+K[0,2];j=v*K[1,1]+K[1,2]
        front=(s[:,2]>.01)&(i>=-.5)&(i<w-.5)&(j>=-.5)&(j<h-.5)
        px,py=C.distort(u,v,raw)
        inframe=front&(px>=0)&(py>=0)&(px<=raw["w"]-1)&(py<=raw["h"]-1)
        value=sample(dep,px,py,1,1,inframe)
        tol=np.maximum(.02,.005*s[:,2])
        inside+=inframe;seen+=inframe&(np.abs(s[:,2]-value)<=tol)
        blocked+=inframe&(value<s[:,2]-tol)
    if source:
        groups={"Mutual":seen>=1,"NoOther":inside==0,"AllNear":(inside>0)&(blocked==inside),"Unknown":(inside>0)&(seen==0)&(blocked<inside)}
    else:
        groups={"Multi":seen>=2,"Solo":(seen==1)&(inside==1),
                "Behind":(seen==1)&(inside>1)&(blocked==inside-1),
                "Other":(seen==1)&(inside>1)&(blocked<inside-1),
                "Blocked":(inside>0)&(blocked==inside),"Unknown":(inside>0)&(seen==0)&(inside>blocked),"Outside":inside==0}
    assert np.all(sum(g.astype(int) for g in groups.values())==1)
    for k,m in groups.items():
        v=np.zeros(HW,bool);v[y,x]=m;yield k,v
def diff(z,b,gt,loc):
    p=z[loc];q=b[loc];g=gt[loc]
    e=np.where(p>0.,abs(p-g),np.inf);f=np.where(q>0.,abs(q-g),np.inf)
    r=dict(n=int(len(e)),positive=int((p>0).sum()),cap=float(np.minimum(e,.2).sum()))
    for t in (2,5):
        a=e<=.01*t;m=f<=.01*t
        r["hit"+str(t)]=int(a.sum());r["win"+str(t)]=int((a&~m).sum());r["loss"+str(t)]=int((m&~a).sum())
        assert a.sum()-m.sum()==(a&~m).sum()-(m&~a).sum()
    return r
def main():
    assert __debug__;cv2.setNumThreads(1)
    tic=time.monotonic();h=pinned(ROOT/"lock",LOCK)["request"]
    u=pinned(ROOT/"score",SCORE)["request"];assert u["lock"]==LOCK
    d=I.here("pipes");q=pinned(d,h["input"])["request"]
    raw=q["raw"];cam=q["camera"];choice=q["choice"];names=h["views"];scale=choice["unit"]
    poses=C.poses(d/"undistorted_images.txt",cam);K=C.matrix(cam,672,504)
    px,py,border=C.mapgrid(cam,raw,672,504)
    pinned(ROOT/"map",h["gate"])
    with np.load(ROOT/"map/observed.npz",allow_pickle=False) as f:
        frame=f["frame"]>0;seen=f["seen"]>0
    meta={};stages={};keys=("move","refined")
    for a in ARMS:
        meta[a]=pinned(where(a),h["pins"][a])
        with np.load(where(a)/"stages.npz",allow_pickle=False) as f:
            stages[a]={k:f[k].astype("f8")/scale for k in keys}
    audit={int(x["index"]):x for x in rows("audit") if x["window"]=="3"}
    dep={(int(x["index"]),x["variant"],x["stage"]):x for x in rows("depth") if x["window"]=="3"}
    dom={(int(x["index"]),x["variant"],x["group"]):x for x in rows("domain")}
    old={"multi":("Multi",),"single":("Solo","Behind","Other"),"blocked":("Blocked",),"unknown":("Unknown",),"outside":("Outside",)}
    out=ROOT/"attribution1"
    req=dict(scene="pipes",lock=LOCK,score=SCORE,arm=list(ARMS),base="M1",code={Path(f).name:rec.sha(Path(f)) for f in (__file__,R.__file__,C.__file__,I.__file__)})
    rec.put(out/"request.json",req)
    def read(j):
        v,pin=R.metric_depth("pipes",names[j],raw)
        assert pin==audit[j]["rawsha"]
        return v
    refs=[read(j) for j in range(3)];report=[];cross=[]
    for j,name in enumerate(names):
        ids=[v for v in range(3) if j!=v]
        gt=sample(refs[j] if j<3 else read(j),px,py,1,1,border).astype("f8")
        labels=dict(support([refs[i] for i in ids],[poses[names[i]] for i in ids],poses[name],K,raw,gt,j<3))
        assert np.array_equal(sum(x.astype(int) for x in labels.values()),np.isfinite(gt))
        base=dict(index=j,name=name,kind=audit[j]["kind"])
        if j<3:
            for g,sel in labels.items():
                cross.append(dict(**base,group=g,n=int(sel.sum()),frame=int((sel&frame[j]).sum()),agree=int((sel&seen[j]).sum())))
        z={}
        for a in ARMS:
            v=meta[a]["views"][j];assert v["name"]==name
            with np.load(where(a)/v["file"],allow_pickle=False) as f:z[a,"median"]=f["z"].astype("f8")/scale
            if j<3:
                for k in keys:z[a,k]=stages[a][k][j]
        for (a,k),value in z.items():
            rr={g:diff(value,z["M1",k],gt,m) for g,m in labels.items()}
            report.extend(dict(**base,arm=a,stage=k,group=g,**t) for g,t in rr.items())
            for m in ("n","positive","hit2","hit5"):
                assert sum(t[m] for t in rr.values())==int(dep[j,a,k][m])
                if j>=3:
                    for x,labs in old.items():assert sum(rr[g][m] for g in labs)==int(dom[j,a,x][m])
        print("V4B_CAM",j,len(report),round(time.monotonic()-tic,3),flush=True)
    assert len(report)==565 and len(cross)==12
    rec.table(out/"counts.csv",report);rec.table(out/"source.csv",cross)
    rec.seal(out,req,[out/k for k in ("request.json","counts.csv","source.csv")],seconds=time.monotonic()-tic);rec.verify(out,req)
    print("V4B_OK",I.src(out),len(report),flush=True)
if __name__=="__main__":main()
