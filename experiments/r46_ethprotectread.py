"""46V5 post-lock readout, all source pixels with finite reference, no fitting."""
from pathlib import Path
import numpy as np,cv2,sys,os,time,math
from . import r46_ethinput as I,r46_ethcam as C,r43_record as rec
HW=(504,672)
BRANCH=("C1","M1","Frame","Balance","Slow","Protect","Same","Rotate")
STAGES=("da3","center","move","refined","median")
S=I.src
def pinned(d,h):
    assert len(h)==64
    rec.match(d/"verified.json",h)
    q=rec.verify(d)
    assert rec.read(d/"request.json")==q["request"]
    return q
def metric_depth(scene,name,raw):
    b=I.extract(scene,"depth","ground_truth_depth/dslr_images/"+name,allowed=("depth",))
    z=np.frombuffer(b,"<f4").reshape(raw["h"],raw["w"])
    assert not np.isnan(z).any() and np.all(z>0.)
    return z,I.T.D(b)
def sample(z,x,y,r,minn,mask):
    # No padded reference measurements and no extrapolation past valid sensor coordinates.
    h,w=z.shape
    a=np.rint(x).astype(np.int32);b=np.rint(y).astype(np.int32)
    ok=mask&(a>=r)&(a<w-r)&(b>=r)&(b<h-r)
    u=a[ok];v=b[ok]
    t=np.stack([z[v+i,u+j] for j in range(-r,r+1) for i in range(-r,r+1)],-1)
    counts=np.isfinite(t).sum(-1);t.sort(-1)
    mid=t[np.arange(len(t)),counts//2]
    out=np.full(x.shape,np.inf,np.float32);out[ok]=np.where(counts>=minn,mid,np.inf)
    return out
def support(src,poses,E,K,raw,ref):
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
    groups={"multi":seen>=2,"single":seen==1,"blocked":(inside>0)&(blocked==inside),"outside":inside==0}
    groups["unknown"]=(inside>0)&(seen==0)&(inside!=blocked)
    assert (sum(m.astype(int) for m in groups.values())==1).all()
    for k,t in groups.items():
        f=np.zeros(HW,bool);f[y,x]=t
        yield k,f
def ratio(a,b):return float(a)/float(b) if b else None
def error(z,gt,valid,common):
    n=int(valid.sum());a=z[valid];g=gt[valid]
    ok=np.isfinite(a)&(a>0);m=int(ok.sum());d=np.abs(a[ok]-g[ok])
    rec0=dict(n=n,positive=m,coverage=ratio(m,n),missing=n-m)
    for t in (2,5,10,20):
        h=int((d<=t*.01).sum());rec0["hit"+str(t)]=h;rec0["rate"+str(t)]=ratio(h,n)
    p=valid&common
    e=abs(z[p]-gt[p]);c=int(p.sum())
    rec0.update(mae=float(d.mean()) if m else None,med=float(np.median(d)) if m else None,
        rel=float((d/g[ok]).mean()) if m else None,common=c,cmae=float(e.mean()) if c else None,
        cmed=float(np.median(e)) if c else None,crel=float((e/gt[p]).mean()) if c else None)
    return rec0
def score(scene,pin):
    cv2.setNumThreads(1);start=time.monotonic()
    d=I.here(scene);root=rec.checked(rec.base(46)/"results/46V5-protect/g1"/scene)
    v2=rec.checked(rec.base(46)/"results/46V2-factor/v1"/scene)
    v4=rec.checked(rec.base(46)/"results/46V4-gate/g1"/scene)
    def branch(v):return (v2 if v in ("C1","M1") else v4 if v=="Frame" else root)/v
    h=pinned(root/"lock",pin)["request"]
    assert h["scene"]==scene and set(h["pins"])==set(BRANCH)
    assert h["base"]=="a8494560df85fb45b92807a35fa186b3b809e94200c89ecf766ec4ecd4fdaa84"
    assert h["v4"]=="89da6127f924cf9a463b43272d31297a9817d746ecc1fb0878ad5964b0611c64"
    assert pinned(v4/"lock",h["v4"])["request"]["pins"]["Frame"]==h["pins"]["Frame"]
    old=pinned(v2/"lock",h["base"])["request"]
    pre=pinned(root/"map",h["gate"])["request"]
    assert all(h["pins"][a]==old["pins"][a] for a in ("C1","M1"))
    assert h["front"]==old["front"]==pre["front"] and h["input"]==old["input"]==pre["src"]
    q=pinned(d,h["input"])["request"]
    raw=q["raw"];cam=q["camera"];choice=q["choice"]
    poses=C.poses(d/"undistorted_images.txt",cam);K=C.matrix(cam,672,504)
    names=h["views"];assert names==choice["source"]+[x[1] for x in choice["held"]]
    meta={};stages={};scale={}
    for v in BRANCH:
        a=meta[v]=pinned(branch(v),h["pins"][v])
        if v not in ("C1","M1","Frame"):assert a["request"]["gate"]==h["gate"]
        assert a["request"]["apply"] and a["request"]["front"]==h["front"]
        u=scale[v]=a["request"]["profile"]["unit"]
        assert u==(1. if v=="meter" else choice["unit"]) and a["request"]["input"]==h["input"]
        assert a["request"]["variant"]==v and [x["name"] for x in a["views"]]==names
        with np.load(branch(v)/"stages.npz",allow_pickle=False) as z:
            stages[v]={s:z[s].astype("f8")/u for s in STAGES[:-1]}
    req=dict(scene=scene,lock=pin,source=h["input"],methods=list(STAGES),gt=I.PINS[scene],
        splits=[.02,.05,.1,.2],windows=[[1,1],[2,3]],visibility=[.02,.005],
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,I.__file__,C.__file__)})
    out=rec.checked(root/"score")
    rec.put(out/"request.json",req)
    # The first ground-truth read happens after all prediction checks above.
    px,py,border=C.mapgrid(cam,raw,672,504)
    prior=[];ph=[];report=[];audit=[];domains=[];paired=[]
    for j,name in enumerate(names):
        E=poses[name]
        dep,h0=metric_depth(scene,name,raw)
        if j<3:prior.append(dep)
        ref,h1=I.rgb(scene,"undistorted",name,(cam["h"],cam["w"]))
        rgb=cv2.resize(ref,(672,504),interpolation=cv2.INTER_AREA)[:,:,::-1].astype(float)/255.
        del ref
        frac=float(choice["held"][j-3][0]) if j>=3 else 1.
        row=dict(scene=scene,index=j,name=name,kind="source" if j<3 else ("near" if frac>=.5 else "far"),overlap=frac)
        vals={};extra={}
        for v in BRANCH:
            u=scale[v];r=meta[v]["views"][j]
            with np.load(branch(v)/r["file"],allow_pickle=False) as data:
                np.testing.assert_allclose(K,data["K"],rtol=0,atol=.0005)
                np.testing.assert_allclose(C.norm(E,dict(choice,unit=u)),data["E"],rtol=0,atol=1.e-7)
                z=data["z"].astype("f8")/u
                pred=data["rgb"].astype("f8").clip(0.,1.)
                alpha=data["alpha"].astype("f8")
            if j<3:
                for s in STAGES[:-1]:vals[v,s]=stages[v][s][j]
            vals[v,"median"]=z
            sq=((pred-rgb)**2).mean(-1);mse=float(sq.mean())
            assert 0.<mse<1 and np.isfinite(z).all() and z.min()>=0.
            extra[v]=(sq,alpha)
            ph.append(dict(**row,variant=v,psnr=-10.*math.log10(mse),mse=mse,border=int(border.sum()),
                meanAlpha=float(alpha.mean()),solid=float((alpha>=.5).mean()),weak=float((alpha<.1).mean())))
        common=np.logical_and.reduce([np.isfinite(t)&(t>0.) for t in vals.values()])
        for radius,need in ((1,1),(2,3)):
            gt=sample(dep,px,py,radius,need,border).astype("f8");mask=np.isfinite(gt)
            entry=dict(**row,window=2*radius+1)
            audit.append(dict(**entry,rawValid=int(np.isfinite(dep).sum()),rawsha=h0,rectsha=h1,
                pixels=gt.size,inframe=int(border.sum()),valid=int(mask.sum()),common=int((mask&common).sum())))
            for (v,s),a in vals.items():
                report.append(dict(**entry,variant=v,stage=s,**error(a,gt,mask,common)))
            if radius==1 and j<3:
                for v in BRANCH:
                    da=vals[v,"da3"];before=da
                    for s in STAGES[1:]:
                        now=vals[v,s]
                        ia=(before>0)&(abs(before-gt)<=.05)
                        ib=(now>0)&(abs(now-gt)<=.05)
                        pair=mask&(before>0)&(now>0)
                        l=abs(before[pair]-gt[pair]);r=abs(now[pair]-gt[pair])
                        paired.append(dict(**entry,variant=v,after=s,count=int(pair.sum()),wins=int((l>r).sum()),
                            loss=int((l<r).sum()),dabs=float((r-l).sum()),gain5=int((mask&~ia&ib).sum()),loss5=int((mask&ia&~ib).sum())))
                        before=now
            if radius==1 and j>=3:
                for group,m in support(prior,[poses[n] for n in names[:3]],E,K,raw,gt):
                    for v in BRANCH:
                        sq,alpha=extra[v];n=int(m.sum())
                        domains.append(dict(**entry,variant=v,group=group,sse=float(sq[m].sum()),alpha=ratio(alpha[m].sum(),n),
                            **error(vals[v,"median"],gt,m,common)))
        print("ETH_READ",j,name,row["kind"],round(time.monotonic()-start,2),flush=True)
    files=[out/"request.json"]
    for key,tab in [("depth",report),("camera",ph),("audit",audit),("domain",domains),("steps",paired)]:
        t=out/(key+".csv");rec.table(t,tab);files.append(t)
    assert len(report)==2*len(BRANCH)*(len(names)+12) and len(ph)==len(BRANCH)*len(names) and len(domains)==5*len(BRANCH)*(len(names)-3)
    rec.seal(out,req,files,seconds=time.monotonic()-start);rec.verify(out,req)
    print("V5_SCORE",scene,S(out),len(report),len(ph),len(domains),flush=True)
if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3
    score(*sys.argv[1:])
