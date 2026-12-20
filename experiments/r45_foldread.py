"""Physical-route evaluation after descriptor and content masks are fixed."""
from .r45_foldmatch import S,Z,T,V,B,np,cv2,sha,Path,json,csv,time,gc,argparse,ROOT,C,FOLD,ORDER,verified,incoming
from . import r45_foldmatch as M
CPIN="3717bb4be43ecf8081bc00de3e4cee94d97ff85bf445cfaf9cd5cd11f943699c"
GPIN="bad0a6f4ac15d054ba6079fd5fd587658c6afe227bc50a997abd2bcf0d702507"
def run(seed,pins):
    cv2.setNumThreads(1);Z.torch.set_num_threads(1)
    ref=ROOT/"content1";cm=verified(ref,CPIN)
    assert cm["request"]["code"]==sha(Path(C.__file__).resolve())
    geo=ROOT/"read1";gm=verified(geo,GPIN)
    assert gm["request"]["code"]==sha(Path(S.__file__).resolve())
    lookup={(int(r["scan"]),r["arm"],r["name"],int(r["frame"])):r for r in csv.DictReader((geo/"frames.csv").open())
          if r["method"]=="Raw" and r["rev"]=="0" and int(r["seed"])==seed and r["path"]=="Move" and r["name"] in ("Native","Extend")}
    assert len(lookup)==120
    req=dict(scan=list(B.SCANS),seed=seed,pins=pins,content=CPIN,geometry=GPIN,code=sha(Path(__file__).resolve()),match=sha(Path(M.__file__).resolve()))
    pose=[];photo=[];meta=[];poses=[];patches=[]
    for n,h in zip(B.SCANS,pins):
        d=FOLD/f"pairs/scan{n}-{seed}";m=verified(d,h);q=m["request"];T.base(n)
        assert q["code"]==req["match"] and q["base"]==S.PINS[n] and q["scan"]==n and q["seed"]==seed
        p,I=S.prove(n);chart=V.chart(n)
        for arm,row,pin in zip(B.ARMS[:2],csv.DictReader((d/"index.csv").open()),q["pins"]):
            a=V.get(n,arm)
            f,dt,pk=incoming(n,arm,seed,pin,a,I)
            assert row["arm"]==arm and row["video"]==Z.rgbhash(f) and row["pin"]==pin
            g,h,_,_=V.raw(n,arm,a,"Geometry",0,chart)
            assert h==I[arm,"Geometry",0]["sign"] and Z.rgbhash(g)==I[arm,"Geometry",0]["video"]
            with np.load(ref/f"{n}-{arm}-{seed}.npz") as z:
                ix=z["meta"];x={k:z[k].astype("f8") for k in ("Native","Extend","Plane")}
            x["Fold"]=C.crop(f,ix).astype("f8");y=C.crop(g,ix).astype("f8")
            assert not C.crop(a["src"],ix).any()
            meta.append(dict(scan=n,arm=arm,seed=seed,gen_sec=dt,peak=pk,patches=len(ix),match=float(row["seconds"])))
            for name in ("Native","Extend","Fold"):
                file=d/(arm+".npz") if name=="Fold" else p/f"{name}-{arm}-{seed}.npz"
                with np.load(file) as z:flow={k:z[k] for k in ("uv","keep")}
                for i in range(1,16):
                    r,e=S.analyze(a,i,flow,False)
                    assert r["frame"]==i+1
                    if name!="Fold":
                        old=lookup.pop((n,arm,name,i+1))
                        for k in ("fit","test","good","ceiling","track","inliers","ratio","cmd_err","holdmed"):
                            if k in r:assert np.isclose(float(old[k]),r[k],atol=1.e-6,equal_nan=True),(old,r)
                    pose.append(dict(scan=n,arm=arm,seed=seed,name=name,slot=ORDER.index(i)+1 if name=="Fold" else i+1,**r))
                    poses.append(e)
            scores={name:C.metric(pred,y) for name,pred in x.items()}
            for name,test in scores.items():
                test["beat"]=(test["mae"]<scores["Plane"]["mae"]).astype("f8")
                for i in range(1,16):
                    take=ix[:,0]==i;assert take.any()
                    photo.append(dict(scan=n,arm=arm,seed=seed,name=name,frame=i+1,patches=int(take.sum()),
                          **{k:float(u[take].mean()) for k,u in test.items()}))
                for j,item in enumerate(ix):
                    patches.append(dict(scan=n,arm=arm,seed=seed,name=name,frame=int(item[0])+1,anchor=int(item[1]),
                                        **{k:float(u[j]) for k,u in test.items()}))
        del chart;gc.collect()
    assert not lookup and len(pose)==180 and len(photo)==240 and len(patches)==4*1778
    d=FOLD/f"read-{seed}";d.mkdir(exist_ok=False)
    B.write(d/"request.json",req)
    for name,vals in (("geometry",pose),("frames",photo),("patches",patches),("timing",meta)):V.table(d/(name+".csv"),vals)
    with (d/"poses.npy").open("xb") as f:np.save(f,np.stack(poses))
    B.write(d/"verified.json",dict(request=req,files={p.name:sha(p) for p in d.iterdir()}))
    print("FOLD_SCORE",seed,sha(d/"verified.json"),flush=True)
    for stage,a,b in (("early",2,10),("late",11,16),("end",16,16)):
        for name in ("Native","Extend","Fold","Plane"):
            u=[r for r in pose if a<=r["frame"]<=b and r["name"]==name]
            c=[r for r in photo if a<=r["frame"]<=b and r["name"]==name]
            print("FOLD_RES",stage,name,len(c),sum(t["good"] for t in u),*(round(float(np.mean([z[k] for z in c])),5) for k in ("mae","ac","corr")),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("seed",type=int,choices=B.SEEDS);p.add_argument("pins",nargs=2)
    a=p.parse_args();assert __debug__;run(a.seed,a.pins)
