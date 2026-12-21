"""46V3 / 45G6. Validate both Matrix3D arms then compare true, exchanged and constant-depth projections."""
from pathlib import Path
from . import r46_ethread as R
from .r46_ethread import rec,C,I,HW
import numpy as np,cv2,hashlib,json,csv,time,sys,itertools
HOME=rec.checked(rec.base(45)/"results/45G6-eth/axis1")
ROOT=rec.checked(rec.base(46)/"results/46V3-eth/axis1")
SCORE="6e3a4cbeb7b764e6ae644610ce9cf6420f4ac6f94c6edcee2d12770ab2cb39ee"
SRC="bda985aa33350a67c45bd65e92d90e4c014123979429c4ba0dc70367aa3bed77"
UP="2948118abfe0afb9e91e26c1c5a5592e127aee2e01d312bf1d2f9cc3a03ee3f9"
ARMS=("Base","Flat","Metric","FixedBase","FixedFlat","FixedMetric")
PAIRS=[[3,4],[5,6],[7,8],[9,10],[11,12],[13,12]]
D=lambda b:hashlib.sha256(b).hexdigest()
def tag(x):return D(json.dumps([str(x.dtype),list(x.shape),D(np.ascontiguousarray(x).tobytes())],sort_keys=True).encode())
def table(p):
    with p.open() as h:return list(csv.DictReader(h))
def get(h):
    q=R.pinned(HOME/"lock",h)["request"]
    assert q["source"]==SRC and q["up"]==UP and q["steps"]==50 and q["cfg"]==1.5
    assert q["arms"]==list(ARMS) and q["pairs"]==PAIRS and q["seeds"]==[451101,451107] and q["enc"]==451099
    assert q["code"]["r45_ethgauge.py"]=="2d3158842da941e0ed05f48da63725f2498da4db88e3c4f6d57a456a73b87419"
    assert len(q["names"])==14 and len(set(q["names"]))==14
    book={}
    for g,pin in enumerate(q["pins"]):
        d=HOME/f"g{g}"
        expected={k:v for k,v in q.items() if k not in ("pins","encoded")}
        expected.update(slot=g)
        rec.match(d/"verified.json",pin)
        v=rec.verify(d,expected)
        assert v["encoder"]==q["encoded"] and rec.read(d/"request.json")==expected
        rows=table(d/"calls.csv");assert len(rows)==72
        for r in rows:
            a=r["arm"];j,seed,x=map(int,(r["pair"],r["seed"],r["swap"]))
            i=(j,seed,x,a);assert i not in book and j%2==g and r["folder"]==f"pair{j}-{seed}-{x}-{a}"
            assert [int(r["first"]),int(r["second"])]==PAIRS[j][::1-2*x]
            if a.startswith("Fixed"):assert float(r["D"])==q["fixed"]
            sub=d/r["folder"]
            controls=dict(request=expected,feature=q["encoded"],arm=a,seed=seed,swap=x,pair=j,D=float(r["D"]),condition=r["pin"])
            y=rec.verify(sub,controls)["result"]
            assert all(str(t)==r[k] for k,t in y.items())
            book[i]=(r,sub/"prediction.npz")
    assert len(book)==144
    for j,seed in itertools.product(range(6),q["seeds"]):
        rows=[book[j,seed,x,a][0] for x in [0,1] for a in ARMS]
        assert len({(x["rng"],x["finish"]) for x in rows})==1
        assert len({x["pin"] for x in rows})==12
        for arm in ARMS:assert book[j,seed,0,arm][0]["neutral"]==book[j,seed,1,arm][0]["neutral"]
    return q,book
def prediction(r,path):
    with np.load(path,allow_pickle=False) as z:
        rgb=z["rgb"];disp=z["disp"]
    assert tag(rgb)==r["rgb"] and tag(disp)==r["disp"]
    assert rgb.shape==(2,512,512,3) and disp.shape==(2,128,128) and rgb.dtype==disp.dtype==np.float32
    assert np.isfinite(rgb).all() and np.isfinite(disp).all() and 0<=rgb.min()<=rgb.max()<=1.
    for i in [0,1]:
        b=cv2.resize(rgb[i,64:448],(672,504),interpolation=cv2.INTER_LINEAR)
        p=cv2.resize(disp[i,16:112],(672,504),interpolation=cv2.INTER_LINEAR)
        z=np.divide(float(r["D"]),p.astype("f8"),out=np.zeros(HW,"f8"),where=p>0)
        assert np.isfinite(z).all() and z.min()>=0
        yield b,z
def count(z,gt,sq,domains,alpha=None):
    val=z>0;diff=np.where(val,np.abs(z-gt),np.inf)
    for k,m in domains.items():
        d=diff[m];n=len(d);has=int(np.isfinite(d).sum())
        row=dict(group=k,n=n,valid=has,miss=n-has,cap20=float(np.minimum(d,.2).sum()),
            cap100=float(np.minimum(d,1.).sum()),sse=float(sq[m].sum()) if sq is not None else None)
        for t in (2,5,10,20):row["hit"+str(t)]=int((d<=.01*t).sum())
        yield row
def summary(rows):
    out=[];data={}
    for r in rows:
        if not r["primary"]:continue
        data.setdefault((r["index"],r["arm"],r["match"],r["group"]),[]).append(r)
    for key,rr in sorted(data.items()):
        i,a,b,group=key
        assert len(rr)==(1 if a in ("Plane","K5") else 4)
        n=rr[0]["n"];assert all(x["n"]==n for x in rr)
        c=dict(index=i,arm=a,match=b,group=group,n=n,samples=len(rr))
        for m in ["hit2","hit5","hit10","hit20","valid","cap20","cap100"]:
            c[m]=sum(x[m] for x in rr)/(n*len(rr)) if n else None
        c["full"]=sum(x["psnr"] for x in rr)/len(rr) if a!="Plane" else None
        c["area"]=float(np.mean([-10.*np.log10(max(x["sse"]/n,1.e-30)) for x in rr])) if a!="Plane" and n else None
        out.append(c)
    assert len(out)==11*14*6
    return out
def run(pin):
    cv2.setNumThreads(1);tic=time.monotonic()
    q,book=get(pin)
    d=I.here("pipes");m=R.pinned(d,SRC)["request"];base=d.parent
    v=R.pinned(base/"unit",UP)
    s=R.pinned(base/"score",SCORE)
    assert s["request"]["source"]==SRC and s["request"]["code"]["r46_ethread.py"]==rec.sha(Path(R.__file__))
    assert v["request"]["input"]==SRC and q["names"]==[t["name"] for t in v["views"]]
    cam,raw=m["camera"],m["raw"];names=q["names"]
    E=C.poses(d/"undistorted_images.txt",cam)
    K=C.matrix(cam,672,504)
    px,py,border=C.mapgrid(cam,raw,672,504)
    req=dict(scene="pipes",lock=pin,ref=SCORE,scalar=q["fixed"],cap=[.2,1.],
        code={Path(f).name:rec.sha(Path(f)) for f in (__file__,R.__file__,C.__file__,I.__file__)})
    out=ROOT/"score";rec.put(out/"request.json",req)
    dom={(int(r["index"]),r["group"]):r for r in table(base/"score/domain.csv") if r["variant"]=="unit"}
    audit={int(r["index"]):r for r in table(base/"score/audit.csv") if r["window"]=="3"}
    priors=[R.metric_depth("pipes",name,raw)[0] for name in names[:3]]
    records=[];cost=[]
    for j,pair in enumerate(PAIRS):
        gt={};domains={};real={}
        for i in pair:
            name=names[i]
            depth,h0=R.metric_depth("pipes",name,raw)
            y,h1=I.rgb("pipes","undistorted",name,(cam["h"],cam["w"]))
            assert audit[i]["rawsha"]==h0 and audit[i]["rectsha"]==h1
            z=gt[i]=R.sample(depth,px,py,1,1,border).astype("f8")
            del depth
            real[i]=cv2.resize(y,(672,504),interpolation=cv2.INTER_AREA)[:,:,::-1].astype(float)/255.;del y
            domains[i]=dict(R.support(priors,[E[n] for n in names[:3]],E[name],K,raw,z))
            assert all(int(w.sum())==int(dom[i,k]["n"]) for k,w in domains[i].items())
            domains[i]["all"]=np.isfinite(z)
            assert int(domains[i]["all"].sum())==int(audit[i]["valid"])
        def assess(i,other,a,seed,x,match,col,z):
            sq=((real[i]-col)**2).mean(-1) if col is not None else None
            psnr=-10.*np.log10(float(sq.mean())) if sq is not None else None
            aux=dict(pair=j,index=i,name=names[i],mate=other,primary=int(not (j==5 and i==12)),arm=a,
                     seed=seed,swap=x,match=match,psnr=psnr)
            for row in count(z,gt[i],sq,domains[i]):
                if a=="K5" and row["group"]!="all":
                    old=dom[i,row["group"]]
                    assert all(row[t]==int(old[t]) for t in ("hit2","hit5","hit10","hit20"))
                    assert abs(row["sse"]-float(old["sse"]))<1.e-8
                records.append(dict(**aux,**row))
        for i,other in (pair,pair[::-1]):
            assess(i,other,"Plane",-1,-1,1,None,np.full(HW,q["fixed"]))
            with np.load(base/"unit"/v["views"][i]["file"],allow_pickle=False) as f:
                c=f["rgb"].astype(float).clip(0.,1.);z=f["z"].astype(float)/m["choice"]["unit"]
            assess(i,other,"K5",-1,-1,1,c,z)
        for seed,x,a in itertools.product(q["seeds"],(0,1),ARMS):
            r,path=book[j,seed,x,a]
            cost.append(dict(pair=j,arm=a,seed=seed,swap=x,seconds=float(r["seconds"]),peak=int(r["peak"]),D=float(r["D"])))
            for slot,(b,z) in enumerate(prediction(r,path)):
                true=pair[slot^x];other=pair[1-(slot^x)]
                assess(true,other,a,seed,x,1,b,z)
                assess(other,true,a,seed,x,0,b,z)
        print("V3_READ",j,len(records),round(time.monotonic()-tic,3),flush=True)
    assert len(records)==(144*2*2+24)*6 and len(cost)==144
    files=[out/"request.json"]
    for key,rows in [("detail",records),("camera",summary(records)),("time",cost)]:
        f=out/(key+".csv");rec.table(f,rows);files.append(f)
    rec.seal(out,req,files,seconds=time.monotonic()-tic);rec.verify(out,req)
    print("V3_SCORE",I.src(out),len(records),flush=True)
if __name__=="__main__":
    assert __debug__
    run(sys.argv[1])
