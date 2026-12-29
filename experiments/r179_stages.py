"""Source-ray error development, frozen DEV primary models only. No training."""
import os
import sys
import argparse
import hashlib
import json
import time
import csv
from pathlib import Path
from types import ModuleType

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",OPENCV_OPENCL_RUNTIME="disabled")
    sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).absolute()
PIN="ad4d021e4656d8e6b9eed23e449b486a1eb14a5167d9d44e74139fec8fe32301"
STAGES=("base","D7","moved","written","median")


def need(q,why):
    if not q:
        raise ValueError(str(why))


def profile(z,g):
    need(z.shape==g.shape and np.isfinite(z).all() and np.isfinite(g).all(),"depth")
    ok=g>0
    use=(z>.01)&ok
    d=(z[use].astype("f8")*1000.-g[use])
    y=np.abs(d)
    count=int(ok.sum())
    miss=count-len(y)
    need(len(y)>0,"empty")
    q=dict(gt=count,missing=miss,signed_median=float(np.median(d)),p90=float(np.quantile(y,.9)),
           closer5=int((d< -5).sum()),farther5=int((d>5).sum()))
    for k in (1,5,20):
        q[f"hit{k}"]=int((y<=k).sum())
        q[f"pct{k}"]=100*q[f"hit{k}"]/count
    need(q["hit5"]+q["closer5"]+q["farther5"]+miss==count,"count")
    for k in (20,200):
        q[f"L{k}"]=float((np.minimum(y,k).sum()+miss*k)/count)
    return q


def freeze(e,m):
    w=e.charts(m)
    u=e.arrays(m,"movement.npz",("delta","z"))
    t=e.arrays(m,"targets.npz",("z","mask","target"))
    med=e.arrays(m,"Pile/median.npz",("K","E","z"))
    need(e.hashes(u)==m.q["motion"]["output"] and np.array_equal(
        u["z"],w["center"].astype("f4")+np.float32(.001)*u["delta"]),"movement")
    need(all(np.array_equal(w[k],med[k]) for k in ("K","E")) and
         [e.raw(z) for z in med["z"]]==[v["sha"]["z"] for v in m.q["proof"]["mesh"]["projections"]],
         "median")
    xyz=e.arrays(m,"Pile/geometry.npz",e.GEO)["xyz"].reshape(m.s,504,672,3)
    iy,ix=np.indices((504,672),dtype=np.float64)
    uv=np.stack((ix,iy,np.ones_like(ix)),axis=-1)
    errors=[]
    for i in range(m.s):
        K,E=w["K"][i].astype("f8"),w["E"][i].astype("f8")
        pred=(uv@np.linalg.inv(K).T*t["z"][i,...,None]-E[:3,3])@E[:3,:3]
        errors.append(float(np.linalg.norm(xyz[i]-pred,axis=-1).max()*1000))
    need(max(errors)<=.005,("projection",errors))
    out={}
    for k,z in zip(STAGES,[w["z"],w["center"],u["z"],t["z"],med["z"]]):
        need(z.shape==(m.s,504,672) and z.min()>=0 and (k=="median" or z.min()>.01),k)
        out[k]=z[:3].copy()
    info=[]
    for i in range(3):
        nb=[e.ORDER[q] for q in m.g["neighbors"][i]]
        hs={k:e.raw(w[k][i]) for k in ("K","E","rgb","z","conf","basis","center","keep")}
        info.append(dict(camera=e.ORDER[i],neighbors=nb,anchors=int(w["keep"][i].sum()),hashes=hs))
    return out,dict(cameras=info,xyz_max_mm=errors,manifest=m.stamp["complete"])


def paired(before,after,truth):
    ok=truth>0
    x=(before>.01)&ok
    y=(after>.01)&ok
    joint=x&y
    shift=(after[joint].astype("f8")-before[joint])*1000
    data=dict(valid=int(ok.sum()),both=int(joint.sum()),max_abs_shift=float(np.abs(shift).max()),
              p90_abs_shift=float(np.quantile(np.abs(shift),.9)),changed=int((shift!=0).sum()))
    for k in (1,5):
        a=x&(np.abs(before.astype("f8")*1000.-truth)<=k)
        b=y&(np.abs(after.astype("f8")*1000.-truth)<=k)
        data[f"gain{k}"]=int((b&~a).sum())
        data[f"loss{k}"]=int((a&~b).sum())
        data[f"net{k}"]=int(b.sum()-a.sum())
        need(data[f"net{k}"]==data[f"gain{k}"]-data[f"loss{k}"],"transitions")
    return data


def evaluate(e,n,data,g):
    rows=[]
    pairs=[]
    for i,cam in enumerate((*e.ORDER[:3],"all")):
        key=i if i<3 else slice(None)
        for level in STAGES:
            for N in (3,5,10):
                r=profile(data[N][level][key],g[key])
                rows.append(dict(scan=n,camera=cam,stage=level,N=N,**r))
                if i==3:
                    print("DEPTH",n,N,level,r["gt"],*[round(r[k],5) for k in
                          ("pct1","pct5","L20","p90")],r["closer5"],r["farther5"],flush=True)
            for a,b in ((3,5),(3,10),(5,10)):
                r=paired(data[a][level][key],data[b][level][key],g[key])
                pairs.append(dict(scan=n,camera=cam,stage=level,first=a,last=b,**r))
    return rows,pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",required=True,type=Path)
    p.add_argument("--sha256",required=True)
    args=p.parse_args()
    j=Path(os.environ["J"])
    driver=os.environ["TRACE179_SHA"]
    src=Path(os.environ["EVIDENCE179"])
    need(__debug__ and j.parent.name=="VRLab" and j.resolve(strict=True)==j and
         all(j in x.parents and x==x.resolve(strict=True) for x in (src,HERE)) and
         hashlib.sha256(HERE.read_bytes()).hexdigest()==driver,"entry")
    b=src.read_bytes()
    need(hashlib.sha256(b).hexdigest()==PIN,"evidence")
    os.environ["EVIDENCE179_SHA"]=PIN
    e=ModuleType(src.stem)
    e.__file__=str(src)
    exec(compile(b,str(src),"exec"),vars(e))
    args.source_gt=True
    args.aux=None
    c=e.context(args)
    jobs=e.inputs(c,args)
    items=e.read(args.index,args.sha256)
    need(items["schema"]=="r178.selection.1" and not items["incomplete"] and len(jobs)==8,
         "four complete development scenes")
    refs={(m["scan"],m["N"]):m["model"] for m in items["models"] if m["variant"]=="primary"}
    out=e.safe(j,j/f"out/R179/stages/{time.time_ns()}")
    out.mkdir(parents=True,exist_ok=False)
    print("TRACE179",out,flush=True)
    scores=[]
    pairs=[]
    info={}
    for n in e.DEV:
        data={}
        meta={}
        for N in (3,5,10):
            r=refs[n,N]
            cp=e.safe(j/f"out/R177/scan{n}-n{N}/primary",j/r["file"])
            m=e.load_model(c,cp.parent,r["sha256"],"primary")
            need(m.n==n and m.s==N and cp.name=="complete.json" and not m.q["parents"],"selection")
            if N==3:
                fixed=m
            else:
                c.r.pair(m,fixed)
                need(m.camera==fixed.camera,"calibration")
            data[N],meta[N]=freeze(e,m)
            for i,q in enumerate(meta[N]["cameras"]):
                hs=q["hashes"]
                need(all(hs[k]==meta[3]["cameras"][i]["hashes"][k] for k in ("K","E","rgb")),
                     ("changed rays",n,N,q["camera"]))
        gt,proof=e.source_truth(c,n)
        a,b=evaluate(e,n,data,np.stack(gt))
        scores.extend(a)
        pairs.extend(b)
        info[str(n)]=dict(models={str(k):v for k,v in meta.items()},ground=proof)
        for N in (3,5,10):
            r=refs[n,N]
            m=e.load_model(c,(j/r["file"]).parent,r["sha256"],"primary")
            need(meta[N]["manifest"]==m.stamp["complete"],"changed model")
    need(len(scores)==len(pairs)==240 and e.sha(args.index)==args.sha256 and
         e.sha(src)==PIN and e.sha(HERE)==driver,"driver drift or missing scores")
    files={}
    for name,rows in (("source.csv",scores),("paired.csv",pairs)):
        with (out/name).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        files[name]=e.sha(out/name)
    obj=dict(schema="r179.stages.1",driver=driver,evidence=PIN,index=str(args.index),
             index_sha=args.sha256,sources=info,files=files,rows=len(scores),
             notes="Original source views only. P90 excludes misses, capped costs count misses. No holdout or CD.")
    cp=out/"complete.json"
    payload=json.dumps(obj,sort_keys=True,allow_nan=False)
    need(e.sig(json.loads(payload))==e.sig(obj),"noncanonical keys")
    with cp.open("x") as f:
        f.write(payload)
    h=e.sha(cp)
    need(e.sig(e.read(cp,h))==e.sig(obj),"receipt")
    print("DONE179TRACE",out,h,flush=True)


if __name__=="__main__":
    main()
