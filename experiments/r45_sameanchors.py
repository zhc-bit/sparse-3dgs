"""45B4b locked per-anchor paired analysis. No new video, target photos or fitting."""
from . import r45_trim as T
from .r45_trim import V,B,np,Path,cv2,sha,json,csv,argparse,time,gc
PINS={"37":"fae96c00a0f9dd52438c490075ff35d86116ab9aea360a2bfea9466e3c95eb73","40":"791fca2051f2ca2f087c3bd2fd10f1ef79f68500b6eb721abdfaaa4ca6acea2f"}
def compare(n,arm,seed,a,geom,y,x,q,r):
    rows=[];base=V.normpatch(V.mono(a["src"][0]),a["anchorUV"]);X=a["anchor"]
    for i in range(1,16):
        c=a["E"][i];uv,z=V.proj(X,a["K"],c[:3,:3],c[:3,3]);mask=a["eligible"][i]
        assert (z[mask]>.01).all() and mask.any()
        p=np.where(mask)[0];d=np.linalg.norm(q["uv"][i]-uv,axis=1);e=np.linalg.norm(r["uv"][i]-uv,axis=1)
        def ncc(img):
            u=V.normpatch(V.mono(img[i]),uv[p])
            return np.sum(base[p]*u,axis=1)
        G,H,A,B0=map(ncc,[geom,a["src"],y,x])
        for j,l in enumerate(p):
            rows.append(dict(scan=n,arm=arm,seed=seed,frame=i+1,anchor=l,held=int(not a["fit"][l]),
                    N=int(q["keep"][i,l]),E=int(r["keep"][i,l]),N2=int(q["keep2"][i,l]),E2=int(r["keep2"][i,l]),
                    origerr=d[l] if q["keep"][i,l] else -1.,newerr=e[l] if r["keep"][i,l] else -1.,
                    orig=A[j],new=B0[j],geom=G[j],hole=H[j]))
    return rows
def stat(z,mode):
    arr=lambda k:np.asarray([r[k] for r in z])
    q=arr("N"+mode).astype(bool);r=arr("E"+mode).astype(bool);both=q&r
    x=arr("origerr");y=arr("newerr")
    def med(t):return float(np.median(t)) if t.size else -1.
    a=q&(x<=3.);b=r&(y<=3.)
    return dict(n=len(q),N=int(q.sum()),E=int(r.sum()),common=int(both.sum()),
        closeN=int(a.sum()),closeE=int(b.sum()),lost=int((q&~r).sum()),found=int((r&~q).sum()),
        lostClose=int((a&~r).sum()),newClose=int((b&~q).sum()),
        commonN=int((a&both).sum()),commonE=int((b&both).sum()),
        win=int((both&(y<x)).sum()),worse=int((both&(y>x)).sum()),d=med((y-x)[both]),
        medN=med(x[both]),medE=med(y[both]),photoN=float(arr("orig").mean()),photoE=float(arr("new").mean()),
        shift=float(np.mean(arr("new")-arr("orig"))),geom=float(arr("geom").mean()),guide=float(arr("hole").mean()))
def main(t):
    assert t.isalnum();cv2.setNumThreads(1);st=time.monotonic()
    d=B.ROOT/"extend1"/t;d.mkdir(parents=True,exist_ok=False)
    req=dict(tag=t,pins=PINS,prior=T.LOCK,code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,V.__file__,T.__file__)})
    rows=[];files=[d/"request.json"];B.write(files[0],req)
    for n in B.SCANS:
        original,_=T.base(n);p=B.ROOT/"extend1/track"/f"scan{n}"
        s=B.read(p/"verified.json",PINS[str(n)])
        for f,h in s["files"].items():assert sha(p/f)==h
        assert s["request"]["code"]==req["code"]["r45_trim.py"]
        chart=V.chart(n)
        for arm in B.ARMS[:2]:
            a,b=T.inputs(n,arm);geom=V.nocut(chart,a)
            for seed in B.SEEDS:
                y,x,h,m=T.pair(n,arm,seed,a,b,"extend1")
                with np.load(original/f"viewcrafter-{arm}-{seed}.npz") as q,np.load(p/f"{arm}-{seed}.npz") as r:
                    load=lambda z:{k:z[k] for k in ["keep","keep2","uv"]}
                    rows+=compare(n,arm,seed,a,geom,y,x,load(q),load(r))
                del x,y;gc.collect()
        del chart;gc.collect()
    summary=[];clips=[]
    for part,ii in [("early",range(2,11)),("late",range(11,17)),("end",[16])]:
        u=[v for v in rows if v["frame"] in ii]
        for sub in [-1,0,1]:
            z=[v for v in u if sub==-1 or v["held"]==sub]
            for mode in ("","2"):
                s=stat(z,mode);assert s["closeE"]-s["closeN"]==s["commonE"]-s["commonN"]+s["newClose"]-s["lostClose"]
                summary.append(dict(part=part,held=sub,method=mode or "1",**s))
        for n,arm,seed in sorted({(x["scan"],x["arm"],x["seed"]) for x in u}):
            z=[v for v in u if (v["scan"],v["arm"],v["seed"])==(n,arm,seed)]
            clips.append(dict(scan=n,arm=arm,seed=seed,part=part,**stat(z,"")))
    for name,array in [("anchors",rows),("matched",summary),("clips",clips)]:
        f=d/(name+".csv");V.table(f,array);files.append(f)
    B.write(d/"verified.json",dict(request=req,files={p.name:sha(p) for p in files},seconds=time.monotonic()-st))
    print("MATCHED_END",len(rows),sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="same1");assert __debug__;main(p.parse_args().tag)
