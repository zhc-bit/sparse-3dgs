"""45B5 score. Freeze descriptor matches before using compliance masks or commanded extrinsics."""
from . import r45_pairdesc as Z
from .r45_pairdesc import T,V,B,np,cv2,sha,Path,json,csv,time,gc,argparse
PINS={37:"ed555a5c230ae3228662487b1e42bf77028e428d4f0a748820f59b7be74372a4",40:"61af1943ede3c606ca951830ff4b1cbaacd7d1f5ffd4f3ea4c525fa32f39f506"}
ROOT=B.ROOT/"motion/mast1"
def prove(n):
    d=ROOT/f"scan{n}";v=B.read(d/"verified.json",PINS[n])
    for k,h in v["files"].items():assert sha(d/k)==h
    q=v["request"]
    assert q==json.loads((d/"request.json").read_bytes()) and q["sha"]==Z.DIGEST and q["anchors"]==B.LOCK and q["flow"]==T.LOCK[str(n)]
    for f in (Z.__file__,B.__file__,T.__file__,V.__file__):assert q["code"][Path(f).name]==sha(Path(f).resolve())
    rows=list(csv.DictReader((d/"index.csv").open()))
    assert len(rows)==24 and len(v["files"])==26
    return d,{(r["arm"],r["name"],int(r["seed"])):r for r in rows}
def analyze(a,i,flow,rev):
    r,e=V.pose(a,i,flow)
    used=flow["keep"][i]&a["eligible"][i]&a["fit"]
    r["ceiling"]=int(r["fit"]>=12 and r["test"]>=8 and len(np.unique(a["cell"][used],axis=0))>=4)
    assert r["ceiling"]>=r["good"]
    r["cmd_err"]=r["clip_err"]=r["clip_angle"]=-1.
    if r["good"]:
        real=a["E"][15-i if rev else i]
        r["cmd_err"]=float(np.linalg.norm(V.invert(e)-V.invert(a["E"][i]))*1000)
        r["clip_err"]=float(np.linalg.norm(V.invert(e)-V.invert(real))*1000)
        r["clip_angle"]=float(np.degrees(np.arccos(np.clip((np.trace(e[:3,:3]@real[:3,:3].T)-1)*.5,-1.,1.))))
    return r,e
def med(s,k,filter=True):
    z=[t[k] for t in s if not filter or t["good"]]
    return float(np.median(z)) if z else -99.
def summary(rows):
    out=[]
    for idx,stage in enumerate(("early","late","end")):
        subset=[r for r in rows if (2<=r["frame"]<=10,11<=r["frame"]<=16,r["frame"]==16)[idx]]
        groups=sorted({(r["method"],r["path"],r["name"],r["rev"]) for r in subset})
        for k in groups:
            s=[r for r in subset if (r["method"],r["path"],r["name"],r["rev"])==k]
            q=dict(stage=stage,method=k[0],path=k[1],name=k[2],rev=k[3],n=len(s))
            for name in ("track","possible","fit","test","ceiling","good"):q[name]=sum(r[name] for r in s)
            for name in ("ratio","holdmed","length","rotation","transverse","clip_err","cmd_err","clip_angle","planned"):
                q[name]=med(s,name)
            q["close"]=sum(r["good"] and r["clip_err"]<r["cmd_err"] for r in s)
            q["same"]=sum(r["good"] and r["same"] for r in s)
            q["ci"]=sum(r["good"] and r["lo"]>0 for r in s)
            out.append(q)
    return out
def run(tag):
    assert tag.isalnum() and __debug__
    cv2.setNumThreads(1);Z.torch.set_num_threads(1)
    out=ROOT/tag;out.mkdir(exist_ok=False)
    req=dict(pins={str(n):p for n,p in PINS.items()},tag=tag,code=sha(Path(__file__).resolve()))
    B.write(out/"request.json",req);rows=[];poses=[]
    for n in B.SCANS:
        d,I=prove(n);T.base(n);bank=V.chart(n)
        for arm in B.ARMS:
            a=V.get(n,arm);path="Move" if arm in B.ARMS[:2] else arm
            for name,seed,img,h in Z.cases(n,arm,a,bank):
                m=I.pop((arm,name,seed))
                assert h==m["sign"] and Z.rgbhash(img)==m["video"] and Z.rgbhash(a["src"][0])==m["source"]
                assert Z.rgbhash(a["anchorUV"])==m["anchors"] and len(a["anchorUV"])==int(m["n"])
                with np.load(d/f"{name}-{arm}-{seed}.npz") as f:x={k:f[k] for k in f.files}
                assert x["keep"].sum()==int(m["keep"]) and x["mask"].sum()==int(m["refined"]) and (x["mask"]<=x["keep"]).all()
                for method,uv,mask in (("Raw","uv","keep"),("Fine","refined","mask")):
                    for rev in range(2 if path=="Move" and name!="Reference" else 1):
                        flow=dict(uv=x[uv][::1-2*rev].copy(),keep=x[mask][::1-2*rev].copy())
                        for i in range(1,16):
                            r,e=analyze(a,i,flow,rev)
                            rows.append(dict(scan=n,arm=arm,seed=seed,path=path,name=name,method=method,rev=rev,**r))
                            poses.append(e)
            print("SCORING",n,arm,len(rows),flush=True)
        del bank;assert not I;gc.collect()
    assert len(rows)==(24+12)*15*2*2
    z=summary(rows);V.table(out/"summary.csv",z);V.table(out/"frames.csv",rows)
    with (out/"poses.npy").open("xb") as f:np.save(f,np.stack(poses),allow_pickle=False)
    B.write(out/"verified.json",dict(request=req,files={p.name:sha(p) for p in out.iterdir()}))
    print("DESC_SCORE",len(rows),len(z),sha(out/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="read1");run(p.parse_args().tag)
