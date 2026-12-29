"""CPU audit of one R177 DEV nearest or random N=10 control.

Bind frozen 3/10 primary models using a prior R178 dispatch index/selection or
a r179_stages complete.json. The original control archive contains written and
median Z. Only a separately sealed snapshot matching every original front and
motion SHA unlocks the other three stages. No estimation, fitting or rendering.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace as NS, ModuleType

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1",OPENCV_OPENCL_RUNTIME="disabled")
    sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).absolute()
TRACE="d59cbe51c8e35470049f0c7d32386b4164f990fbb5626f9112825b79ea1fb4db"
EVIDENCE="ad4d021e4656d8e6b9eed23e449b486a1eb14a5167d9d44e74139fec8fe32301"
SNAPSHOT="01d7058b385b7ca420eb395c2c487f45753caa6a3c0457b267ef31a1d4619e5a"
SCHEMA="r179.neighbors.1"
ARMS=("nearest","random")
PIX=504*672


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def pin(h):
    need(isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h),"expected SHA256")
    return h


def load(j,var,name,h):
    p=safe(j,Path(os.environ.get(var,HERE.with_name(name+".py"))))
    b=p.read_bytes()
    need(hashlib.sha256(b).hexdigest()==h,("module",p))
    m=ModuleType(name)
    m.__file__=str(p)
    exec(compile(b,str(p),"exec"),vars(m))
    return m


def context():
    j=Path(os.environ["J"])
    need(__debug__ and j.resolve(strict=True)==j and j.parent.name=="VRLab" and
         (sys.platform=="linux" or os.name=="nt" and j.drive.upper()=="D:"),"workspace")
    entry=hashlib.sha256(safe(j,HERE).read_bytes()).hexdigest()
    need(entry==os.environ["NEIGHBORS179_SHA"],"driver")
    s=load(j,"TRACE179","r179_stages",TRACE)
    e=load(j,"EVIDENCE179","r179_evidence",EVIDENCE)
    need(s.PIN==os.environ.setdefault("EVIDENCE179_SHA",EVIDENCE)==EVIDENCE and
         os.environ.setdefault("TRACE179_SHA",TRACE)==TRACE,"pinned releases")
    c=e.context(NS(source_gt=True))
    c.s,c.e,c.driver=s,e,entry
    return c


def blob(c,path,h):
    b=safe(c.j,path).read_bytes()
    need(hashlib.sha256(b).hexdigest()==pin(h),path)
    return b


def lines(c,m,key):
    rows=[json.loads(line) for line in blob(c,m.d/key,m.q["files"][key]).splitlines()]
    need(rows and all(0<=x["elapsed"]<=y["elapsed"] for x,y in zip(rows,rows[1:])),key)
    c.e.sig(rows)
    return rows


def table(c,m,key):
    return list(csv.DictReader(io.StringIO(blob(c,m.d/key,m.q["files"][key]).decode("utf8"))))


def selection(c,n,path,h):
    e,j=c.e,c.j
    old=None
    if path.name=="complete.json":
        d=safe(j/"out/R179/stages",path).parent
        need(d.parent==j/"out/R179/stages","prior stage receipt")
        obj=c.r.pinned(d,h)
        need(obj["schema"]=="r179.stages.1" and obj["driver"]==TRACE and obj["evidence"]==EVIDENCE
             and obj["rows"]==240 and set(obj["files"])=={"source.csv","paired.csv"},"trace identity")
        old=NS(d=d,obj=obj)
        path,h=Path(obj["index"]),pin(obj["index_sha"])
    safe(j/"out/R178/dispatch",path)
    obj=e.read(path,h)
    if obj["schema"]=="r178.selection.1":
        need(path.name=="selection.json" and obj["approval"] is None and not obj["incomplete"],
             "incomplete development selection")
        rows=obj["models"]
    else:
        need(path.name=="index.json" and obj["schema"]=="r178.pairs.1" and obj["verified"] is True
             and obj["drivers"]=={"R177":e.RUN},"development score index")
        rows=obj["runs"]
    refs={}
    for q in rows:
        a,k,v=(q[key] for key in ("scan","N","variant"))
        need(type(a) is int and a in e.DEV and type(k) is int and k in (3,5,10) and
             (v=="primary" or v=="aux" and k>3) and (a,k,v) not in refs,"source mixture")
        r=q["model"]
        f=safe(j/f"out/R177/scan{a}-n{k}/{v}",j/r["file"])
        need(set(r)=={"file","sha256"} and f.name=="complete.json" and
             f.relative_to(j).as_posix()==r["file"] and re.fullmatch("attempt-[0-9]+",f.parent.name),
             "run reference")
        refs[a,k,v]=(f.parent,pin(r["sha256"]))
    need(all((n,k,"primary") in refs for k in (3,10)),"missing main 3 or 10")
    return NS(path=path,h=h,old=old,primary=[refs[n,k,"primary"] for k in (3,10)])


def graph(c,g,arm,n):
    """Rebuild the control compact indices from the physical sealed graph."""
    e,j=c.e,c.j
    folder=safe(j,j/"out/views177")
    name=f"scan{n}-n10.json"
    seal=e.read(safe(folder,folder/"sealed.json"),e.SEAL)
    layout=e.read(safe(folder,folder/name),seal["graphs"][name])
    ids=list(e.ORDER)
    need(arm in ARMS and g["source"]==ids and g["N"]==10 and g["scan"]==n==layout["scan"] and
         g["folder"]==str(folder) and g["views"]==e.VIEWS==seal["views"] and g["seal"]==e.SEAL and
         g["strategy"]==arm and g["third"] is None and g["layout"]==seal["graphs"][name] and
         g["protocol"]==layout["protocol"] and layout["cameras"]==sorted(ids) and
         not layout["requires_source_evidence"] and not layout["invalid"],"control layout")
    def compact(seq):
        return [ids.index(v) for v in seq]
    q=layout[arm]
    cfg=dict(neighbors=[compact(q["chosen"][str(i)]) for i in ids],
        pairs_by_source=[compact(q["pairs_by_source"][str(i)]) for i in ids],
        directed=[compact(pair) for pair in q["directed"]],closure=[compact(pair) for pair in q["closure"]],
        da3=[dict(views=compact(item["views"]),width=item["width"]) for item in q["da3"]],
        counts=q["counts"])
    need(all(g[k]==v for k,v in cfg.items()) and q["counts"]["closed"]==
         layout["information"]["counts"]["closed"],"different schedule or closure budget")


def control(c,d,h):
    e=c.e
    m=c.r.model(c.j,safe(c.j/"out/R177",d),pin(h),c.h)
    n,arm=m.n,m.cfg["variant"]
    need(n in e.DEV and arm in ARMS and m.cfg==c.t.policy(n,10,arm) and m.s==10 and
         m.q["release"]==c.release and not m.q["parents"] and m.q["motion"]["fraction"]==.7 and
         m.q["points"]==10*PIX and all(q["faces"]>0 for q in m.mesh["sources"]) and
         not {"charts.npz","movement.npz","failure.log","observers.json"}&set(m.q["files"]),
         "not a sealed original R177 neighbor control")
    args=e.doc(m,"manifest.json")["args"]
    need(all(args[k]==v for k,v in dict(operation="run",arm=arm,scan=str(n),views="10",
         attempt="None",trio="None",parent="None",cold="None").items()),"control arguments")
    rows=lines(c,m,"events.jsonl")
    need([x["stage"] for x in rows if x["stage"]!="incidence"]==
         ["setup","weights","input","front","motion","measure_and_solve","checkpoint","graph",
          "extinction","geometry_checks","optics","appearance_mesh","verified","finish"] and
         rows[-2]["detail"]==dict(count=10*PIX,field=m.stamp["field"]) and
         rows[-1]["elapsed"]<=m.q["seconds"],"incomplete control events")
    graph(c,m.g,arm,n)
    _,m.camera=c.r.sources(c.j,c.h,m)
    return m


def cohort(c,ctrl,selected):
    e=c.e
    a,p=(e.load_model(c,d,h,"primary") for d,h in selected.primary)
    need(a.n==p.n==ctrl.n and a.s==3 and p.s==10 and not a.q["parents"] and not p.q["parents"] and
         ctrl.camera==p.camera==a.camera and p.g["input"]==ctrl.g["input"] and
         p.g["layout"]==ctrl.g["layout"] and p.g["counts"]["closed"]==ctrl.g["counts"]["closed"] and
         all(p.q["front"][k]==ctrl.q["front"][k] for k in ("K","E","rgb","ids")),"different inputs")
    for m in (p,ctrl):
        c.r.pair(m,a)
    return a,p,ctrl


def snapshot(c,m,args):
    if args.snapshot is None:
        need(args.snapshot_sha256 is None and args.program_sha256 is None,"missing snapshot")
        return None
    d=safe(c.j/"out/R179/snapshots",args.snapshot)
    need(d==c.j/"out/R179/snapshots"/m.d.name and d.is_dir(),"snapshot location")
    h=pin(args.snapshot_sha256)
    x=c.r.pinned(d,h)
    need(x["schema"]=="r179.snapshot.1" and x["source"]==str(m.d/"complete.json") and
         x["sha256"]==m.stamp["complete"] and x["program"]==SNAPSHOT and args.program_sha256 in (None,SNAPSHOT) and
         set(x["files"])=={"charts.npz","movement.npz"},"snapshot provenance")
    return NS(d=d,s=m.s,q=dict(front=m.q["front"],motion=m.q["motion"],files=x["files"]),auth=x,h=h)


def reader(c,m,side):
    """Adapt file locations only. Manifest hashes remain those of the original control."""
    e=c.e
    if not side:
        return e
    def charts(x):
        need(x is m,"snapshot belongs to a different model")
        w=e.charts(side)
        need(e.hashes(w)==m.q["front"],"snapshot front")
        return w
    def arrays(x,key,fields):
        need(x is m,"snapshot crossing")
        return e.arrays(side if key=="movement.npz" else m,key,fields)
    return NS(charts=charts,arrays=arrays,hashes=e.hashes,raw=e.raw,GEO=e.GEO,ORDER=e.ORDER)


def flow(c,m,events):
    ids=m.g["source"]
    active=set(map(tuple,m.g["directed"]))
    closed=set(map(tuple,m.g["closure"]))
    src=table(c,m,"matches.csv")
    out=[]
    for r in src:
        i,j=int(r["i"]),int(r["j"])
        need((i,j) in closed,"foreign RAFT edge")
        item=dict(i=i,j=j,source=ids[i],target=ids[j],active=(i,j) in active,
                  aligned=int(r["aligned"]) if m.s>3 else None,valid=int(r["valid"]),
                  epipolar=int(r["epipolar"]),kept=int(r["kept"]),epi=float(r["epi"]) if r["epi"] else None)
        need(0<=item["kept"]<=item["epipolar"]<=item["valid"]<=PIX and
             ((item["epi"] is not None and 0<=item["epi"]<=.75001) if item["kept"] else item["epi"] is None),
             "inconsistent match counts")
        if m.s>3:
            need(r["active"]==str(item["active"]) and int(r["source"])==ids[i] and int(r["target"])==ids[j]
                 and 0<=item["aligned"]<=PIX,"physical edge")
        out.append(item)
    need(len(src)==len(closed)==m.g["counts"]["closed"] and
         {(q["i"],q["j"]) for q in out}==closed and len(active)==2*m.s and
         (not events if m.s==3 else out==events),"RAFT records")
    return out


def front(c,m):
    e,g=c.e,m.g
    main=e.doc(m,"front177.json")
    start=e.doc(m,"front177-start.json")
    request=e.doc(m,"request.json")
    files=("front177-start.json","front177-events.jsonl","sensors.csv","matches.csv","intrinsics.json")
    need(main["files"]=={f:m.q["files"][f] for f in files} and main["source"]==g["source"] and
         main["data"]==m.q["front"] and main["schedule"]==e.sig(g) and start["graph"]==g and
         start["output"]==str(m.d) and start["script"]==c.pins["front"] and
         start["inputs"]==c.t.PINS["r176_inputs"] and start["views"]==c.t.PINS["r177_views"] and
         start["program"]==c.r.CORE and all(start[k]==request[k] for k in ("weights","raft")),
         "changed front inputs or program")
    logs=lines(c,m,"front177-events.jsonl")
    raw=table(c,m,"sensors.csv")
    cal=e.doc(m,"intrinsics.json")
    frames=[r["detail"] for r in logs if r["stage"]=="da3"]
    observed=[r["detail"] for r in logs if r["stage"]=="raft"]
    expected=(["native"] if m.s==3 else ["da3"]*len(raw)+["contexts"]+["raft"]*len(observed)+
              ["matches","constraints"])
    need([r["stage"] for r in logs]==["begin",*expected,"complete"] and
         logs[0]["detail"]==dict(N=m.s,strategy=g["strategy"],source=g["source"]) and
         main["summary"]["points"]==m.s*PIX and
         logs[-1]["detail"]==dict(sources=m.s,anchors=main["summary"]["anchors"]) and
         len(raw)==len(cal)==len(g["da3"])==g["counts"]["basic"],"incomplete DA3 contexts")
    for k,(a,b,p) in enumerate(zip(raw,cal,g["da3"])):
        ids=p["views"]
        need(a["order"]=="-".join(map(str,ids)) and int(a["side"])==b["res"]==p["width"] and
             b["ii"]==ids and b["max_error"]<.0005,"DA3 calls")
        if m.s>3:
            physical=[g["source"][i] for i in ids]
            need(a["physical"]=="-".join(map(str,physical)) and b["physical"]==physical and
                 frames[k]["request"]==b and frames[k]["stats"]["side"]==p["width"],"physical contexts")
    anchors=main["per_camera"]
    if m.s>3:
        need(logs[-3]["detail"]==dict(directions=len(observed),voting=2*m.s) and
             logs[-2]["detail"]==dict(summary=main["summary"],sources=anchors) and
             [r["camera"] for r in anchors]==g["source"] and
             sum(r["keep"] for r in anchors)==main["summary"]["anchors"] and
             all(0<=r["keep"]==r["paired"]+r["single"]<=PIX-r["conflict"] and
                 min(r["single"],r["paired"],r["conflict"],r["links"])>=0 for r in anchors),"per-camera anchors")
    else:
        need(not anchors and logs[1]["detail"]["parent"]=="r42_native.estimate","native branch")
    edges=flow(c,m,observed)
    return main,edges,logs[-1]["elapsed"]


def bitmaps(c,m,t):
    e=c.e
    obs=e.doc(m,"observations.json")
    x=e.arrays(m,"evidence.npz",e.MAPS)
    size=(m.s,504,672)
    need(all(a.shape==size and a.dtype==np.dtype(e.MAPS[k]) for k,a in x.items()),"measurement layout")
    mask,bits,width=x["cycle_valid"],x["support_bits"],x["width"]
    need(bits.min()>=0 and bits.max()<(1<<m.s) and np.array_equal(bits!=0,mask) and
         np.array_equal((width==7)|(width==5),mask) and not np.any(width[~mask]) and
         not np.any(x["conflict"]&mask) and np.abs(x["cycle"]).max()<=12.00002 and
         x["rms_mm"].min()>=0 and x["rms_mm"].max()<=.87502 and
         x["angle"].min()>=0 and x["angle"].max()<=180.0001 and
         not any(np.any(x[k][~mask]) for k in ("cycle","angle","rms_mm")),"observation support")
    for i,nb in enumerate(m.g["neighbors"]):
        need(len(set(nb))==len(nb)==2 and not np.any(bits[i]&~sum(1<<j for j in nb)),"non-neighbor support")
    pop=np.array([i.bit_count() for i in range(1<<m.s)],np.int32)
    need(np.array_equal(x["count"],pop[bits]),"measurement cardinality")
    data=dict(valid=e.count(mask),major=e.count(width==7),fill=e.count(width==5),
              dismissed_conflict=e.count(x["conflict"]),rms_mm=e.avg(x["rms_mm"][mask]),
              angle_deg=e.avg(x["angle"][mask]),count_hist=np.bincount(x["count"][mask],minlength=1).tolist(),
              signatures={k:e.raw(x[k]) for k in e.CORE})
    e.compare_summary(obs["current"],data,{"rms_mm","angle_deg"})
    need(obs["backend"]=="r177_motion" and obs["branch"]=="sparse" and
         obs["third"] is False and obs["source"]==m.g["source"] and
         obs["measured"]==data["valid"] and obs["direct"]==e.count(t["mask"]) and
         obs["d"]==data["signatures"]["cycle"] and obs["valid"]==data["signatures"]["cycle_valid"] and
         not np.any(mask&~t["mask"]) and set(obs["windows"])=={"5","7"},"observation identity")
    active=set(map(tuple,m.g["directed"]))
    closed=set(map(tuple,m.g["closure"]))
    for window,q in obs["windows"].items():
        need(q["selected"]==len(active) and q["executed"]==len(q["edges"])==len(closed)
             and q["failed"]==[a for a in q["edges"] if not a["checked"]]
             and {(z["i"],z["j"]) for z in q["edges"]}==closed and len(q["views"])==m.s,
             "remeasurement edges")
        for a in q["edges"]:
            i,j=a["i"],a["j"]
            need((a["src"],a["dst"])==(e.ORDER[i],e.ORDER[j]) and a["voting"]==((i,j) in active) and
                 0<=a["checked"]<=a["folded"]<=PIX,"remeasurement edge identity")
        for i,v in enumerate(q["views"]):
            need(v["src"]==e.ORDER[i] and v["voting"]==[e.ORDER[j] for j in m.g["neighbors"][i]]
                 and v["checked"]==sum(a["checked"] for a in q["edges"] if a["i"]==i and a["voting"])
                 and (v["valid"]==e.count(width[i]==7) if window=="7" else
                      v["valid"]>=e.count(width[i]==5)),"measured ray counts")
    return mask,width,x["conflict"],obs["anchors"]


def limited(c,m,t):
    """No snapshot. Verify the written and rendered stages without inventing early depths."""
    e=c.e
    med=e.arrays(m,"Pile/median.npz",("K","E","z"))
    need(med["z"].shape==t["z"].shape and med["z"].min()>=0 and
         all(e.raw(med[k])==m.q["front"][k] for k in ("K","E")) and
         [e.raw(z) for z in med["z"]]==[r["sha"]["z"] for r in m.mesh["projections"]],"rendered Z")
    xyz=e.arrays(m,"Pile/geometry.npz",e.GEO)["xyz"].reshape(m.s,504,672,3)
    y,x=np.indices((504,672),dtype=np.float64)
    uv=np.stack((x,y,np.ones_like(x)),axis=-1)
    errors=[]
    for i in range(m.s):
        k,v=med["K"][i].astype("f8"),med["E"][i].astype("f8")
        pred=(uv@np.linalg.inv(k).T*t["z"][i,...,None]-v[:3,3])@v[:3,:3]
        errors.append(float(np.linalg.norm(xyz[i]-pred,axis=-1).max()*1000.))
    need(max(errors)<=.005,"control XYZ vs written Z")
    return dict(written=t["z"][:3].copy(),median=med["z"][:3].copy()),dict(
        xyz_max_mm=errors,manifest=m.stamp["complete"],cameras=None)


def ratio(x,y):
    return 100.*x/y if y else None


def freeze(c,m,side=None):
    e=c.e
    q,edges,time_front=front(c,m)
    t=e.arrays(m,"targets.npz",("z","target","mask"))
    need(t["z"].min()>.01 and np.all(t["target"][t["mask"]]>0) and
         all(v.shape==(m.s,504,672) and v.dtype==np.dtype("?" if k=="mask" else "f4") for k,v in t.items()),
         "writeback grid")
    mask,width,conflict,an=bitmaps(c,m,t)
    need(an["original"]==q["summary"]["anchors"] and an["original"]+an["extra"]==e.count(t["mask"])
         and an["extra"]+an["joint"]==e.count(mask) and an["revised"]+an["disagree"]==an["joint"],
         "anchor conservation")
    has_input=m.cfg["variant"]=="primary" or side is not None
    if has_input:
        r=reader(c,m,side)
        data,detail=c.s.freeze(r,m)
        # Reopen only the keep map after the larger geometry array has gone out of scope.
        target=side or m
        path=e.safe(target.d,target.d/"charts.npz")
        need(e.sha(path)==target.q["files"]["charts.npz"],"changed keep array")
        with np.load(path,allow_pickle=False) as z:
            keep=z["keep"]
        need(np.array_equal(keep|mask,t["mask"]) and e.count(keep)==an["original"] and
             e.count(keep&mask)==an["joint"],"anchor union")
        counts=[e.count(x) for x in keep]
    else:
        data,detail=limited(c,m,t)
        counts=[a["keep"] for a in q["per_camera"]]
    label=f'{m.s}.{m.cfg["variant"]}'
    logs=[]
    for i,cam in enumerate(m.g["source"]):
        emp=q["per_camera"][i] if m.s>3 else {}
        active=[v for v in edges if v["active"] and v["i"]==i]
        need(counts[i]==emp.get("keep",counts[i]) and len(active)==2 and
             0<=counts[i]<=sum(v["kept"] for v in active),"anchor count vs matches")
        counts_i={k:sum(v[k] for v in active) for k in ("valid","epipolar","kept")}
        logs.append(dict(scan=m.n,model=label,camera=cam,
            neighbors=",".join(str(e.ORDER[j]) for j in m.g["neighbors"][i]),anchors=counts[i],
            single=emp.get("single"),paired=emp.get("paired"),conflict=emp.get("conflict"),links=emp.get("links"),
            **counts_i,measured=e.count(mask[i]),major=e.count(width[i]==7),fill=e.count(width[i]==5),
            dismissed=e.count(conflict[i]),direct=e.count(t["mask"][i])))
    for name,group in (("all",logs[:3]),("full",logs[:m.s])):
        merged={k:(None if logs[0][k] is None else sum(x[k] for x in group))
                for k in logs[0] if k not in ("scan","model","camera","neighbors")}
        logs.append(dict(scan=m.n,model=label,camera=name,neighbors=None,**merged))
    for row in logs:
        num=3 if row["camera"]=="all" else m.s if row["camera"]=="full" else 1
        row.update(anchor_pct=ratio(row["anchors"],num*PIX),kept_pct_valid=ratio(row["kept"],row["valid"]),
                   kept_pct_epipolar=ratio(row["kept"],row["epipolar"]),kept_pct_rays=ratio(row["kept"],2*num*PIX))
    need(logs[-1]["anchors"]==an["original"],"all-source totals")
    detail.update(stamp=m.stamp,counts=m.g["counts"],neighbors=m.g["neighbors"],front=q["summary"],
                  ledger=m.q["files"]["front177.json"],seconds=m.q["seconds"],front_seconds=time_front,
                  available=list(data),missing=[k for k in c.s.STAGES if k not in data])
    return NS(data=data,detail=detail,matches=logs,
              edges=[dict(scan=m.n,model=label,**r) for r in edges],label=label)


def equal_rays(c,arms):
    ref=arms[0].detail["cameras"]
    for x in arms[1:]:
        if x.detail["cameras"] is None:
            continue
        for i,(a,b) in enumerate(zip(ref,x.detail["cameras"])):
            need(a["camera"]==b["camera"]==c.e.ORDER[i] and all(
                a["hashes"][k]==b["hashes"][k] for k in ("K","E","rgb")),"changed source rays")


def evaluate(c,n,arms,z):
    """Positive hit changes favor the last model. Distances use first minus last."""
    rows,pairs=[],[]
    fields=("gt","missing","signed_median","p90","closer5","farther5","hit1","pct1","hit5","pct5",
            "hit20","pct20","L20","L200")
    diffs=("valid","both","max_abs_shift","p90_abs_shift","changed","gain1","loss1","net1","gain5","loss5",
           "net5","gain1_pp","gain5_pp","gain20_pp","reduce_L20_mm","reduce_L200_mm","reduce_p90_mm","net_missing")
    for i,cam in enumerate((*c.e.ORDER[:3],"all")):
        ix=i if i<3 else slice(None)
        truth=z[ix]
        for stage in c.s.STAGES:
            metrics=[]
            for m in arms:
                ok=stage in m.data
                q=c.s.profile(m.data[stage][ix],truth) if ok else dict.fromkeys(fields)
                need(set(q)==set(fields),"profile schema")
                rows.append(dict(scan=n,camera=cam,stage=stage,model=m.label,available=ok,**q))
                metrics.append(q)
            for left,right in ((0,1),(0,2),(1,2)):
                a,b=arms[left],arms[right]
                ok=stage in a.data and stage in b.data
                if ok:
                    r=c.s.paired(a.data[stage][ix],b.data[stage][ix],truth)
                    x,y=metrics[left],metrics[right]
                    need(x["gt"]==y["gt"]==r["valid"] and all(
                        y["hit"+k]-x["hit"+k]==r["net"+k] for k in ("1","5")),"paired support")
                    r.update({f"gain{k}_pp":y[f"pct{k}"]-x[f"pct{k}"] for k in (1,5,20)})
                    r.update({f"reduce_{k}_mm":x[k]-y[k] for k in ("L20","L200","p90")})
                    r.update(net_missing=y["missing"]-x["missing"])
                    need(set(r)==set(diffs),"transition schema")
                else:
                    r=dict.fromkeys(diffs)
                pairs.append(dict(scan=n,camera=cam,stage=stage,first=a.label,last=b.label,available=ok,**r))
    for row in pairs:
        if row["available"] and row["camera"]=="all":
            for key in ("valid","gain1","gain5","loss1","loss5","net1","net5","net_missing"):
                need(row[key]==sum(t[key] for t in pairs if t["camera"]!="all" and
                    (t["stage"],t["first"],t["last"])==(row["stage"],row["first"],row["last"])),
                     ("camera subtotal",row["stage"],key))
    dif=[]
    before,after=arms[1:]
    for a,b in zip(before.matches,after.matches,strict=True):
        need(a["camera"]==b["camera"] and a["scan"]==b["scan"]==n,"match support")
        change=dict(scan=n,camera=b["camera"],first=before.label,last=after.label,
                    original_neighbors=a["neighbors"],control_neighbors=b["neighbors"])
        for k,v in a.items():
            if k not in ("camera","model","scan","neighbors"):
                name=k.replace("_pct","_pp")
                change["delta_"+name]=b[k]-v if v is not None and b[k] is not None else None
        dif.append(change)
    return dict(source=rows,paired=pairs,match_delta=dif,matches=[r for x in arms for r in x.matches],
                edges=[r for x in arms for r in x.edges])


def prior(c,old,n,arms,gt,rows):
    if old is None:
        return
    q=old.obj["sources"][str(n)]
    for k,x in zip(("3","10"),arms[:2]):
        need(q["models"][k]["manifest"]==x.detail["manifest"] and
             q["models"][k]["cameras"]==x.detail["cameras"],"prior model")
    need(q["ground"]==gt,"prior GT")
    def cross(table,old_filter,new_filter,exclude,key):
        path=old.d/(table+".csv")
        saved=list(csv.DictReader(io.StringIO(blob(c,path,old.obj["files"][path.name]).decode("utf8"))))
        src=[r for r in saved if r["scan"]==str(n) and old_filter(r)]
        dest={key(r):r for r in rows[table] if new_filter(r)}
        need(len(src)==len(dest)>0,"prior rows missing")
        for x in src:
            k=(x["camera"],x["stage"])+( (x["N"],) if "N" in x else () )
            y=dest.pop(k)
            need(all(str(y[field])==x[field] for field in x if field not in exclude),"prior stage disagreement")
        need(not dest,"missing prior stage")
    cross("source",lambda r:r["N"] in ("3","10"),lambda r:r["model"] in ("3.primary","10.primary"),
          {"N"},lambda r:(str(r["camera"]),r["stage"],r["model"].split(".")[0]))
    cross("paired",lambda r:r["first"]=="3" and r["last"]=="10",
          lambda r:r["first"]=="3.primary" and r["last"]=="10.primary",{"first","last"},
          lambda r:(str(r["camera"]),r["stage"]))


def print_rows(arms,rows):
    for x in arms:
        q=x.matches[-2]
        print("MATCH179",x.label,"trio anchors/kept/valid",q["anchors"],q["kept"],q["valid"],
              "closed/DA3",x.detail["counts"]["closed"],x.detail["counts"]["basic"],flush=True)
    diff=rows["match_delta"][-2]
    print("MATCHDELTA179",diff["last"],"minus primary (trio) anchors/kept/measured",
          diff["delta_anchors"],diff["delta_kept"],diff["delta_measured"],flush=True)
    for row in rows["paired"]:
        if row["camera"]!="all" or row["first"]!="10.primary":
            continue
        if not row["available"]:
            print("NEIGHBOR179",row["stage"],"missing control snapshot",flush=True)
            continue
        print("NEIGHBOR179",row["stage"],"net1/5",row["net1"],row["net5"],
              "+/-1",row["gain1"],row["loss1"],"L20 gain",round(row["reduce_L20_mm"],6),flush=True)


def publish(c,n,arms,selection,side,gt,rows,args):
    e=c.e
    d=e.safe(c.j,c.j/f"out/R179/neighbors/scan{n}/{time.time_ns()}")
    d.mkdir(parents=True,exist_ok=False)
    for key,data in rows.items():
        with (d/(key+".csv")).open("x",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
            f.flush()
            os.fsync(f.fileno())
    audit=dict(schema=SCHEMA,scan=n,control=arms[-1].label,driver=c.driver,stages=TRACE,evidence=EVIDENCE,
               reference=dict(file=str(args.index),sha256=args.index_sha256),
               primary_index=dict(file=str(selection.path),sha256=selection.h),
               snapshot=dict(path=str(side.d),sha256=side.h,receipt=side.auth) if side else None,
               source_gt=gt,arms={x.label:x.detail for x in arms},rows={k:len(v) for k,v in rows.items()},
               rules=dict(scope="source only, 22/25/28. All is the original trio. Full is the whole input set.",
               counts="active edges only. Reverse checks are separate. Kept is per directed edge, anchors per ray.",
               direction="net, pp, match_delta and net_missing are last minus first. Error reductions are first minus last.",
               missing="No control charts or movement without independently signed original snapshot.",
               comparison="Equal number of directed and closed edges, not necessarily equal DA3 calls or runtime."))
    e.put(d/"audit.json",audit)
    cp=d/"complete.json"
    e.put(cp,dict(schema=SCHEMA,driver=c.driver,scan=n,control=arms[-1].label,
         files=c.r.files(d),index_sha256=selection.h,model_sha256=args.sha256,
         snapshot_sha256=side.h if side else None,available=arms[-1].detail["available"]))
    pin0=e.sha(cp)
    c.r.pinned(d,pin0)
    return d,pin0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt",type=Path,required=True,help="original N10 nearest/random attempt directory")
    p.add_argument("--sha256",required=True,help="trusted R177 control complete.json SHA256")
    p.add_argument("--index",required=True,type=Path,help="DEV dispatch selection/index or prior stages complete.json")
    p.add_argument("--index-sha256",required=True,help="trusted SHA256 of --index")
    p.add_argument("--snapshot",type=Path,help="r179_snapshot output directory")
    p.add_argument("--snapshot-sha256",help="trusted SHA256 of snapshot complete.json")
    p.add_argument("--program-sha256",help="optional confirmation of the pinned snapshot driver")
    args=p.parse_args()
    c=context()
    e=c.e
    ctrl=control(c,args.attempt,args.sha256)
    n=ctrl.n
    selected=selection(c,n,args.index,pin(args.index_sha256))
    models=cohort(c,ctrl,selected)
    side=snapshot(c,ctrl,args)
    arms=[freeze(c,m,side if m is ctrl else None) for m in models]
    equal_rays(c,arms)
    gt,refs=e.source_truth(c,n)
    need(refs["camera"]==ctrl.camera,"source GT camera")
    rows=evaluate(c,n,arms,np.stack(gt))
    prior(c,selected.old,n,arms,refs,rows)
    for m in models:
        need(c.r.pinned(m.d,m.stamp["complete"])==m.q,"changed model during audit")
    if side:
        need(c.r.pinned(side.d,side.h)==side.auth,"changed snapshot during audit")
    if selected.old:
        need(c.r.pinned(selected.old.d,args.index_sha256)==selected.old.obj,"changed prior trace")
    need(e.sha(selected.path)==selected.h and e.sha(args.index)==args.index_sha256 and
         e.sha(HERE)==c.driver and e.sha(c.s.HERE)==TRACE and e.sha(c.e.HERE)==EVIDENCE,"changed input")
    print_rows(arms,rows)
    print("DONE179NB",n,ctrl.cfg["variant"],*publish(c,n,arms,selected,side,refs,rows,args),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("REJECT179NB",type(exc).__name__,str(exc)[:350],file=sys.stderr,flush=True)
        raise
