"""R179 A/B measurement and writeback audit, only the four R177 development scans.

Use --aux /abs/attempt-dir --sha256 <complete SHA> or --index /abs/selection.json
--sha256 <selection SHA>. A complete dispatch index.json is also accepted.
Optional --source-gt is evaluation only and opens original source Z only after
the frozen model lineage and all observation fields pass. No GPU or training.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace as NS
import zipfile

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENCV_OPENCL_RUNTIME="disabled",
                      OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.dont_write_bytecode=True

import numpy as np

HERE = Path(__file__).absolute()
RUN = "470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537"
READER = "49d21f52ce31123b03b2776fda639cc021a5beebfde5d3ed377a2d1f755f0074"
VISIBLE = "4774b171937c62b1427e95fc1f6ac9965f53b46a7185693c7299ab8d4487d327"
VIEWS = ("b126903bf5f826d0bb873d3ca97cfb57aa3f283af45ae617cf400f28d7f08760" if os.name=="nt" else
         "2c0e275aa9b93e7746ff917d36dce54e5f25be8e4da0443f9df0765f60ea5272")
SEAL = ("bf60dd7f826d0695f5b20e6ea01f88076e26631a8e712c488480a98198ad2389" if os.name=="nt" else
        "34bd85a61f29c998e68eef6c186eb11ee93c2cc18ead20e541c46ea935493f61")
DEV = (24,37,40,106)
ORDER = (22,25,28,4,38,0,8,44,18,40)
SHAPE = (3,504,672)
MAPS = dict(cycle="f4",cycle_valid="?",count="i4",width="u1",rms_mm="f4",angle="f4",
            support_bits="i4",conflict="?")
CORE = ("cycle","cycle_valid","support_bits","width")
VERSION = "R179B-fixed-three-v1"
HIGH = [.001,.5,1.75,2.5,24.001]
SCHEMA = "r179.evidence.1"


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def safe(base,p):
    need(p.is_absolute() and base in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sig(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def raw(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def hashes(arrays):
    return {k:raw(v) for k,v in arrays.items()}


def count(x):
    return int(np.count_nonzero(x))


def avg(x):
    return None if not x.size else float(np.mean(x,dtype=np.float64))


def close(x,y):
    if x is None or y is None:
        return x is y
    return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-9)


def read(p,h):
    b = p.read_bytes()
    need(hashlib.sha256(b).hexdigest()==h,("SHA256",p))
    def unique(pairs):
        q = dict(pairs)
        need(len(pairs)==len(q),"duplicate key")
        return q
    obj = json.loads(b,object_pairs_hook=unique)
    sig(obj)
    return obj


def doc(m,name):
    return read(safe(m.d,m.d/name),m.q["files"][name])


def arrays(m,name,keys):
    path = safe(m.d,m.d/name)
    need(sha(path)==m.q["files"][name],("NPZ SHA",name))
    with zipfile.ZipFile(path) as z:
        need(sorted(z.namelist())==sorted(k+".npy" for k in keys) and
             sum(t.file_size for t in z.infolist()) < 512*(1<<20),"NPZ members")
    with np.load(path,allow_pickle=False) as f:
        data = {k:f[k] for k in keys}
    need(all(v.dtype.kind in "biuf" and np.isfinite(v).all() for v in data.values()),("invalid NPZ",name))
    return data


def module(j,path,h):
    b = safe(j,path).read_bytes()
    need(hashlib.sha256(b).hexdigest()==h,("module",path))
    spec = importlib.util.spec_from_file_location(path.stem,path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(b,str(path),"exec"),mod.__dict__)
    return mod


def context(args):
    v,j = (Path(os.environ[k]) for k in ("V","J"))
    need(__debug__ and v.name=="VRLab" and j.parent==v and j.resolve(strict=True)==j
         and (sys.platform=="linux" or (os.name=="nt" and j.drive.upper()=="D:")),"allocation")
    driver = sha(safe(j,HERE))
    need(driver==os.environ["EVIDENCE179_SHA"],"driver pin")
    base = Path(os.environ.get("R177_ROOT",HERE.parent))
    t = module(j,Path(os.environ.get("RUN177",base/"r177_run.py")),RUN)
    r = module(j,Path(os.environ.get("READOUT178",HERE.with_name("r178_readout.py"))),READER)
    h = module(j,r.HERE.with_name("r178_held.py"),r.HELD)
    h.cv2.setNumThreads(1)
    h.cv2.ocl.setUseOpenCL(False)
    need(t.DEV==DEV and r.DRIVER==RUN and h.SOURCES==ORDER and not set(ORDER)&set(h.TEST),"protocol")
    release = dict(driver=RUN,modules=t.PINS,port=r.PORT,worker=t.WORKER)
    pins = {k:t.PINS[name] for k,name in dict(front="r177_front",motion="r177_motion",
             auxiliary="r179_aux",consensus="r177_consensus").items()}
    return NS(j=j,v=v,r=r,h=h,t=t,pins=pins,release=release,driver=driver,gt=args.source_gt)


def inputs(c,args):
    """An index is a selection, not an authority for any nested digest."""
    if args.aux:
        return [(safe(c.j/"out/R177",args.aux),args.sha256,None)]
    cp = safe(c.j/"out/R178/dispatch",args.index)
    obj = read(cp,args.sha256)
    if obj["schema"]=="r178.selection.1":
        need(cp.name=="selection.json" and obj["approval"] is None,"development selection")
        rows = obj["models"]
    else:
        need(obj["schema"]=="r178.pairs.1" and cp.name=="index.json" and obj["verified"] is True
             and obj["drivers"]=={"R177":RUN},"development index")
        rows = obj["runs"]
    refs = {}
    for item in rows:
        n,N,k = (item[f] for f in ("scan","N","variant"))
        need(n in DEV and N in (3,5,10) and k in ("aux","primary") and
             (k=="primary" or N>3) and (n,N,k) not in refs,"duplicate, wrong arm or scan")
        ref = item["model"]
        p = safe(c.j/f"out/R177/scan{n}-n{N}/{k}",c.j/ref["file"])
        need(p.name=="complete.json" and p.relative_to(c.j).as_posix()==ref["file"],"index model")
        refs[n,N,k] = (p.parent,ref["sha256"])
    jobs = []
    used = set()
    for n,N,k in sorted(refs):
        if k!="aux":
            continue
        keys = ((n,3,"primary"),(n,N,"primary"),(n,N,"aux"))
        need(all(x in refs for x in keys),"missing A/C")
        jobs.append((*refs[keys[2]],tuple(refs[x] for x in keys[:2])))
        used.update(keys)
    need(jobs and used==set(refs),"orphan model or no A/B pair")
    return jobs


def schedule(folder,g):
    n,N=g["scan"],g["N"]
    ids=list(ORDER[:N])
    need(n in DEV and N in (3,5,10) and g["source"]==ids and g["views"]==VIEWS and
         g["seal"]==SEAL and g["strategy"]=="information","unapproved cameras")
    name=f"scan{n}-n{N}.json"
    seal=read(safe(folder,folder/"sealed.json"),SEAL)
    views=read(safe(folder,folder/"views.json"),VIEWS)
    summary=read(safe(folder,folder/"summary.json"),views.pop("graph_summary"))
    need(summary["scans"]==seal["graphs"] and summary["protocol"]==g["protocol"]==sig(views) and
         seal["views"]==VIEWS and seal["graphs"][name]==g["layout"],"graph digest")
    spec=read(safe(folder,folder/name),g["layout"])
    def compact(q):
        def local(seq):
            return [ids.index(x) for x in seq]
        return dict(neighbors=[local(q["chosen"][str(i)]) for i in ids],
                    pairs_by_source=[local(q["pairs_by_source"][str(i)]) for i in ids],
                    directed=[local(x) for x in q["directed"]],closure=[local(x) for x in q["closure"]],
                    da3=[dict(views=local(v["views"]),width=v["width"]) for v in q["da3"]],counts=q["counts"])
    plan=compact(spec["information"])
    third=compact(spec["third_neighbor_diagnostic"]) if N>3 else None
    need(g["protocol"]==spec["protocol"] and g["third"]==third and
         all(g[k]==v for k,v in plan.items()),"changed source graph")


def load_model(c,d,h,arm):
    x = c.r.model(c.j,safe(c.j/"out/R177",d),h,c.h)
    n,N = x.n,x.cfg["N"]
    need(n in DEV and x.cfg==c.t.policy(n,N,arm) and x.q["release"]==c.release and
         x.q["points"]==x.s*504*672 and x.q["motion"]["fraction"]==.70,"model scope")
    need("failure.log" not in x.q["files"] and
         x.q["proof"]["mesh"]["sources"] and all(q["faces"]>0 for q in x.q["proof"]["mesh"]["sources"]),
         "failed or empty model")
    args=doc(x,"manifest.json")["args"]
    need(args["operation"]=="run" and args["scan"]==str(n) and args["views"]==str(N) and
         args["arm"]==arm and (args["trio"]!="None")== (args["parent"]!="None")== (arm=="aux") and
         (args["cold"]!="None")== (N==3) and args["attempt"]=="None","run arguments")
    rawlog=safe(d,d/"events.jsonl").read_bytes()
    need(hashlib.sha256(rawlog).hexdigest()==x.q["files"]["events.jsonl"],"events hash")
    events=[json.loads(line) for line in rawlog.splitlines()]
    stages=[o["stage"] for o in events if o["stage"]!="incidence"]
    expected=["setup"]+(["cached_front"] if arm=="aux" else ["weights","input","front","motion"])
    expected+=["measure_and_solve"]+(["compatibility"] if N==3 else [])
    expected+=["checkpoint","graph","extinction","geometry_checks","optics","appearance_mesh","verified","finish"]
    need(stages==expected and events[-2]["detail"]==dict(count=x.q["points"],field=x.q["proof"]["field_sha"])
         and all(0<=e["elapsed"]<=f["elapsed"]<=x.q["seconds"] for e,f in zip(events,events[1:])),
         "incomplete event log")
    folder=safe(c.j,c.j/"out/views177")
    schedule(folder,x.g)
    if x.obs!=x.g:
        schedule(folder,x.obs)
    _,x.camera = c.r.sources(c.j,c.h,x)
    return x


def lineage(c,d,h,selected):
    b = load_model(c,d,h,"aux")
    n,N = b.n,b.cfg["N"]
    m = doc(b,"manifest.json")["args"]
    parents = b.q["parents"]
    need(set(parents)=={"trio","primary"} and N in (5,10),"two parent receipts")
    links = ((Path(m["trio"]),parents["trio"]),(Path(m["parent"]),parents["primary"]))
    need(selected is None or selected==links,"different selected parents")
    a,l = (load_model(c,p,q,"primary") for p,q in links)
    need(a.cfg["N"]==3 and l.cfg["N"]==N and not a.q["parents"] and not l.q["parents"] and
         a.camera==b.camera==l.camera and l.g==b.obs and a.g==b.g,"wrong A or C")
    c.r.pair(b,a)
    c.r.pair(l,a)
    reg = doc(a,"regression.json")
    syms = {"d","valid","measured","direct","mass","mean","propagated"}
    need(set(reg["same_input"])==syms and set(reg["identical_targets"])=={"z","target","mask"}
         and all(v is True for key in ("same_input","identical_targets") for v in reg[key].values()),
         "A failed same-input regression")
    checks = a.q["proof"]["explicit_regression"]
    need(checks["threshold"]==1.e-5 and 0<=checks["max_rgb"]<=1.e-5 and 0<=checks["max_color"]<=1.e-5 and
         [v["view"] for v in checks["views"]]==["source-0","source-1","source-2","translated"] and
         all(v["points"]==a.q["points"] and v["pairs"]>0 and v["contributors_equal"] and
             v["depth_equal"] and v["alpha_equal"] for v in checks["views"]),
         "trio SH regression")
    return a,b,l


def check_maps(x,N):
    need(set(x)==set(MAPS),"map set")
    for k,dtype in MAPS.items():
        t=x[k]
        need(t.shape==SHAPE and t.dtype==np.dtype(dtype) and np.isfinite(t).all(),("map",k))
    ok,bits,w=x["cycle_valid"],x["support_bits"],x["width"]
    need(bits.min()>=0 and bits.max()<(1<<N) and all(not np.any(bits[i]&(1<<i)) for i in range(3)),
         "foreign camera or self support")
    pop=np.array([i.bit_count() for i in range(1<<N)],np.int32)
    need(np.array_equal(pop[bits],x["count"]) and np.array_equal(bits!=0,ok)
         and np.array_equal((w==5)|(w==7),ok) and not np.any(w[~ok]) and
         not np.any(x["conflict"]&ok),"support/validity")
    need(np.all(np.abs(x["cycle"])<=12.00002) and x["rms_mm"].min()>=0 and
         x["rms_mm"].max()<=.87502 and x["angle"].min()>=0 and x["angle"].max()<=180.0001 and
         all(not np.any(x[k][~ok]) for k in ("cycle","angle","rms_mm")),"invalid measurements")
    return dict(valid=count(ok),major=count(w==7),fill=count(w==5),dismissed_conflict=count(x["conflict"]),
                rms_mm=avg(x["rms_mm"][ok]),angle_deg=avg(x["angle"][ok]),
                count_hist=np.bincount(x["count"][ok],minlength=1).tolist(),
                signatures={k:raw(x[k]) for k in CORE})


def compare_summary(record,actual,means):
    need(set(record)==set(actual),"different summary fields")
    for k,v in actual.items():
        need(close(record[k],v) if k in means else record[k]==v,("difference",k))


def contrast(old,new):
    a,b = old["cycle_valid"],new["cycle_valid"]
    shared = a&b
    use = new["support_bits"]>=8
    dx=(new["cycle"]-old["cycle"])[shared]
    gap=np.abs(dx)
    return dict(original=count(a),original_missing=count(~a),added=count(~a&b),lost=count(a&~b),
                lost_to_conflict=count(a&new["conflict"]),shared=count(shared),changed=count(gap>0),
                unchanged=count(gap==0),abs_change_high_mm=HIGH,
                abs_change_counts=[count((gap>x)&(gap<=y)) for x,y in zip([0.]+HIGH,HIGH)],
                abs_change_mean_mm=avg(gap),signed_change_mean_mm=avg(dx),
                used_auxiliary=count(use),new_with_auxiliary=count(use&~a))


def per_source(old,new,N):
    a,b=old["cycle_valid"],new["cycle_valid"]
    used=new["support_bits"]>=8
    need(not np.any(~a & b & ~used) and not np.any(a & ~b & ~new["conflict"]),"unexplained change")
    rows=[]
    for i,source in enumerate(ORDER[:3]):
        votes={}
        for j in range(3,N):
            m=(new["support_bits"][i]&(1<<j))!=0
            votes[str(ORDER[j])]=dict(support=count(m),added=count(m&~a[i]))
        rows.append(dict(source=source,original=count(a[i]),current=count(b[i]),shared=count(a[i]&b[i]),
            added=count(~a[i]&b[i]),lost_to_conflict=count(a[i]&~b[i]),used_aux=count(used[i]),observers=votes))
    return rows


def check_edges(a,b,N):
    need(set(a["windows"])==set(b["windows"])=={"5","7"},"two windows")
    actual=[]
    for width in (7,5):
        old = {}
        for level,report in ((3,a),(N,b)):
            q=report["windows"][str(width)]
            pairs={(i,j) for i in range(3) for j in range(level) if i!=j}
            closed=pairs|{(j,i) for i,j in pairs}
            edges={(e["i"],e["j"]):e for e in q["edges"]}
            need(set(edges)==closed and len(closed)==q["executed"]==len(q["edges"]) and
                 q["selected"]==len(pairs) and q["failed"]==[e for e in q["edges"] if not e["checked"]],
                 "missing or duplicate reverse edge")
            for (i,j),e in edges.items():
                need((e["src"],e["dst"])==(ORDER[i],ORDER[j]) and e["voting"]==((i,j) in pairs) and
                     0<=e["checked"]<=e["folded"]<=SHAPE[1]*SHAPE[2],"edge provenance")
            need(len(q["views"])==3,"voting origins")
            for i,row in enumerate(q["views"]):
                js = [j for j in range(level) if i!=j]
                need(row["src"]==ORDER[i] and sorted(row["voting"])==sorted(ORDER[j] for j in js)
                     and row["checked"]==sum(edges[i,j]["checked"] for j in js),"camera votes")
            if level==3:
                old=edges
            else:
                need(all(edges[k]==v for k,v in old.items()) and q["aux_checked"]==
                     sum(edges[k]["checked"] for k in pairs if k[1]>=3),"A edge replay")
                need(len(q["original_views"])==3,"replayed view rows")
                for row,ref in zip(q["original_views"],a["windows"][str(width)]["views"]):
                    need(sorted(row["voting"])==sorted(ref["voting"]) and
                         all(row[k]==ref[k] for k in ("src","checked","valid","no_pair","tied")),"A replay")
                actual.extend([[width,i,j] for i,j in closed])
    extra=3*(N-3)
    need(b["edge_checks"]==dict(searches=len(actual),cycles=len(actual),windows=[7,5],planes=49,
         original_per_window=6,additional_per_window=extra,reverse_per_window=extra,actual=sorted(actual)),
         "wrong call set")


def anchors(a,b,w,u):
    """Recompute direct targets. A CUDA reference for old Y is not always archived."""
    old=w["keep"]
    approx=(w["z"].astype(np.float32)*np.exp(w["delta"].astype(np.float32)*np.float32(.001)))*np.float32(1000.)
    tol=np.spacing(approx)*6
    known=np.zeros_like(old)
    y=approx.copy()
    out=[]
    for q,t,obs in (a,b):
        need(set(t)=={"target","mask","z"} and all(v.shape==SHAPE and
             v.dtype==np.dtype("?" if k=="mask" else "f4") and np.isfinite(v).all() for k,v in t.items())
             and t["z"].min()>.01,"target array layout")
        valid=q["cycle_valid"]
        actual=u["z"]*np.float32(1000.)+q["cycle"]
        target=t["target"]
        need(np.array_equal(t["mask"],old|valid) and np.all(target[t["mask"]]>0),"target union")
        protected=old&valid&(target!=actual)
        revised=old&valid&~protected
        additions=valid&~old
        unchanged=~valid|protected
        need(np.array_equal(target[additions],actual[additions]) and
             np.all(np.abs(target[unchanged]-approx[unchanged])<=tol[unchanged]),"direct writeback")
        overlap=known&unchanged
        need(np.array_equal(target[overlap],y[overlap]),"different retained original anchors")
        y[unchanged]=target[unchanged]
        known|=unchanged
        guard=dict(original=count(old),additions=count(additions),protected=count(protected),revised=count(revised))
        need(obs["anchors"]==dict(original=guard["original"],extra=guard["additions"],
             joint=count(old&valid),disagree=guard["protected"],revised=guard["revised"]) and
             obs["direct"]==count(t["mask"]),"guard counts")
        if "guard" in obs:
            need(obs["guard"]==guard,"B guard")
        out.append(dict(actual=actual,valid=valid,protected=protected,revised=revised,
                        addition=additions,applied=additions|revised))
    for v in out:
        gap=np.abs(v["actual"]-y)
        need(np.all(gap[v["protected"]]>2.5) and
             not np.any(v["revised"] & (gap>np.float32(2.5)+np.where(known,0.,tol))),
             "2.5 mm original anchor rule")
        v["boundary_uncertain"]=v["revised"]&~known&(np.abs(gap-2.5)<=tol)
        v["old_exact"]=known&old
    return out


def signed(obj,pins,n,role):
    need(obj["digest"]==sig({k:v for k,v in obj.items() if k!="digest"}) and
         obj["role"]==role and obj["version"]==VERSION and obj["pins"]==pins and
         obj["scan"]==n and obj["source"]==list(ORDER[:3]) and obj["positions"]==math.prod(SHAPE),
         ("receipt role",role))


def reconcile(n,N,pins,w,u,graph,larger,aux,motion,fx,oa,ob,ta,tb,ma,mb):
    signed(fx,pins,n,"A")
    signed(ob,pins,n,"B")
    camera={k:graph[k] for k in ("input","views","protocol","seal","layout")}
    camera["graph"]=sig(graph)
    fixed=dict(camera=camera,front=hashes(w),motion=hashes(u))
    need(fx["fixed"]==fixed and fx["data"]==hashes(ta) and fx["control_receipt"]==sig(motion)
         and fx["prep_receipt"]==sig(oa) and fx["observations"]==oa["current"] and
         fx["direct"]==oa["direct"] and fx["mass"]==oa["mass"] and fx["mean"]==oa["mean"],
         "trio seal or target mismatch")
    control={k:motion[k] for k in ("steps","parameters","fraction","geo","paint","before")}
    need(motion["output"]==fixed["motion"] and motion["steps"]==180 and motion["fraction"]==.70 and
         motion["parameters"]==3024 and motion["source"]==list(ORDER[:3]) and motion["scan"]==n and
         fx["controller"]==ob["controller"]==control,"controller")
    need(oa["source"]==list(ORDER[:3]) and oa["branch"]=="sparse" and oa["third"] is False and
         ob["reference"]==fx["digest"] and ob["source_front"]==fixed["front"] and
         ob["source_input"]==graph["input"] and ob["source_motion"]==fixed["motion"] and
         ob["branch"]=="auxiliary" and ob["observers"]==list(ORDER[3:N]) and
         ob["observer_graph"]==sig(larger) and ob["temporary_depth"]=="D7 center" and
         ob["temporary"]==hashes(aux),"changed trio, extra inputs or graph")
    need(ob["data"]==hashes(tb) and ob["evidence"]==hashes(mb) and
         ob["cache"]==dict(mass=ob["mass"],mean=ob["mean"],zmm=raw(tb["z"]*np.float32(1000.)),
                           ori=raw(np.where(tb["mask"],tb["target"],np.float32(0.)))),"B targets/cache")
    prev={k:mb["original_"+k] for k in MAPS}
    now={k:mb[k] for k in MAPS}
    need(set(mb)==set(MAPS)|{"original_"+k for k in MAPS} and
         hashes(prev)==hashes(ma),"B replay does not reproduce A maps")
    for q,level,ref in ((ma,3,oa["current"]),(prev,3,ob["original"]),(now,N,ob["current"])):
        compare_summary(ref,check_maps(q,level),{"angle_deg","rms_mm"})
    for q,o in ((ma,oa),(now,ob)):
        need(o["d"]==raw(q["cycle"]) and o["valid"]==raw(q["cycle_valid"]) and
             o["measured"]==count(q["cycle_valid"]),"observation codes")
    compare_summary(ob["comparison"],contrast(ma,now),{"abs_change_mean_mm","signed_change_mean_mm"})
    need(per_source(ma,now,N)==ob["by_source"],"per observer counts")
    check_edges(oa,ob,N)
    ga,gb=anchors((ma,ta,oa),(now,tb,ob),w,u)
    return now,ga,gb


def charts(m):
    z = arrays(m,"charts.npz",m.q["front"])
    size=(m.s,*SHAPE[1:])
    layout=dict(K=(m.s,3,3),E=(m.s,4,4),ids=(m.s,),rgb=(*size,3),basis=(m.s,3,*SHAPE[1:]))
    layout.update({k:size for k in ("z","conf","delta","keep","low","high","center")})
    need(set(z)==set(layout) and all(z[k].shape==v for k,v in layout.items()) and
         z["ids"].dtype==np.int64 and z["rgb"].dtype==np.uint8 and z["z"].min()>.01 and
         -24<=z["low"].min()<=z["low"].max()<=0<=z["high"].min()<=z["high"].max()<=24 and
         np.all(z["delta"][~z["keep"]]==0) and np.max(np.abs(z["basis"]))<=15.90001,"chart bounds")
    need(hashes(z)==m.q["front"] and np.array_equal(z["ids"],np.arange(m.s)) and
         z["center"].shape==(m.s,*SHAPE[1:]) and z["center"].min()>.01 and
         z["keep"].dtype==np.bool_,"frozen camera charts")
    return z


GEO=dict(xyz=(3,),quat=(4,),scale=(2,),reference=(),axis=(2,))


def field_link(m,w,t):
    """Check stored ordered world centres against the post-solve Z, never a re-fit."""
    geo=arrays(m,"Pile/geometry.npz",GEO)
    h=hashlib.sha256()
    xyzqs=hashlib.sha256()
    for name,tail in GEO.items():
        v=np.ascontiguousarray(geo[name])
        need(v.shape==(math.prod(SHAPE),*tail) and v.dtype==np.float32,"geometry shape")
        h.update(name.encode())
        h.update(str((v.dtype.str,v.shape)).encode())
        h.update(memoryview(v).cast("B"))
        if name in ("xyz","quat","scale"):
            xyzqs.update(memoryview(v).cast("B"))
    optics=doc(m,"optics.json")
    need(h.hexdigest()==m.q["proof"]["digest"] and geo["scale"].min()>0 and
         geo["reference"].min()>0 and 0<=geo["axis"].min()<=geo["axis"].max()<=np.float32(.86) and
         optics["rate"]["geom"]==xyzqs.hexdigest() and optics["backend"]=="r168_pair15.custom" and
         optics["hash"]==raw(geo["axis"].T) and optics["frequency"]["fingerprint"]==raw(geo["reference"])
         and [o["iteration"] for o in optics["trace"]]==[0,1,4,8,16,24,32,40,48]
         and [(r["view"],r["scale"]) for r in optics["checks"]]==[(i,s) for i in ORDER[:3] for s in (1,-3,3)]
         and all(r["error"]==r["invalid"]==0 for r in optics["checks"]),"optics/geometry mismatch")
    y,x=np.indices(SHAPE[1:],dtype=np.float64)
    uv=np.stack([x,y,np.ones_like(y)],axis=-1)
    rows=[]
    for i,cam in enumerate(ORDER[:3]):
        k,e=w["K"][i].astype("f8"),w["E"][i].astype("f8")
        est=(uv@np.linalg.inv(k).T*t["z"][i,...,None]-e[:3,3])@e[:3,:3]
        xyz=geo["xyz"].reshape(*SHAPE,3)[i]
        err=np.linalg.norm(xyz-est,axis=-1)*1000.
        need(err.max()<=.005,("XYZ vs written Z",cam,float(err.max())))
        rows.append(dict(camera=cam,points=int(err.size),max_mm=float(err.max()),mean_mm=avg(err)))
    return dict(geometry=h.hexdigest(),ordered_base=xyzqs.hexdigest(),xyz_tolerance_mm=.005,by_camera=rows)


def frozen(c,a,b,l):
    n,N=a.n,l.cfg["N"]
    large=charts(l)
    aux={k:large[k][3:].copy() for k in ("K","E","center")}
    del large
    w=charts(a)
    u=arrays(a,"movement.npz",("z","delta"))
    need(all(v.shape==SHAPE and v.dtype==np.float32 for v in u.values()) and u["z"].min()>.01
         and np.all(u["delta"]>=w["low"]) and np.all(u["delta"]<=w["high"])
         and np.array_equal(u["z"],w["center"].astype("f4")+np.float32(.001)*u["delta"]),
         "trio movement")
    ma=arrays(a,"evidence.npz",MAPS)
    mb=arrays(b,"evidence.npz",list(MAPS)+["original_"+k for k in MAPS])
    ta,tb=(arrays(x,"targets.npz",("z","mask","target")) for x in (a,b))
    oa,ob=(doc(x,"observations.json") for x in (a,b))
    fx=doc(a,"fixed.json")
    now,ga,gb=reconcile(n,N,c.pins,w,u,a.g,l.g,aux,a.q["motion"],fx,oa,ob,ta,tb,ma,mb)
    med,links=[],{}
    for tag,x,t in (("A",a,ta),("B",b,tb)):
        links[tag]=field_link(x,w,t)
        m=arrays(x,"Pile/median.npz",("K","E","z"))
        need(np.array_equal(m["K"],w["K"]) and np.array_equal(m["E"],w["E"]) and
             m["z"].shape==SHAPE and np.all(m["z"]>=0) and
             [raw(z) for z in m["z"]]==[v["sha"]["z"] for v in x.q["proof"]["mesh"]["projections"]],
             "frozen render camera or Z")
        med.append(m["z"])
    return NS(n=n,N=N,old=w["keep"],ma=ma,mb=now,ta=ta,tb=tb,ga=ga,gb=gb,
              med=med,oa=oa,ob=ob,fx=fx,field_link=links)


def view(data,i):
    return {k:x[i] for k,x in data.items()}


def delta_stats(x):
    return dict(n=len(x),mean_signed_mm=avg(x),mean_abs_mm=avg(np.abs(x)),
        p95_abs_mm=float(np.quantile(np.abs(x),.95)) if len(x) else None,
        max_abs_mm=float(np.max(np.abs(x))) if len(x) else None)


def regions(old,a,b,ga,gb):
    before,after=a["cycle_valid"],b["cycle_valid"]
    shared=before&after
    changed=shared&(a["cycle"]!=b["cycle"])
    used=b["support_bits"]>=8
    extra_only=used&((b["support_bits"]&7)==0)
    primary=dict(added=~before&after,lost_to_conflict=before&~after,
        shared_changed=changed,shared_unchanged=shared&~changed,both_missing=~before&~after)
    need(np.all(sum(x.astype("u1") for x in primary.values())==1),"transition coverage")
    return dict(all=np.ones_like(old),**primary,prior_anchor=old,prior_missing=~old,
        added_old_anchor=primary["added"]&old,added_no_anchor=primary["added"]&~old,
        added_revised=primary["added"]&gb["revised"],added_protected=primary["added"]&gb["protected"],
        lost_old_anchor=primary["lost_to_conflict"]&old,lost_no_anchor=primary["lost_to_conflict"]&~old,
        shared_changed_applied=changed&gb["applied"],shared_changed_protected=changed&gb["protected"],
        shared_changed_no_extra=changed&~used,shared_changed_extra=changed&used,
        A_protected_B_revised=old&shared&ga["protected"]&gb["revised"],
        A_revised_B_protected=old&shared&ga["revised"]&gb["protected"],
        prior_conflict=a["conflict"],current_conflict=b["conflict"],
        extra_support=used,extra_only=extra_only,mixed_support=used&~extra_only,
        extra_applied=used&gb["applied"],extra_protected=used&gb["protected"],
        shared_changed_gt175=changed&(np.abs(a["cycle"]-b["cycle"])>1.75),
        B_added_direct=gb["addition"],B_protected=gb["protected"],B_revised=gb["revised"],
        B_changed_guard=old&shared&(ga["protected"]!=gb["protected"]),
        B_direct_gain=~(old|before)&after,B_direct_loss=before&~(old|after))


def transition(old,a,b,ga,gb,ta,tb):
    shared=a["cycle_valid"]&b["cycle_valid"]
    common=ta["mask"]&tb["mask"]
    both=shared&old
    return dict(**contrast(a,b),rays=int(old.size),current=count(b["cycle_valid"]),
        current_missing=count(~b["cycle_valid"]),old_conflict=count(a["conflict"]),
        new_conflict=count(b["conflict"]),old_anchor=count(old),old_anchor_missing=count(~old),
        shared_delta=delta_stats((b["cycle"]-a["cycle"])[shared]),
        old_depth_target_available=count(ga["old_exact"]),
        guard_both_observed=count(both),guard_to_protect=count(both&~ga["protected"]&gb["protected"]),
        guard_to_accept=count(both&ga["protected"]&~gb["protected"]),
        direct_A=count(ta["mask"]),direct_B=count(tb["mask"]),direct_shared=count(common),
        direct_gained=count(~ta["mask"]&tb["mask"]),direct_lost=count(ta["mask"]&~tb["mask"]),
        direct_changed=count(common&(ta["target"]!=tb["target"])),
        direct_delta=delta_stats((tb["target"]-ta["target"])[common]),
        update_delta=delta_stats(((tb["z"]-ta["z"])*1000.).ravel()),
        auxiliary_applied=count((b["support_bits"]>=8)&gb["applied"]),
        auxiliary_protected=count((b["support_bits"]>=8)&gb["protected"]),
        **{k+"_"+key:count(g[key]) for k,g in (("A",ga),("B",gb))
           for key in ("addition","protected","revised","boundary_uncertain","applied")})


def measure_gt(truth,region,za,zb,va,vb,distances=None):
    use=region&(truth>0)
    a,b=va&use,vb&use
    common=a&b
    fields=dict(gt=count(use),original_available=count(a),current_available=count(b),paired=count(common))
    da,db=(np.abs(za.astype("f8")-truth),np.abs(zb.astype("f8")-truth)) if distances is None else distances
    for mm in (1,5):
        ha,hb=a&(da<=mm),b&(db<=mm)
        fixes=count(common&~ha&hb)
        harms=count(common&ha&~hb)
        gain=count(hb&~a)
        loss=count(ha&~b)
        need(count(hb)-count(ha)==fixes-harms+gain-loss,"GT accounting")
        fields.update({f"{k}_{mm}mm":v for k,v in dict(A_hit=count(ha),B_hit=count(hb),
            fixed_common=fixes,harmed_common=harms,filled_hit=gain,lost_hit=loss,
            wrong_to_right=fixes+gain,right_to_wrong=harms+loss,net=count(hb)-count(ha)).items()})
    for tag,ok,dist in (("A",a,da),("B",b,db)):
        for cap in (20,200):
            fields[f"{tag}_sum_L{cap}"]=float(np.minimum(dist[ok],cap).sum()+(fields["gt"]-count(ok))*cap)
    return fields


def native_gt(buf,rec):
    need(len(buf)==rec["size"]==7680016 and buf[:16]==b"Pf\n1600 1200\n-1\n" and
         hashlib.sha256(buf).hexdigest()==rec["sha256"],"source PFM identity")
    z=np.frombuffer(buf,"<f4",offset=16).reshape(1200,1600)[::-1]
    need(np.isfinite(z).all() and count(z>0)==rec["positive"]>0,"source Z support")
    y=((2*np.arange(504)+1)*1200)//(2*504)
    x=((2*np.arange(672)+1)*1600)//(2*672)
    return z[np.ix_(y,x)].copy()


def source_truth(c,n):
    """No source Z or mask is opened before both models' evidence is frozen and verified."""
    v=module(c.j,c.r.HERE.with_name("r178_visibility.py"),VISIBLE)
    p=safe(c.j,c.j/"data/held178/held178.json")
    if not p.is_file():
        p=safe(c.v,c.v/"held178.json")
    m=v.Evaluation(c.h,NS(j=c.j,db=c.h._catalog(p)),n)
    m.check()
    result=[]
    with zipfile.ZipFile(m.path) as archive:
        for i,name in enumerate(m.group["members"][:3]):
            rec=m.m["files"][name]
            need(rec["scan"]==n and rec["camera"]==ORDER[i],"source PFM order")
            result.append(native_gt(archive.read(name),rec))
    m.check()
    return result,dict(manifest=v.PIN,camera=m.group["camera_sha256"],source=list(ORDER[:3]),
                       software=VISIBLE,view_manifest=c.h.MANIFEST,proof=m.identity())


def scored_rows(s,i,truth,parts,ga,gb,ta,tb):
    """GT only for scoring on an independently fixed support."""
    za,zb=(z[i].astype("f8")*1000. for z in s.med)
    full=parts["all"]
    stages=(
        ("measurement",ga["actual"],gb["actual"],ga["valid"],gb["valid"]),
        ("direct",ta["target"],tb["target"],ta["mask"],tb["mask"]),
        ("writeback",ta["z"].astype("f8")*1000.,tb["z"].astype("f8")*1000.,full,full),
        ("median",za,zb,s.med[0][i]>.01,s.med[1][i]>.01))
    for label,x,y,a,b in stages:
        err=(np.abs(x.astype("f8")-truth),np.abs(y.astype("f8")-truth))
        for key,mask in parts.items():
            yield label,key,dict(pixels=count(mask),**measure_gt(truth,mask,x,y,a,b,err))


def gt_finish(rows):
    for row in rows:
        d=row["gt"]
        row["unknown"]=row["pixels"]-d
        for w in ("A","B"):
            for t in (1,5):
                row[f"{w}_pct_{t}mm"]=row[f"{w}_hit_{t}mm"]*100./d if d else None
            for cap in (20,200):
                row[f"{w}_L{cap}_mm"]=row[f"{w}_sum_L{cap}"]/d if d else None
    return rows


def stages_and_totals(s,truth):
    rows,merged=[],{}
    for i,cam in enumerate(ORDER[:3]):
        old=s.old[i]
        a,b,ga,gb,ta,tb=(view(t,i) for t in (s.ma,s.mb,s.ga,s.gb,s.ta,s.tb))
        parts=regions(old,a,b,ga,gb)
        values=(scored_rows(s,i,truth[i],parts,ga,gb,ta,tb) if truth is not None else
                (("support",k,dict(pixels=count(m))) for k,m in parts.items()))
        for label,key,payload in values:
            rows.append(dict(scan=s.n,N=s.N,camera=cam,stage=label,region=key,**payload))
            group=merged.setdefault((label,key),{})
            for k,v in payload.items():
                group[k]=group.get(k,0)+v
    for (label,key),data in merged.items():
        rows.append(dict(scan=s.n,N=s.N,camera="all",stage=label,region=key,**data))
        if key=="all":
            for metric,v in data.items():
                terms=[merged[label,k][metric] for k in
                       ("added","lost_to_conflict","shared_changed","shared_unchanged","both_missing")]
                need(close(sum(terms),v),("partition mismatch",label,metric))
    return gt_finish(rows) if truth is not None else rows


def old_anchor_scores(s,truth):
    """Effect of the guard itself, restricted to rejected observations.

    Baseline is a hypothetical unconditional acceptance of the measured
    candidate. The retained old Z is directly saved in targets.npz.
    """
    rows=[]
    if truth is None:
        return rows
    for arm,g,t in (("A",s.ga,s.ta),("B",s.gb,s.tb)):
        total={}
        for i,cam in enumerate(ORDER[:3]):
            cut=g["protected"][i]
            values=measure_gt(truth[i],cut,g["actual"][i],t["target"][i],cut,cut)
            data=dict(pixels=count(cut),gt=values["gt"])
            for mm in (1,5):
                for k,v in (("candidate_hit","A_hit"),("retained_hit","B_hit"),
                            ("saved_by_guard","fixed_common"),("missed_by_guard","harmed_common")):
                    data[f"{k}_{mm}mm"]=values[f"{v}_{mm}mm"]
            rows.append(dict(scan=s.n,N=s.N,camera=cam,arm=arm,**data))
            for k,v in data.items():
                total[k]=total.get(k,0)+v
        rows.append(dict(scan=s.n,N=s.N,camera="all",arm=arm,**total))
    return rows


def tabulate(s,truth):
    rows=[]
    for i,cam in enumerate((*ORDER[:3],"all")):
        fields=(s.ma,s.mb,s.ga,s.gb,s.ta,s.tb)
        old=s.old
        if cam!="all":
            fields=tuple(view(x,i) for x in fields)
            old=old[i]
        a,b=fields[:2]
        row=dict(scan=s.n,N=s.N,camera=cam,**transition(old,*fields))
        for arm,v in (("A",a),("B",b)):
            valid=v["cycle_valid"]
            row.update({arm+"_major":count(v["width"]==7),arm+"_fill":count(v["width"]==5),
                 arm+"_support_hist":np.bincount(v["count"][valid],minlength=1).tolist(),
                 arm+"_angle_deg":avg(v["angle"][valid]),arm+"_rms_mm":avg(v["rms_mm"][valid])})
        need(row["original"]==row["shared"]+row["lost"] and row["current"]==row["shared"]+row["added"]
             and row["changed"]==sum(row["abs_change_counts"])
             and row["used_auxiliary"]==row["auxiliary_applied"]+row["auxiliary_protected"]
             and row["direct_B"]==row["old_anchor"]+row["B_addition"],"conservation")
        rows.append(row)
    for field,v in rows[-1].items():
        if type(v) is int and field not in ("scan","N"):
            need(v==sum(row[field] for row in rows[:-1]),field)
    return rows,stages_and_totals(s,truth),old_anchor_scores(s,truth)


def observer_rows(s):
    rows=[]
    for i,cam in enumerate(ORDER[:3]):
        q=s.ob["by_source"][i]
        for j in range(3,s.N):
            mask=(s.mb["support_bits"][i]&(1<<j))!=0
            rows.append(dict(scan=s.n,N=s.N,camera=cam,observer=ORDER[j],
                **q["observers"][str(ORDER[j])],
                applied=count(mask&s.gb["applied"][i]),protected=count(mask&s.gb["protected"][i]),
                major=count(mask&(s.mb["width"][i]==7)),fill=count(mask&(s.mb["width"][i]==5))))
    return rows


def raw_edges(s):
    rows=[]
    for arm,obj in (("A",s.oa),("B",s.ob)):
        for width,q in obj["windows"].items():
            rows.extend(dict(scan=s.n,N=s.N,arm=arm,window=int(width),**e) for e in q["edges"])
    return rows


def audit(c,job):
    a,b,l=lineage(c,*job)
    s=frozen(c,a,b,l)
    truth,refs=source_truth(c,s.n) if c.gt else (None,None)
    if c.gt:
        need(refs["camera"]==a.camera,"GT camera mismatch")
    counts,parts,guard=tabulate(s,truth)
    stamps={}
    for tag,m in (("A",a),("B",b),("C",l)):
        need(c.r.pinned(m.d,m.stamp["complete"])==m.q,"changed product during audit")
        stamps[tag]=dict(m.stamp,files={k:v for k,v in m.q["files"].items() if k in (
            "charts.npz","movement.npz","targets.npz","evidence.npz","graph.json","observers.json",
            "observations.json","fixed.json","Pile/median.npz","motion.json","regression.json")})
    for tag,obj in (("A",s.oa),("B",s.ob)):
        need(0<=obj["propagated"]<=s.old.size-obj["direct"]+1,("mass range",tag))
    return dict(scan=s.n,N=s.N,receipts=stamps,source_gt=refs,source_ids=list(ORDER[:3]),
        observer_ids=list(ORDER[3:s.N]),fixed=s.fx,field_link=s.field_link,original=s.oa,auxiliary=s.ob,counts=counts,
        observers=observer_rows(s),edges=raw_edges(s),regions=parts,guard=guard)


def flat(row):
    out={}
    for k,v in row.items():
        if isinstance(v,dict):
            out.update({k+"_"+key:value for key,value in v.items()})
        else:
            out[k]=json.dumps(v,separators=(",",":")) if isinstance(v,list) else v
    return out


def put(p,obj):
    with p.open("xb") as f:
        f.write((json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
        f.flush()
        os.fsync(f.fileno())


def publish(c,obj):
    d=safe(c.j,c.j/f"out/R179/evidence/{time.time_ns()}")
    d.mkdir(exist_ok=False,parents=True)
    put(d/"audit.json",obj)
    for table in ("counts","edges","observers","regions","guard"):
        data=[flat(row) for scan in obj["jobs"] for row in scan[table]]
        if not data:
            continue
        with (d/(table+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
            f.flush()
            os.fsync(f.fileno())
    seal=d/"complete.json"
    put(seal,dict(schema=SCHEMA,driver=c.driver,input=obj["input"],source_gt=c.gt,
        pairs=[[q["scan"],q["N"]] for q in obj["jobs"]],files=c.r.files(d)))
    return d,sha(seal)


def preview(q):
    x=q["counts"][-1]
    print("EVIDENCE179",q["scan"],q["N"],"A/B",x["original"],x["current"],
        "gain/lost",x["added"],x["lost"],"changed",x["changed"],"extra",x["used_auxiliary"],
        "Badd/protect/revise",x["B_addition"],x["B_protected"],x["B_revised"],flush=True)
    if q["source_gt"]:
        for r in q["regions"]:
            if r["camera"]=="all" and (r["region"]=="all" or
                r["stage"]=="writeback" and r["region"] in ("added","shared_changed","lost_to_conflict","B_protected")):
                print("GT179",r["stage"],r["region"],"gt",r["gt"],"1mm +/-",r["wrong_to_right_1mm"],
                      r["right_to_wrong_1mm"],"net1/5",r["net_1mm"],r["net_5mm"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--aux",type=Path,help="absolute sealed R177 aux attempt for a development scan")
    g.add_argument("--index",type=Path,help="absolute R178 dispatch selection.json or index.json with DEV aux")
    p.add_argument("--sha256",required=True,help="trusted SHA256 of B complete.json or selection/index")
    p.add_argument("--source-gt",action="store_true",help="compare against independent source Z after freeze")
    args=p.parse_args()
    need(re.fullmatch(r"[0-9a-f]{64}",args.sha256),"expected lowercase SHA256")
    c=context(args)
    jobs=inputs(c,args)
    digest=args.aux/"complete.json" if args.aux else args.index
    obj=dict(schema=SCHEMA,driver=c.driver,reader=READER,held=c.r.HELD,views=VIEWS,seal=SEAL,
        input=dict(path=str(digest),sha256=args.sha256),source_gt=c.gt,
        scope="development only, source support, no holdout inference or retraining",
        rules=dict(gt="axial mm at floor((i+0.5)*native/work), valid > 0, misses pay full cap",
            stages=["measurement","direct","writeback","median"],hit_mm=[1,5],inclusive=True,
            guard="accept absolute gap <= 2.5 mm, CPU prior tolerance 6 float32 ULP when unavailable",
            exclusive=["added","lost_to_conflict","shared_changed","shared_unchanged","both_missing"],
            caveats=["Other partitions may overlap. Multiple observers may support one result.",
                     "Replay of recorded statistics only. No per-edge displacement maps or solver cache arrays.",
                     "GT is never an input to either model. This is source-view, not held-view evaluation."]),
        jobs=[])
    for job in jobs:
        result=audit(c,job)
        obj["jobs"].append(result)
        preview(result)
    need(sha(digest)==args.sha256 and sha(HERE)==c.driver,"input or driver drift")
    print("DONE179E",*publish(c,obj),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as e:
        print("REJECT179E",type(e).__name__,str(e)[:500],file=sys.stderr,flush=True)
        raise SystemExit(2)
