"""R186. Read-only R176 Pile cold source, immutable light-weight CPU scores.

Run on tab 4 with V and J set, PYTHONPATH=$J/lib, EVAL175 pointing to the
original DTUeval 45b4fec eval.py.  Python -Bu r186_stability.py run --workers 3
or audit / summary.  Optional source paths RESCORE176 BENCH176 UNIFIED175 OREAD.
The original 11 results are verified against their archived progress digest.
Only score missing meshes. No rendering or training. No mutations to R176.
"""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import runpy
import shutil
import statistics as stats
import subprocess
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).absolute()
V = Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab")
J = V / "r173-2915348"
BASE = J / "out/R176/main"
COLD = BASE / "Pile/cold"
FIRST = BASE / "rescore/Pile"
PREFIX = FIRST / "sessions/1798557196544859202/progress.json"
PREV_SHA = "9565c74b7e65f80a809d7a6139f5430be8a9fbfc148e23da7fbdfcac2a1ff7c6"
ROOT = J / "out/R186/stability"
PINS = {
    "RESCORE176": ("r176_rescore.py", "1dc54605a6f30db08c073af24488924028a7afa2bf42a28a560a1de89cc3aed9"),
    "BENCH176": ("r176_bench.py", "04a358ff3d604de0cf9099b92d0db935fc11a6c9dfb0f80c386cf161469ca957"),
    "UNIFIED175": ("r175_unified.py", "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"),
    "OREAD": ("r175_official_read.py", "3051d893000e68a5889b2ec9a976979e076e883cc06e12bebc5467dfff4d30cb"),
}

def need(x, msg):
    if not x:
        raise ValueError(str(msg))

def safe(p):
    p = Path(p)
    need(p.is_absolute() and V in p.parents and p == p.resolve() and not p.is_symlink(), p)
    return p

def sha(p):
    h = hashlib.sha256()
    with safe(p).open("rb") as f:
        for block in iter(lambda:f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()

def read(p):
    return json.loads(safe(p).read_bytes())

def publish(p, obj):
    p = safe(p)
    data = obj if isinstance(obj,bytes) else (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if not p.exists():
        tmp = safe(p.with_name(p.name+".tmp-"+str(time.time_ns())))
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp,p)
        tmp.unlink()
    need(p.read_bytes()==data,("immutable output drift",p))
    return sha(p)

def pinned(k):
    name,pin = PINS[k]
    candidates = [HERE.with_name(name),J/"src"/name]
    if k in os.environ:
        candidates.insert(0,Path(os.environ[k]))
    def files():
        yield from candidates
        yield from (J/"src").rglob("*"+name.split(".")[0]+"*.py")
    for f in files():
        if f.is_file() and sha(f)==pin:
            data = f.read_bytes()
            need(hashlib.sha256(data).hexdigest()==pin,k)
            os.environ[k] = str(f)
            mod = ModuleType(f.stem)
            mod.__file__ = str(f)
            exec(compile(data,str(f),"exec"),mod.__dict__)
            return mod
    raise ValueError(("missing pinned program",k,name,pin))

def env():
    need(__debug__ and sys.platform=="linux" and Path(os.environ["V"])==V and
         Path(os.environ["J"])==J and V.resolve()==V and safe(J).is_dir(),"tab 4 workspace")
    safe(HERE)
    safe(ROOT).mkdir(parents=True,exist_ok=True)
    scratch = safe(ROOT/"tmp")
    scratch.mkdir(exist_ok=True)
    for k in ("HOME","TMPDIR","TEMP","TMP","XDG_CACHE_HOME","MPLCONFIGDIR",
              "JOBLIB_TEMP_FOLDER","CUDA_CACHE_PATH","TORCH_HOME"):
        os.environ[k] = str(scratch)
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      LOKY_MAX_CPU_COUNT="2",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="",
                      PYTHONDONTWRITEBYTECODE="1")
    mp.set_start_method("fork",force=True)

def context():
    need(sha(PREFIX)==PREV_SHA,"R176 progress digest")
    pre = read(PREFIX)
    plan = pre["plan"]
    rr,b,u,o = [pinned(k) for k in PINS]
    label = BASE/"identity.json"
    cohort = read(label)
    ids = cohort["ids"]
    need(pre["cold_jobs"]==45 and pre["method"]=="Pile" and len(pre["scores"])==len(pre["sources"])==11
         and plan["mode"]=="cold" and plan["cohort"]=="main" and plan["identity_sha"]==sha(label)
         and plan["driver"]==PINS["RESCORE176"][1] and plan["benchmark"]==ids["benchmark"]==rr.BENCH
         and plan["worker"]==ids["worker"]==rr.WORKER and plan["unified"]==rr.UNIFIED
         and plan["official"]==rr.OREAD and plan["inputs"]==ids["inputs"]==b.input_seal(J)
         and ids["run_env"]==sha(J/"run.env") and ids["protocol"]==b.PROTOCOL and ids["precompiled"]
         and plan["seed"]==u.SEED==23 and plan["workers"]==u.WORKERS==2,"original run mismatch")
    script = safe(os.environ.get("EVAL175",str(J/"src/dtueval-45b4fecbe02e8333f6653c6b655c3160eb8404a4/eval.py")))
    need(sha(script)==plan["evaluator"]==u.EVALUATOR,"DTU evaluator")
    worker = safe(read(Path(read(COLD/"records/scan24-r1.json")["attempt"])/"status.json")["command"][2])
    need(sha(worker)==rr.WORKER,"worker")
    return NS(rr=rr,b=b,u=u,o=o,pre=pre,plan=plan,base=BASE,j=J,worker=worker,script=script,
              ids=ids,gpu=cohort["gpu"],sw=pre["versions"],gt=J/"data/dtu_mesh_eval")

def score_values(c,row,metrics,risk,trace):
    n = row["scan"]
    x = metrics["inputs"]
    names = (f"ObsMask/ObsMask{n}_10.mat",f"ObsMask/Plane{n}.mat",f"Points/stl/stl{n:03d}_total.ply")
    need(x["mesh"]==row["data"]["mesh_sha"] and x["evaluator"]==c.u.EVALUATOR and x["scan"]==n
         and (x["seed"],x["metres_to_mm"],x["density_mm"],x["patch_mm"],x["truncation_mm"])==(23,1000.,.2,60.,20.)
         and len(x["truth"])==3 and c.o.data_signature({k:x["truth"][Path(k).name] for k in names})==c.o.DATA[n][1]
         and trace["worker_count"]==2 and trace["versions"]==c.sw and trace["inputs"]==x
         and trace["adapter_sha256"]==c.rr.UNIFIED and trace["mode"]=="official"
         and all(len(trace[k]["sha256"])==64 for k in c.u.ARRAYS),"DTU inputs or array traces")
    a,z,cd = [metrics[k] for k in ("accuracy_mm","completeness_mm","chamfer_mm")]
    need(0<=a<20 and 0<=z<20 and abs(cd-(a+z)/2)<1e-10 and abs(cd-risk["keep"])<1e-10,"CD")
    for k in ("F1","F5"):
        p,r = risk["d2s_"+k],risk["s2d_"+k]
        need(0<=p<=100 and 0<=r<=100 and abs(risk[k]-2*p*r/max(p+r,1e-10))<1e-9,"F1")
    return dict(scan=n,repeat=row["repeat"],mesh_sha=x["mesh"],CD=cd,A=a,C=z,F1=risk["F1"],F5=risk["F5"])

def prior(c,row,src,i):
    key = c.b.key(row)
    cp = safe(FIRST/"jobs"/key/"complete.json")
    proof = c.pre["sources"][i]
    need(proof["job"]==key and str(cp)==proof["score_receipt"] and sha(cp)==proof["score_sha"],key)
    rec = read(cp)
    wd = safe(rec["attempt"])
    need(wd.parent==cp.parent and sha(wd/"complete.json")==proof["score_sha"]
         and rec["request"]==c.rr.request(c,"Pile",row,src,c.sw),"old score identity")
    # The archived visualization PLY files are not needed to verify the signed metrics.
    for f in ("result.json","request.json","output/risk.json","output/metrics.json","output/dtueval-trace.json"):
        need(sha(wd/f)==rec["files"][f],f)
    x = read(wd/"result.json")
    trace = read(wd/"output/dtueval-trace.json")
    need(x==rec["result"] and x["score"]==read(wd/"output/metrics.json")
         and x["row"]==read(wd/"output/risk.json") and x["world_sha"]==src["mesh_sha"]
         and trace["metrics_sha256"]==proof["metrics_sha"],"archived metadata")
    m = score_values(c,row,x["score"],x["row"],trace)
    need(c.pre["scores"][i]==simple(m),"archived score")
    return dict(**m,source="R176",receipt=str(cp),receipt_sha=proof["score_sha"])

def simple(m):
    return dict(scan=m["scan"],repeat=m["repeat"],mesh_sha=m["mesh_sha"],cd_mm=m["CD"])

def child(key):
    c=context()
    need(key in [c.b.key(x) for x in c.b.jobs("Pile","cold")[11:]],key)
    row=read(COLD/"records"/(key+".json"))
    need(c.b.key(row)==key,key)
    src=c.rr.origin(c,"Pile",row)
    n=row["scan"]
    mesh=safe(src["mesh"])
    need(sha(mesh)==src["mesh_sha"],mesh)
    sw=c.u.versions(False)
    c.rr.versions_check(sw,c.sw)
    need(c.o.gt_signature(J,n)==c.o.DATA[n][1],"GT")
    unit=c.u.units(mesh,c.gt,n)
    need(unit["vertices"]==row["data"]["vertices"] and unit["faces"]>0,"surface")
    d=safe(ROOT/key)
    wd=safe(d/("attempt-"+str(time.time_ns())))
    wd.mkdir(parents=True)
    start=time.monotonic()
    origin=runpy.run_path
    trace={}
    def observed(*args,**kwargs):
        need(args==(str(c.script),) and kwargs=={"run_name":"__main__"} and not trace,"entry")
        z=origin(*args,**kwargs)
        trace.update({k:c.u.fingerprint(z[k]) for k in c.u.ARRAYS})
        trace["raw_sample_count"]=len(z["data_pcd"])
        trace["risk"]=c.u.directions(z)
        return z
    import open3d as o3d
    def omit(path,*args,**kwargs):
        need(Path(path) in {wd/f"vis_{n:03d}_{k}.ply" for k in ("d2s","s2d")},"unexpected visualization")
        return True
    temp=wd/"mesh-in-dtu-mm.ply"
    try:
        with patch.object(runpy,"run_path",observed),patch.object(o3d.io,"write_point_cloud",omit):
            metrics=c.u.evaluate(mesh,c.gt,c.script,n,wd,2,seed=23)
        need(sha(mesh)==src["mesh_sha"] and sha(c.script)==c.u.EVALUATOR,"source drift")
        risk=trace.pop("risk")
        trace.update(worker_count=2,inputs=metrics["inputs"],adapter_sha256=c.rr.UNIFIED,
                     versions=sw,mode="official",metrics_sha256=sha(wd/"metrics.json"),
                     visualization="not written",mm_mesh_sha=sha(temp))
        r=score_values(c,row,metrics,risk,trace)
        rec=dict(driver=sha(HERE),source=src,key=key,score=metrics,row=r,risk=risk,trace=trace,units=unit,
                 prefix=PREV_SHA,seconds=time.monotonic()-start,attempt=str(wd))
        publish(wd/"result.json",rec)
        os.link(wd/"result.json",safe(d/"complete.json"))
        print("SCORED",key,r["CD"],r["F1"],r["F5"],flush=True)
    finally:
        if temp.exists() and safe(temp).parent==wd:
            temp.unlink()

def score_job(key,lock):
    path=safe(ROOT/key)
    path.mkdir(exist_ok=True)
    need(shutil.disk_usage(ROOT).free>320*1024**2,"space below 320 MiB")
    log=safe(path/("score-"+str(time.time_ns())+".log"))
    with log.open("xb") as f:
        code=subprocess.call([sys.executable,"-Bu",str(HERE),"worker",key],stdin=subprocess.DEVNULL,
            stdout=f,stderr=f,pass_fds=(lock,))
    if code:
        print("FAILED",key,code,log,log.read_bytes()[-850:].decode(errors="replace"),flush=True)
    return code

def new_score(c,row,src):
    key=c.b.key(row)
    cp=safe(ROOT/key/"complete.json")
    x=read(cp)
    attempt=safe(x["attempt"])
    need(x["driver"]==sha(HERE) and x["source"]==src and x["key"]==key and x["prefix"]==PREV_SHA
         and attempt.parent==cp.parent and sha(attempt/"result.json")==sha(cp)
         and sha(attempt/"metrics.json")==x["trace"]["metrics_sha256"]
         and read(attempt/"metrics.json")==x["score"],"new score receipt")
    r=score_values(c,row,x["score"],x["risk"],x["trace"])
    need(x["row"]==r,"score drift")
    return dict(**r,source="R186",receipt=str(cp),receipt_sha=sha(cp))

def table(name,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return publish(ROOT/name,f.getvalue().encode())

def aggregate(items):
    by_scan={}
    for x in items:
        by_scan.setdefault(x["scan"],[]).append(x)
    fields=("CD","A","C","F1","F5")
    out=[]
    for n,q in sorted(by_scan.items()):
        q.sort(key=lambda z:z["repeat"])
        need([z["repeat"] for z in q]==[1,2,3],"three repeats")
        d=dict(scan=n)
        for k in fields:
            a=[v[k] for v in q]
            d.update({k+str(i+1):x for i,x in enumerate(a)})
            d[k+"_mean"]=stats.mean(a)
            d[k+"_sd"]=stats.stdev(a)
            d[k+"_range"]=max(a)-min(a)
        out.append(d)
    means={k:stats.mean(x[k+"_mean"] for x in out) for k in fields}
    spread={k:dict(mean_sd=stats.mean(x[k+"_sd"] for x in out),
                   mean_range=stats.mean(x[k+"_range"] for x in out),
                   median_range=stats.median(x[k+"_range"] for x in out),
                   max_range=max(x[k+"_range"] for x in out),
                   worst_scan=max(out,key=lambda x:x[k+"_range"])["scan"],
                   repeat_means=[stats.mean(x[k+str(i)] for x in out) for i in (1,2,3)]) for k in fields}
    return out,means,spread

def final(c,rows,interrupted,items):
    scores=[simple(x) for x in items]
    g=c.rr.ranges(c.b,"Pile",scores,rows)
    h=publish(ROOT/"scores.json",scores)
    report=c.b.report(NS(method="Pile",mode="cold",cd_json=ROOT/"scores.json"),rows,interrupted,c.gpu)
    need(report["geometry"]==dict(sha=h,**g),"R176 geometry consistency")
    scenes,means,spreads=aggregate(items)
    pins=dict(by_scene=table("by_scene.csv",scenes),all_runs=table("runs.csv",items),
              scores=h,benchmark=publish(ROOT/"bench-summary.json",report))
    result=dict(protocol=c.plan,driver=sha(HERE),prefix=PREV_SHA,reads=11,computed=34,files=pins,
                means=means,spreads=spreads,geometry=g,versions=c.sw)
    digest=publish(ROOT/"summary.json",result)
    print("FINAL186",means,g["r_mm"],g["delta_mm"],spreads["CD"],digest,flush=True)

def control(args,lock):
    c=context()
    print("PREVIOUS",c.sw,c.plan,flush=True)
    rows,interrupted=c.rr.cold_history(c,"Pile")
    need(len(rows)==45 and not interrupted and {p.parent.name for p in (FIRST/"jobs").glob("*/complete.json")}==
         {c.b.key(r) for r in rows[:11]},"expected 45 cold and 11 scored")
    old=[]
    sources={}
    for i,row in enumerate(rows):
        key=c.b.key(row)
        src=c.rr.origin(c,"Pile",row)
        sources[key]=src
        if i<11:
            old.append(prior(c,row,src,i))
            print("REUSED",key,old[-1]["CD"],flush=True)
    for n in c.b.SCANS:
        need(c.o.gt_signature(J,n)==c.o.DATA[n][1],"truth mismatch")
    sw=c.u.versions(False)
    print("CURRENT",sw,flush=True)
    c.rr.versions_check(sw,c.sw)
    work=[c.b.key(r) for r in rows[11:] if not (ROOT/c.b.key(r)/"complete.json").exists()]
    print("READY186",len(rows),"reused",len(old),"missing",len(work),"free",shutil.disk_usage(ROOT).free,flush=True)
    if args.action=="audit":
        return
    if args.action=="run" and work:
        if not args.limit:
            args.limit=len(work)
        todo=work[:args.limit]
        with cf.ThreadPoolExecutor(args.workers) as pool:
            futures={pool.submit(score_job,k,lock):k for k in todo}
            for f in cf.as_completed(futures):
                k=futures[f]
                if f.result():
                    for g in futures: g.cancel()
                    raise RuntimeError("score failed "+k)
                print("DONE186",k,read(ROOT/k/"complete.json")["row"],flush=True)
    completed=list(old)
    for row in rows[11:]:
        key=c.b.key(row)
        if (ROOT/key/"complete.json").exists():
            completed.append(new_score(c,row,sources[key]))
    print("VERIFIED186",len(completed),flush=True)
    if len(completed)==45:
        final(c,rows,interrupted,completed)
    elif not args.limit or args.action=="summary":
        raise ValueError("incomplete scores")

def main():
    env()
    import fcntl
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["run","audit","summary","worker"])
    p.add_argument("key",nargs="?")
    p.add_argument("--workers",type=int,choices=range(1,9),default=3)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.action=="worker":
        child(a.key)
        return
    need(not a.key and (a.limit is None or a.limit>0),"arguments")
    with safe(J/"logs/dtu-score.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        s=safe(ROOT/("session-"+str(time.time_ns())))
        s.mkdir()
        publish(s/"start.json",dict(args=vars(a),driver=sha(HERE),prefix=PREV_SHA))
        try:
            control(a,f.fileno())
        except BaseException:
            publish(s/"failure.json",dict(traceback=traceback.format_exc()))
            raise
        publish(s/"finished.json",dict(time_ns=time.time_ns()))

if __name__=="__main__":
    main()
