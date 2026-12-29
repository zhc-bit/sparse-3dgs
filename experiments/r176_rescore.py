"""R176 deterministic CPU CD on independently sealed cold measurements.

Source run.env. Export V J WORKER176 WORKER176_SHA BENCH176 OREAD UNIFIED175
EVAL175. The three imported scripts default to the directory of this file.
python -Bu r176_rescore.py run --method both --cohort main [--limit 1]
python -Bu r176_rescore.py summary --method K5 [--cd-json /.../scores.json] --strict
Use r176_bench.py summary --mode cold --method Pile --cd-json for the primary
45-entry table. The native benchmark only accepts Pile with --cd-json.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).absolute()
BENCH = "04a358ff3d604de0cf9099b92d0db935fc11a6c9dfb0f80c386cf161469ca957"
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
OREAD = "3051d893000e68a5889b2ec9a976979e076e883cc06e12bebc5467dfff4d30cb"
WORKER = "fed9013973f64d7ce5847b0e0c88fbf047a200140058c0c1611e41a856e0207a"
FORMAT = "R176-cold-separate-runs-v1"


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def safe(root, p):
    need(root in p.parents and p.is_absolute() and p.resolve()==p and not p.is_symlink(), p)
    return p


def module(j, key, name, digest):
    path = safe(j,Path(os.environ.get(key,HERE.with_name(name))))
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==digest,key)
    spec = importlib.util.spec_from_file_location(path.stem,path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(raw,str(path),"exec"),mod.__dict__)
    return mod


def load(j,a):
    safe(j,HERE)
    b = module(j,"BENCH176","r176_bench.py",BENCH)
    o = module(j,"OREAD","r175_official_read.py",OREAD)
    u = module(j,"UNIFIED175","r175_unified.py",UNIFIED)
    verified,worker = b.workspace()
    need(verified==j and b.sha(worker)==WORKER and u.WORKER==WORKER and b.ADAPTER==u.INPUT,"deployment")
    script = safe(j,Path(os.environ["EVAL175"]))
    need(u.SEED==23 and o.checksum(script)==u.EVALUATOR,"45b4fec evaluator")
    base = safe(j,j/"out/R176"/a.cohort)
    label = safe(base,base/"identity.json")
    stamp = o.checksum(label)
    cohort = b.load(label)
    ids = cohort["ids"]
    need(ids["benchmark"]==BENCH and ids["worker"]==WORKER and ids["protocol"]==b.PROTOCOL and
         ids["precompiled"] is True and ids["inputs"]==b.input_seal(j) and
         ids["run_env"]==o.checksum(safe(j,j/"run.env")) and o.checksum(label)==stamp,"timing cohort")
    plan = dict(format=FORMAT,driver=o.checksum(HERE),benchmark=BENCH,worker=WORKER,
                unified=UNIFIED,official=OREAD,cohort=a.cohort,identity_sha=stamp,inputs=ids["inputs"],
                evaluator=u.EVALUATOR,seed=u.SEED,workers=u.WORKERS,mode="cold")
    return SimpleNamespace(j=j,b=b,o=o,u=u,worker=worker,script=script,base=base,
                           plan=plan,gpu=cohort["gpu"],ids=ids,label=label)


def cpu(j,workers):
    tmp = safe(j,j/"tmp")
    tmp.mkdir(exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",LOKY_MAX_CPU_COUNT=str(workers),
                      TMPDIR=str(tmp),TEMP=str(tmp),TMP=str(tmp),MPLCONFIGDIR=str(tmp),
                      JOBLIB_TEMP_FOLDER=str(tmp),XDG_CACHE_HOME=str(tmp),PYTHONDONTWRITEBYTECODE="1")
    if hasattr(os,"sched_getaffinity"):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-workers:])


def cold_history(c,method):
    b = c.b
    folder = safe(c.base,c.base/method/"cold")
    rows, interrupted = b.history(folder,c.ids,c.gpu,method,"cold",{},False)
    jobs = b.jobs(method,"cold")
    need(list(map(b.key,rows))==list(map(b.key,jobs[:len(rows)])),"non-prefix cold history")
    return rows,interrupted


def origin(c,method,row):
    """Recheck immutable worker, timing and front-end evidence independently of CD."""
    b,o = c.b,c.o
    job = dict(scan=row["scan"],repeat=row["repeat"])
    key = b.key(job)
    root = safe(c.base,c.base/method/"cold")
    folder = safe(root,Path(row["attempt"]))
    need(folder.parent==root and re.fullmatch(r"attempt-\d+-\d+",folder.name),"cold folder")
    record = safe(root,root/"records"/(key+".json"))
    status = safe(folder,folder/"status.json")
    t = b.load(status)
    command = [c.ids["interpreter"],"-Bu",str(c.worker),"--mode","cold","--method",method,
               "--root",str(folder/"products"),"--jobs",str(folder/"jobs.json")]
    need(t["command"]==command and t["jobs"]==[job] and t["ids"]==c.ids and
         t["gpu"]==c.gpu and t["method"]==method and t["mode"]=="cold" and
         t["rc"]==row["rc"]==0 and not t["errors"] and len(t["done"])==1 and
         row["status_sha"]==o.checksum(status) and b.load(record)==row,"cold status or process exit")
    need(o.checksum(safe(folder,folder/"events.jsonl"))==t["events_digest"] and
         o.checksum(safe(folder,folder/"samples.jsonl"))==t["sample_digest"] and
         b.load(safe(folder,folder/"jobs.json"))==[job],"event or sample log changed")
    out = safe(folder,folder/"products"/key)
    d = safe(out,out/method)
    receipt = safe(out,out/"receipt.json")
    front = safe(out,out/"front.json")
    p = b.load(front)
    r = b.load(receipt)
    need(row["data"]==r and row["receipt"]==str(receipt) and row["receipt_sha"]==o.checksum(receipt)
         and row["asset"]==str(d) and r["on_disk"]==str(out) and r["method"]==method and
         r["mode"]=="cold" and all(r[k]==v for k,v in job.items()),"receipt or path")
    n = row["scan"]
    inputs = safe(c.j,c.j/f"pile/inputs176/scan{n}.json")
    need(p["program"]==r["initialization"]["worker"]==WORKER and p["engine"]==r["initialization"]["plan"]
         and p["scan"]==n and p["tag"]==method and p["upstream"]==c.u.UPSTREAM and
         p["source"]==r["source_adapter"]==b.ADAPTER and p["aperture"]==r["native"] and
         p["aperture"]["manifest"]==o.checksum(inputs) and p["aperture"]["aperture"]=="rectified" and
         p["seed"]==601 and p["fit"]==[180,48,24] and p["shape"]==[3,504,672] and
         p["front"]==r["front"] and r["points"]==1016064 and p["fraction"]==(.70 if method=="Pile" else 1.)
         and p["widths"]==([7,5] if method=="Pile" else [7]),"native input or fitting protocol")
    proof = safe(d,d/("verified.json" if method=="Pile" else "identity.json"))
    q = b.load(proof)
    field = b.load(safe(d,d/"field.json"))
    mesh = safe(d,d/"surface.ply")
    need(all(q["request"][k]==v for k,v in p.items()) and
         q["field"]["sha"]==r["field_sha"]==o.checksum(d/"field.json") and
         q["field"]["count"]==field["count"]==r["points"] and field["degree"]==q["field"]["degree"]==3
         and field["format"]==q["field"]["representation"]=="K-native-SH3/3-views/centered-differences/v1"
         and field["files"]==q["field"]["files"]=={k:o.checksum(safe(d,d/k)) for k in ("geometry.npz","angles.bin")}
         and q["field"]["geometry"]==field["geometry"] and field["stat"]["literal"]==0
         and field["stat"]["size"]==(d/"angles.bin").stat().st_size==q["field"]["angular"]
         and q["mesh"]["sha"]==r["mesh_sha"]==o.checksum(mesh) and q["mesh"]["path"]==str(mesh)
         and q["mesh"]["vertices"]==r["vertices"] and mesh.stat().st_size==r["mesh_bytes"]
         and o.checksum(safe(d,d/"median.npz"))==r["median_sha"],"encoded field or mesh")
    if method=="K5":
        need(q["request"]==p and p["control"]=="K5","K5 identity")
    else:
        need(all(q["files"][k]==h for k,h in {**field["files"],"field.json":r["field_sha"],
             "surface.ply":r["mesh_sha"],"median.npz":r["median_sha"]}.items()),"Pile file list")
    return dict(cold_attempt=str(folder),cold_record=str(record),record_sha=o.checksum(record),
                status_sha=row["status_sha"],receipt=str(receipt),receipt_sha=row["receipt_sha"],
                proof_sha=o.checksum(proof),front_sha=o.checksum(front),field_sha=r["field_sha"],
                median_sha=r["median_sha"],mesh_sha=r["mesh_sha"],mesh=str(mesh),issues=row["issues"])


def request(c,method,row,source,versions):
    n = row["scan"]
    return dict(mode=method,scan=n,repeat=row["repeat"],views=3,source=source,
                mesh=source["mesh"],mesh_sha=source["mesh_sha"],release=c.o.DATA[n][0],truth=c.o.DATA[n][1],
                official=OREAD,evaluator=c.u.EVALUATOR,seed=c.u.SEED,workers=c.u.WORKERS,
                versions=versions,program=UNIFIED,scale_mat=None,rescore=c.plan)


def domain(c,n):
    need(c.o.scene_inputs(c.j,n)[0]==c.o.DATA[n][0] and c.o.gt_signature(c.j,n)==c.o.DATA[n][1],"scan or GT")
    return safe(c.j,c.j/"data/dtu_mesh_eval")


def versions_check(versions, expected):
    need(all(isinstance(versions[k],str) and versions[k] for k in
             ("numpy","scipy","sklearn","open3d","python","tqdm","joblib")) and
         (expected is None or versions==expected),"mixed scoring software")


def measure(c,method,row,root,expected):
    u,o = c.u,c.o
    started = time.monotonic()
    wd = safe(root,root/f"attempt-{time.time_ns()}")
    wd.mkdir(parents=True)
    print("EVAL176",method,c.b.key(row),wd,flush=True)
    try:
        n = row["scan"]
        sw = u.versions(False)
        versions_check(sw,expected)
        source = origin(c,method,row)
        req = request(c,method,row,source,sw)
        u.write_json(wd/"request.json",req)
        mesh = Path(req["mesh"])
        ds = domain(c,n)
        if method=="Pile":
            meta,_,proof = u.direct(c.j,o,n,method,mesh,req["mesh_sha"],None)
        else:
            meta = o.ply(mesh,"mesh")
            proof = u.read_json(mesh.parent/"identity.json")
        unit = u.units(mesh,ds,n)
        need(not meta["bad"] and meta["sha256"]==req["mesh_sha"] and
             meta["vertices"]==unit["vertices"]==row["data"]["vertices"] and
             meta["faces"]==unit["faces"]==proof["mesh"]["faces"]>0,"invalid native surface")
        u.write_json(wd/"source.json",dict(provenance=proof,mesh=meta,unit_check=unit,cold=source))
        u.write_json(wd/"coordinates.json",dict(sha=req["mesh_sha"],conversion="identity"))
        start = time.monotonic()
        score,risk = u.measure(mesh,ds,c.script,n,wd/"output",sw)
        seconds = time.monotonic()-start
        need(origin(c,method,row)==source and domain(c,n)==ds and
             o.checksum(c.script)==u.EVALUATOR and o.checksum(c.label)==c.plan["identity_sha"],
             "changed during evaluation")
        result = dict(reference=str(wd/"output"),world=str(mesh),world_sha=req["mesh_sha"],score=score,
                      row=risk,evaluation_seconds=seconds,seconds_before_publish=time.monotonic()-started)
        u.finish(root,wd,req,result)
    except BaseException:
        u.write_json(wd/"error.json",dict(error=traceback.format_exc()))
        raise


def child(c,method,row,root,expected):
    # No native library is imported by the controller. The Linux worker and
    # its two sampler processes inherit the score lock if the parent exits.
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if not pid:
        try:
            measure(c,method,row,root,expected)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)
    rc = os.waitstatus_to_exitcode(os.waitpid(pid,0)[1])
    print("EXIT176",method,c.b.key(row),rc,flush=True)
    need(rc==0,(c.b.key(row),rc))


def checked(c,method,row,root,expected):
    b,u,o = c.b,c.u,c.o
    p = safe(root,root/"complete.json")
    h = o.checksum(p)
    rec = b.load(p)
    sw = rec["request"]["versions"]
    versions_check(sw,expected)
    req = request(c,method,row,origin(c,method,row),sw)
    result = u.verify_folder(root,rec,req)
    wd = Path(rec["attempt"])
    need(o.checksum(p)==h==o.checksum(safe(wd,wd/"complete.json")),"score receipt changed")
    n = req["scan"]
    s = result["score"]
    x = s["inputs"]
    gt = (f"ObsMask/ObsMask{n}_10.mat",f"ObsMask/Plane{n}.mat",f"Points/stl/stl{n:03d}_total.ply")
    need(len(x["truth"])==3 and o.data_signature({k:x["truth"][Path(k).name] for k in gt})==req["truth"]
         and (x["metres_to_mm"],x["density_mm"],x["patch_mm"],x["truncation_mm"])==(1000.,.2,60.,20.)
         and x["mesh"]==req["mesh_sha"] and b.load(wd/"source.json")["cold"]==req["source"],
         "unified domain mismatch")
    trace = b.load(wd/"output/dtueval-trace.json")
    need(trace["mode"]=="official" and trace["worker_count"]==u.WORKERS and
         trace["raw_sample_count"]>=s["surface_samples_down"]>0 and
         all(re.fullmatch("[0-9a-f]{64}",trace[k]["sha256"]) for k in u.ARRAYS),"array evidence")
    cd = s["chamfer_mm"]
    need(all(0<=s[k]<20 for k in ("accuracy_mm","completeness_mm","chamfer_mm")) and
         abs(.5*(s["accuracy_mm"]+s["completeness_mm"])-cd)<1.e-10 and
         abs(result["row"]["keep"]-cd)<1.e-10,"CD mismatch")
    item = dict(scan=n,repeat=req["repeat"],mesh_sha=req["mesh_sha"],cd_mm=cd)
    provenance = dict(job=b.key(row),**req["source"],score_receipt=str(p),score_sha=h,
                      metrics_sha=rec["files"]["output/metrics.json"],trace_sha=rec["files"]["output/dtueval-trace.json"])
    return item,provenance,sw


def ranges(b,method,scores,rows):
    scans = b.SCANS if method=="Pile" else b.SIX
    mesh = {(q["scan"],q["repeat"]):q["data"]["mesh_sha"] for q in rows}
    need(len(mesh)==len(rows) and isinstance(scores,list),"row format")
    values = {}
    for q in scores:
        need(set(q)=={"scan","repeat","mesh_sha","cd_mm"} and
             type(q["scan"]) is int and type(q["repeat"]) is int,"score schema")
        k = q["scan"],q["repeat"]
        d = q["cd_mm"]
        need(k in mesh and k not in values and mesh[k]==q["mesh_sha"] and
             type(d) in (int,float) and math.isfinite(d) and 0<=d<20,"score key or value")
        values[k] = d
    groups = {str(n):[values[n,r] for r in (1,2,3)] for n in scans
              if all((n,r) in values for r in (1,2,3))}
    widths = {k:max(x)-min(x) for k,x in groups.items()}
    complete = set(values)=={(n,r) for n in scans for r in (1,2,3)}
    r = b.percentile(widths.values(),.95) if complete else None
    return dict(cd_mm=groups,ranges_mm=widths,r_mm=r,delta_mm=None if r is None else max(.005,r),
                first_pass_mean_mm=statistics.mean(x[0] for x in groups.values()) if complete else None)


def publish(c,path,value,session):
    # Never modify an existing receipt. A successful repeat must match it.
    if not path.exists():
        need(session is not None,f"missing published file {path}")
        stage = safe(session,session/path.name)
        c.u.write_json(stage,value)
        os.link(stage,path)
    need(c.b.load(path)==value, f"changed published file {path}")
    return c.o.checksum(path)


def final_tables(c,root,method,rows,interrupted,scores,proofs,versions,session,external):
    b = c.b
    local = safe(root,root/"scores.json")
    r = ranges(b,method,scores,rows)
    need(r["r_mm"] is not None and len(rows)==len(b.jobs(method,"cold")),"incomplete scores")
    if external:
        checks = b.load(safe(c.j,external))
        need(ranges(b,method,checks,rows)==r and len(checks)==len(scores),"external scores differ")
    score_h = publish(c,local,scores,session)
    primary = method=="Pile"
    # The original CLI only accepts CD for 45 Pile jobs. Apply the same
    # interpolation and schema separately to K5. Never combine the two sets.
    opts = SimpleNamespace(method=method,mode="cold",cd_json=local if primary else None)
    geometry = dict(sha=score_h,**r)
    report = b.report(opts,rows,interrupted,c.gpu)
    if primary:
        need(report["geometry"]==geometry,"original benchmark geometry disagrees")
    else:
        report["geometry"] = geometry
    bench = safe(root,root/"bench-summary.json")
    bench_h = publish(c,bench,report,session)
    record = dict(plan=c.plan,method=method,versions=versions,primary=primary,
                  geometry=geometry,scores=str(local),scores_sha=score_h,benchmark_report=str(bench),
                  benchmark_report_sha=bench_h,sources=proofs,issues=report["issues"],interrupted=interrupted)
    publish(c,safe(root,root/"complete.json"),record,session)
    return report


def one(c,a,method,limit):
    b,o = c.b,c.o
    rows,interrupted = cold_history(c,method)
    seq = b.jobs(method,"cold")
    root = safe(c.base,c.base/"rescore"/method)
    store = safe(root,root/"jobs")
    session = None
    if a.action=="run":
        session = safe(root,root/f"sessions/{time.time_ns()}")
        session.mkdir(parents=True)
        c.u.write_json(session/"start.json",dict(plan=c.plan,method=method,available=len(rows),
                                                 limit=limit,interrupted=interrupted))
    try:
        if store.is_dir():
            valid = {b.key(row) for row in rows}
            need(all(safe(store,p).is_dir() and p.name in valid for p in store.iterdir()),"orphan score")
        scores,proofs,seen = [],[],set()
        versions = None
        started = 0
        for row in rows:
            sub = safe(store,store/b.key(row))
            done = safe(sub,sub/"complete.json")
            if not done.exists():
                if session is None or (limit is not None and started>=limit):
                    continue
                limits = b.budget(c.j,a,1)
                need(limits["ok"],f"quota or reserve {limits}")
                c.u.write_json(session/(b.key(row)+"-space.json"),limits)
                child(c,method,row,sub,versions)
                started += 1
            if row["scan"] not in seen:
                domain(c,row["scan"])
                seen.add(row["scan"])
            item,proof,versions = checked(c,method,row,sub,versions)
            scores.append(item)
            proofs.append(proof)
            if session is not None:
                print("CD176",method,b.key(row),item["cd_mm"],item["mesh_sha"],flush=True)
        need(o.checksum(c.label)==c.plan["identity_sha"] and o.checksum(HERE)==c.plan["driver"] and
             b.input_seal(c.j)==c.plan["inputs"] and o.checksum(c.script)==c.u.EVALUATOR and
             o.checksum(c.worker)==WORKER and o.checksum(c.u.THIS)==UNIFIED and
             o.checksum(b.THIS)==BENCH and o.checksum(o.FILE)==OREAD,"deployment drift")
        geometry = ranges(b,method,scores,rows)
        complete = len(scores)==len(seq)
        have = {b.key(q) for q in scores}
        pending = [b.key(q) for q in rows if b.key(q) not in have]
        if complete:
            report = final_tables(c,root,method,rows,interrupted,scores,proofs,versions,session,a.cd_json)
        else:
            need(not a.cd_json and not (root/"complete.json").exists(),"CD table requires complete cold scores")
            report = None
        status = dict(plan=c.plan,method=method,cold_jobs=len(rows),expected=len(seq),scored=len(scores),
                      new_scores=started,complete=complete,unscored_cold=pending,
                      missing_cold=[b.key(q) for q in seq[len(rows):]],versions=versions,
                      issues={b.key(q):q["issues"] for q in rows if q["issues"]},interrupted=interrupted,
                      scores=scores,sources=proofs,geometry=geometry,
                      published=str(root/"scores.json") if complete else None)
        if session is not None:
            c.u.write_json(session/"progress.json",status)
            print("RESCORE176",method,len(scores),"/",len(seq),"available",len(rows),
                  "r_mm",geometry["r_mm"],"delta_mm",geometry["delta_mm"],
                  "report",session/"progress.json",flush=True)
            if complete:
                print("TABLE176",root/"scores.json","ranges_mm",b.encode(geometry["ranges_mm"]),flush=True)
        return status,report
    except BaseException:
        if session is not None:
            c.u.write_json(session/"failure.json",dict(error=traceback.format_exc(),time=time.time()))
        raise


def batch(c,a):
    data = {}
    limit = a.limit
    passed = True
    for method in (("Pile","K5") if a.method=="both" else (a.method,)):
        status,report = one(c,a,method,limit)
        data[method] = report if report is not None else status
        passed &= status["complete"]
        if limit is not None:
            limit -= status["new_scores"]
    if a.action=="summary":
        print(c.b.encode(data if a.method=="both" else data[a.method]),flush=True)
    return 1 if a.strict and not passed else 0


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action",choices=("run","summary"))
    p.add_argument("--method",choices=("Pile","K5","both"),default="both")
    p.add_argument("--cohort",default="main")
    p.add_argument("--limit",type=int,help="maximum new CPU measurements, Pile first")
    p.add_argument("--cd-json",type=Path,help="audit an existing per-method table against sealed receipts")
    p.add_argument("--capacity-gib",type=float,default=80.)
    p.add_argument("--reserve-gib",type=float,default=8.)
    p.add_argument("--per-job-mib",type=int,default=512)
    p.add_argument("--strict",action="store_true",help="require all selected scores")
    a = p.parse_args(argv)
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}",a.cohort),"cohort name")
    need(a.limit is None or (a.action=="run" and a.limit>0),"positive run limit")
    need(a.cd_json is None or (a.action=="summary" and a.method!="both"),"select one method for --cd-json")
    need(0<a.reserve_gib<a.capacity_gib<math.inf and a.per_job_mib>0,"space settings")
    a.mode = "cold"
    return a


def main():
    a = parse()
    need(__debug__ and sys.platform=="linux","Linux with assertions")
    import fcntl
    j = Path(os.environ["J"])
    v = Path(os.environ["V"])
    need(j.parent==v and v.name=="VRLab" and v.resolve(strict=True)==v and safe(v,j).is_dir(),"workspace")
    safe(j,HERE)
    # Same exclusive lock as r176_bench.locks(). Never query or initialize CUDA.
    with safe(j,j/"logs/dtu-score.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        c = load(j,a)
        cpu(j,c.u.WORKERS)
        multiprocessing.set_start_method("fork",force=True)
        return batch(c,a)


if __name__=="__main__":
    sys.exit(main())
