"""Read-only R176 final audit. Run after all timed and rescore jobs exit.

Source run.env and use the same V, J, WORKER176, WORKER176_SHA, BENCH176,
OREAD, UNIFIED175 and EVAL175 as r176_rescore. RESCORE176 defaults to the
adjacent r176_rescore.py. The default output is compact text. --json emits
one complete report on stdout. No scoring, GPU queries or files created.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics as st
import sys
from types import SimpleNamespace


HERE = Path(__file__).absolute()
PIN = "1dc54605a6f30db08c073af24488924028a7afa2bf42a28a560a1de89cc3aed9"
VIEWS = [1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47]
PHASE = ("load","front","motion_C","motion_U70","measure_and_propagate","field_and_mesh","verify")
INNER = ("graph","extinction","geometry_checks","appearance_input","colour","field_verify","field","mesh")
CALLS = (["DA3","RAFT","anchors_D7","window7"] + ["window5_edge"]*6 + ["window5_reverse"]*6
         + ["position_writeback","extinction48","field_save","field_reload","field_reload"])


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def valid(x):
    return type(x) in (float,int) and math.isfinite(x) and x >= 0


def load(j, a):
    v = Path(os.environ["V"])
    need(__debug__ and v.name=="VRLab" and v==v.resolve(strict=True) and
         j.parent==v and j.resolve(strict=True)==j and HERE.resolve()==HERE and j in HERE.parents,
         "canonical V/J/script")
    p = Path(os.environ.get("RESCORE176", HERE.with_name("r176_rescore.py")))
    need(j in p.parents and p.resolve(strict=True)==p, "RESCORE176 outside J")
    raw = p.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==PIN, "RESCORE176 SHA")
    r = SimpleNamespace(__name__="r176_rescore", __file__=str(p))
    exec(compile(raw,str(p),"exec"),vars(r))
    c = r.load(j,a)
    need(c.plan["driver"]==PIN and (not a.identity_sha or c.plan["identity_sha"]==a.identity_sha),
         "cohort or driver changed")
    c.config = r.safe(j,j/"pile"/("port-"+c.u.PORT[:12])/"config.json")
    c.engine = c.o.checksum(c.config)
    need(c.ids["python"] and c.ids["interpreter"] and set(c.ids["thread_env"])==
         {"OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"} and
         all(c.gpu[k] for k in ("uuid","model","driver","total_MiB")), "missing environment")
    return r,c


def spread(b, series):
    """A missing sensor reading remains missing. Never pool it as zero."""
    vals = {k:v for k,v in series.items() if v is not None}
    need(all(valid(x) for x in vals.values()), "invalid resource or time")
    result = dict(count=len(vals),expected=len(series),missing=[k for k in series if k not in vals])
    if vals:
        result.update(mean=st.mean(vals.values()),median=st.median(vals.values()),
                      p90=b.percentile(vals.values(),.9),max=max(vals.values()),
                      max_at=max(vals,key=vals.get))
    return result


def segments(end, names, bound):
    need(set(end)==set(names), ("phase names",sorted(end)))
    out, prev = {}, 0.
    for key in names:
        x = end[key]
        need(valid(x) and prev<=x<=bound+1e-5, ("phase order",key))
        out[key] = x-prev
        prev = x
    return out


def modules(b, rows):
    # P.seal sorts JSON keys. Use callback chronology, never JSON key order.
    samples = {}
    for q in rows:
        d = q["data"]
        phase = segments(d["phase_end"],PHASE,d["seconds"])
        inner = segments(d["upstream_times"],INNER,phase["field_and_mesh"])
        hooks = d["profile"]
        need([x["label"] for x in hooks]==CALLS and all(valid(x["seconds"]) for x in hooks),
             ("profile calls",b.key(q)))
        call = {k:math.fsum(x["seconds"] for x in hooks if x["label"]==k)
                for k in dict.fromkeys(CALLS)}
        samples[b.key(q)] = dict(phase=phase,field=inner,hooks=call)
    stats = {level:{k:spread(b,{job:s[level][k] for job,s in samples.items()}) for k in group}
             for level,group in next(iter(samples.values())).items()}
    return dict(seconds=samples,distributions=stats,calls_per_scene={k:CALLS.count(k) for k in CALLS},
                note="Phase intervals, field callbacks inside field_and_mesh, and inclusive hook totals "
                     "overlap. Do not sum across levels or substitute these for cold or resident times.")


def processes(r,c,d,method,mode,rows):
    b = c.b
    groups = {}
    for q in rows:
        groups.setdefault(q["attempt"],[]).append(q)
    folders = sorted(d.glob("attempt-*"))
    need(list(map(str,folders))==list(groups), "unaccounted attempts")
    info = {}
    for folder in folders:
        active = groups[str(folder)]
        t = b.load(r.safe(d,folder/"status.json"))
        req = b.load(r.safe(d,folder/"request.json"))
        cmd = [c.ids["interpreter"],"-Bu",str(c.worker),"--mode",mode,"--method",method,
               "--root",str(folder/"products"),"--jobs",str(folder/"jobs.json")]
        jobs = [dict(scan=q["scan"],repeat=q["repeat"]) for q in active]
        need(t["command"]==cmd and t["rc"]==0 and not t["errors"] and not t["telemetry_errors"]
             and t["jobs"]==jobs and not t["baseline"]["pid_mib"] and req["command"]==cmd
             and all(t[k]==v for k,v in req.items()) and t["budget"]["ok"], ("bad launch",folder))
        events = [json.loads(x) for x in (folder/"events.jsonl").read_bytes().splitlines()]
        need(events==[dict(ready_ns=t["ready_ns"]),*t["done"]] and
             t["start_ns"]<=t["ready_ns"]<=t["done"][0]["received_ns"], ("events",folder))
        logs = [json.loads(x) for x in (folder/"samples.jsonl").read_bytes().splitlines()]
        ts = [x["gpu_ns"] for x in logs]
        need(ts and all(x<y for x,y in zip(ts,ts[1:])) and
             b.sample_stats(logs,t["pid"],t["baseline"]["free"])==t["sampled"]
             and len(t["sampled"]["pids"])<=1, ("telemetry",folder))
        init = active[0]["data"]["initialization"]
        need(init["worker"]==r.WORKER and init["plan"]==c.engine and
             all(valid(init[k]) for k in ("worker_init","setup","deployment","first_peak","first_reserved"))
             and init["first_reserved"]>=init["first_peak"] and
             all(q["data"]["initialization"]==init for q in active), ("initialization",folder))
        info[folder.name] = dict(initialization=init, jobs=len(jobs),pid=t["pid"],
                                 sampled=t["sampled"],status_sha=active[0]["status_sha"],
                                 max_sample_gap_s=max(((y-x)*1e-9 for x,y in zip(ts,ts[1:])),default=None),
                                 launch_to_ready_received_s=(t["ready_ns"]-t["start_ns"])*1.e-9)
    return info


def receipts(r,c,method,mode,rows,ref,static):
    b = c.b
    for q in rows:
        job = b.key(q)
        v = q["data"]
        out = r.safe(c.base,Path(q["attempt"])/"products"/job)
        need(q["rc"]==0 and not q["issues"] and v["method"]==method and v["mode"]==mode and
             type(v["scan"]) is int and type(v["repeat"]) is int and
             (v["scan"],v["repeat"])==(q["scan"],q["repeat"]) and v["on_disk"]==str(out)
             and v["source_adapter"]==b.ADAPTER and v["allocated"]>0 and v["model_bytes"]>0
             and q["sampled"]["count"]>0 and valid(q["sampled"]["device_mib_peak"]), ("receipt",job))
        if mode!="profile":
            need(v["profile"]==[] and not v.get("phase_end"), ("unexpected profiler",job))
        if mode=="fps":
            target = ref[q["scan"]]
            need(v["views"]==VIEWS and v["size"]==[1600,1200] and v["channels"]==["rgb","z","alpha"]
                 and len(v["warmup_with_checks"])==2 and all(valid(x) and x>0 for x in v["warmup_with_checks"])
                 and q["asset"]==target["asset"] and all(v[k]==target["data"][k] for k in
                 ("field_sha","mesh_sha","model_bytes")), ("FPS contract",job))
            continue
        front = b.load(r.safe(out,out/"front.json"))
        n = q["scan"]
        check = b.load(r.safe(c.j,c.j/f"pile/inputs176/scan{n}.checks.json"))
        fixed = {k:front[k] for k in ("field","control","weights","raft","fit","seed","shape","widths","fraction")}
        need(fixed==static.setdefault(method,fixed) and front["scan"]==n and front["tag"]==method and
             front["program"]==r.WORKER and front["upstream"]==c.u.UPSTREAM and
             front["engine"]==c.engine and front["source"]==b.ADAPTER and front["front"]==v["front"]
             and front["aperture"]==v["native"]==dict(aperture="rectified",manifest=check["manifest"],rgb=check["rgb"]),
             ("input or configuration drift",job))
        asset = r.safe(out,out/method)
        need(v["points"]==1016064 and v["vertices"]>0 and valid(v["peak_front"])
             and v["mesh_bytes"]==r.safe(asset,asset/"surface.ply").stat().st_size>0, ("asset",job))
        if mode!="cold":
            proof = b.load(r.safe(asset,asset/"verified.json"))
            need(v["median_sha"]==c.o.checksum(r.safe(asset,asset/"median.npz")) and
                 all(proof["request"][k]==val for k,val in front.items()) and
                 v["upstream_times"]==proof["time"] and
                 v["field_sha"]==proof["field"]["sha"] and v["mesh_sha"]==proof["mesh"]["sha"]
                 and v["vertices"]==proof["mesh"]["vertices"], ("field proof",job))


def resources(b,rows,proc):
    exact = ("model_bytes","allocated","reserved")
    if rows[0]["data"]["mode"]!="fps":
        exact += ("peak_front","mesh_bytes","vertices","points")
    raw = {}
    for q in rows:
        item = {k:q["data"][k] for k in exact}
        s = q["sampled"]
        item.update({k:s[k] for k in ("device_mib_peak","tmp_bytes_peak","attempt_bytes_peak",
                                      "fs_delta_peak","sm_mhz_peak","count")})
        item["same_pid_process_mib_peak"] = s["process_mib_peak"] if s["same_pid"] else None
        item["worker_inner_s"] = q["data"]["seconds"]
        raw[b.key(q)] = item
    metrics = {k:spread(b,{key:v[k] for key,v in raw.items()}) for k in next(iter(raw.values()))}
    startup = {k:spread(b,{key:v["initialization"][k] for key,v in proc.items()})
               for k in ("deployment","worker_init","setup","first_peak","first_reserved")}
    return dict(measurements=raw,per_job=metrics,per_process=startup,attempts=proc)


def rescore(r,c,method,rows,sw,domains):
    # Reuse the actual evaluator receipt checks and the original two independent
    # geometry summaries. A None session forbids publishing even a missing table.
    b = c.b
    root = r.safe(c.base,c.base/"rescore"/method)
    store = r.safe(root,root/"jobs")
    need({p.name for p in store.iterdir()}==set(map(b.key,rows)), "missing or orphan CD jobs")
    need(not list(r.safe(root,root/"sessions").glob("*/failure.json")), "failed rescore session")
    scores,proofs = [],[]
    for row in rows:
        job = b.key(row)
        sub = r.safe(store,store/job)
        done = b.load(r.safe(sub,sub/"complete.json"))
        attempts = list(sub.glob("attempt-*"))
        need(attempts==[r.safe(sub,Path(done["attempt"]))] and
             not (attempts[0]/"error.json").exists(), ("failed or duplicate CD attempt",job))
        if row["scan"] not in domains:
            r.domain(c,row["scan"])
            domains.add(row["scan"])
        item,proof,sw = r.checked(c,method,row,sub,sw)
        scores.append(item)
        proofs.append(proof)
    report = r.final_tables(c,root,method,rows,[],scores,proofs,sw,None,None)
    report["rescore_sha"] = c.o.checksum(root/"complete.json")
    return report,sw


def summarize(r,c):
    b = c.b
    result = dict(format="R176-strict-v1",cohort=c.plan["cohort"],plan=c.plan,ids=c.ids,gpu=c.gpu,
                  engine=c.engine,summary_sha=c.o.checksum(HERE),branches={},
                  first_compile=dict(seconds=None,status="unmeasured",included_in_benchmark=False),
                  scope="15 previously seen scenes, 3 calibrated images each. K5 uses a 6-scene subset.",
                  resources="Allocator and model/mesh sizes in bytes. Device and same-PID peaks in MiB "
                            "are sampled lower bounds. TMP and attempt bytes apply to process directories. "
                            "Filesystem deltas may include unrelated activity. Missing PID readings stay null.")
    static,ref,domains,sw = {},{},set(),None
    for method,mode in (("Pile","cold"),("K5","cold"),("Pile","resident"),("Pile","profile"),("Pile","fps")):
        label = method+"/"+mode
        d = r.safe(c.base,c.base/label)
        refs = {str(n):dict(path=q["asset"],mesh_sha=q["data"]["mesh_sha"],field_sha=q["data"]["field_sha"])
                for n,q in ref.items()} if mode=="fps" else {}
        rows,interrupted = b.history(d,c.ids,c.gpu,method,mode,refs,False)
        need(not interrupted and list(map(b.key,rows))==list(map(b.key,b.jobs(method,mode))),
             (label,"incomplete or interrupted",len(rows),interrupted))
        proc = processes(r,c,d,method,mode,rows)
        receipts(r,c,method,mode,rows,ref,static)
        if mode=="cold":
            need(len(proc)==len(rows),"cold process count")
            report,sw = rescore(r,c,method,rows,sw,domains)
            if method=="Pile":
                ref = {q["scan"]:q for q in rows if q["repeat"]==1}
        else:
            report = b.report(SimpleNamespace(method=method,mode=mode,cd_json=None),rows,[],c.gpu)
        need(report["complete"] and not report["issues"] and not report["interrupted"],(label,"not clean"))
        if mode=="resident":
            need(report["single_resident_session"],"resident split across sessions")
        if mode in ("cold","resident"):
            by = report["seconds"]["by_scan"]
            report["slowest_mean_scan"] = int(max(by,key=lambda k:by[k]["mean"]))
        elif mode=="profile":
            report["modules"] = modules(b,rows)
        elif mode=="fps":
            report["render"].update(camera_ids=VIEWS,channels=["rgb","z","alpha"],
                                    warmup_seconds={str(q["scan"]):q["data"]["warmup_with_checks"] for q in rows},
                                    boundary="GPU, sync per camera, no encoding or host copy")
        report["resources"] = resources(b,rows,proc)
        result["branches"][label] = report
    primary = result["branches"]["Pile/cold"]
    result.update(frozen=static,versions=sw,primary=dict(
        source="Pile/cold",n_scans=len(domains),n_jobs=primary["done"],
        r_mm=primary["geometry"]["r_mm"],delta_mm=primary["geometry"]["delta_mm"],
        mean_scene_medians_s=primary["seconds"]["mean_scene_medians"],
        mean_scene_means_s=primary["seconds"]["mean_scene_means"],
        below_30s=primary["below_30s_by_scene_means"]))
    need(c.o.checksum(c.label)==c.plan["identity_sha"] and c.o.checksum(c.config)==c.engine and
         c.o.checksum(c.script)==c.u.EVALUATOR and b.input_seal(c.j)==c.plan["inputs"] and
         c.o.checksum(c.worker)==r.WORKER and c.o.checksum(b.THIS)==r.BENCH and
         c.o.checksum(c.u.THIS)==r.UNIFIED and c.o.checksum(c.o.FILE)==r.OREAD and
         c.o.checksum(r.HERE)==PIN and c.o.checksum(HERE)==result["summary_sha"], "deployment drift")
    return result


def compact(out):
    print("R176",out["cohort"],"identity",out["plan"]["identity_sha"])
    print("GPU",out["gpu"]["model"],out["gpu"]["uuid"],"first compile unmeasured")
    for name,rep in out["branches"].items():
        print(name,rep["done"],"jobs",rep["processes"],"processes")
        if "seconds" in rep:
            t = rep["seconds"]
            for k in ("mean_scene_medians","mean_scene_means","mean_repeats","p90_repeats"):
                print(" ",k,round(t[k],6),"s")
            print("  slowest median/mean scan",t["slowest_median_scan"],rep["slowest_mean_scan"])
            print("  slowest repeat",t["slowest_repeat"])
        if "geometry" in rep:
            g = rep["geometry"]
            tag = "primary" if name=="Pile/cold" else "auxiliary only"
            print(" ",tag,"r / delta mm",g["r_mm"],g["delta_mm"])
        if "modules" in rep:
            for level,stats in rep["modules"]["distributions"].items():
                for label,x in stats.items():
                    print("  profile mean s",level,label,round(x["mean"],6))
        if "render" in rep:
            t = rep["render"]
            print("  1600x1200 mean / pooled FPS",round(t["mean_scan_fps"],5),round(t["pooled_fps"],5))
        v = rep["resources"]["per_job"]
        print("  allocator peak MiB",round(v["allocated"]["max"]/2**20,2),round(v["reserved"]["max"]/2**20,2))
        p = v["same_pid_process_mib_peak"]
        print("  sampled MiB device / PID",v["device_mib_peak"]["max"],p.get("max"),"PID coverage",p["count"])
        print("  model / mesh mean bytes",round(v["model_bytes"]["mean"]),round(v["mesh_bytes"]["mean"]) if "mesh_bytes" in v else "-")
    print("Pile/cold mean of scan means <30 s",out["primary"]["below_30s"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",default="main")
    p.add_argument("--identity-sha",help="optional trusted SHA256 of identity.json")
    p.add_argument("--json",action="store_true",help="all validated statistics and provenance")
    a = p.parse_args()
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}",a.cohort),"cohort")
    need(a.identity_sha is None or re.fullmatch("[a-f0-9]{64}",a.identity_sha),"identity SHA")
    j = Path(os.environ["J"])
    r,c = load(j,a)
    import fcntl
    with r.safe(j,j/"logs/dtu-score.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        out = summarize(r,c)
        if a.json:
            print(c.b.encode(out))
        else:
            compact(out)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("R176 REJECT",type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(2)
