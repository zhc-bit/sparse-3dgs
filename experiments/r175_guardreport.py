"""Read-only two-job D2 receipt audit, with optional A800 author comparison.

Export V J Q SCORE173 GT173 and GUARDREPORT_SHA in either V100 job.
python -Bu r175_guardreport.py --progress
python -Bu r175_guardreport.py --strict [--d0-manifest PATH --d0-sha HASH]

No training, scoring, checkpoint loading, script execution from peer jobs,
or selection between attempts. --strict requires all 15 D2 meshes and 30 scores.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
GUARDED = "f66ca905fe3b05bf1a9284d93722811b5fb9c97f7171161a4ce4d020b09d51ba"
DRIVER = "src/8d1685e92c7a49fd96d4568eadee0337c18c9c34/r175_guarded.py"
REVIEW = "r174-2918555-g1/out/R174/forkreport/1798551987571271564/manifest.json"
SCORE = "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566"
OFFICIAL = "3051d893000e68a5889b2ec9a976979e076e883cc06e12bebc5467dfff4d30cb"
D0 = "r173-2915348"
AUDIT = "out/R175/official-audit/1798545182976854221"
JOBS = ("r174-2918555-g0", "r174-2918555-g1")
ORDER = [24,37,40,55,63,65,69,83,97,105,106,110,114,118,122]
PROTOCOLS = ("author", "fixed23")
NAMES = ("mean_d2s","mean_s2d","overall")
SOFT = ("python","numpy","torch","sklearn","open3d","trimesh","joblib")
LABEL = "R175-guarded-D2"
FILES = {"request.json","commands.json","process.json","evaluate.log",
         "results.json","distances.json","exit.json"}


def need(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def pin(value):
    need(type(value) is str and re.fullmatch("[0-9a-f]{64}",value),"invalid SHA256")
    return value


def safe(root,path):
    p = Path(path)
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse(data):
    def unique(pairs):
        d = dict(pairs)
        need(len(d)==len(pairs),"duplicate key")
        return d
    return json.loads(data,object_pairs_hook=unique,parse_constant=lambda v:need(False,v))


def live(root,path):
    return parse(safe(root,path).read_bytes())


def read(c,path,expected=None):
    p = safe(c.j,path)
    b = p.read_bytes()
    h = digest(b)
    need((expected is None or h==pin(expected)) and c.files.setdefault(str(p),h)==h,("changed file",p))
    return parse(b)


def check(c,path,expected):
    p = safe(c.j,path)
    need(sha(p)==pin(expected) and c.files.setdefault(str(p),expected)==expected,("hash",p))


def save(d,name,obj):
    with (d/name).open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def load(j,p,h):
    code = safe(j,p).read_bytes()
    need(digest(code)==pin(h),("pinned dependency",p))
    m = ModuleType(p.stem)
    m.__file__ = str(p)
    exec(compile(code,str(p),"exec"),m.__dict__)
    return m


def bootstrap(local):
    a = load(local,local/DRIVER,GUARDED)
    s = load(local,Path(os.environ["SCORE173"]),SCORE)
    q = load(local,Path(os.environ["Q"]),s.QUEUE)
    g = load(local,Path(os.environ["GT173"]),s.TRUTH)
    need(a.SCORE==SCORE and a.LABEL==LABEL and a.ORDER==ORDER and a.JOBS==JOBS and
         sorted(sum(a.PARTITIONS.values(),[]))==ORDER,"driver identity")
    a.q,a.s,a.g = q,s,g
    return a


def expected(a,evidence):
    q,s,g = a.q,a.s,a.g
    return dict(round=175, mode="D2", label=a.LABEL, guarded=True, approval=evidence,
                monitor=q.MONITOR, monitor_every=0, correction="skip propagation term only for empty final mask",
                order=ORDER, partitions=a.PARTITIONS, commit=q.DP_PIN, trainer=q.TRAIN, extractor=q.MESH,
                batch=a.BATCH, seed_script=a.RNG, seed_calls=[22, 0], effective_default_seed=0,
                driver=GUARDED, queue=s.QUEUE, scorer=a.SCORE, evaluator=s.SCRIPTS, gt=s.TRUTH,
                inputs=q.SCANS, camera_ids=[22, 25, 28], overlap="small_overlap",
                truth={str(n): {name: g.GT[name][-1] for name in g.names(n)} for n in ORDER},
                train=q.train_options("SOURCE", "MODEL"),
                extract={str(n): q.mesh_options(n, "MODEL") for n in ORDER},
                primary_score="author", native_mesh=a.MESH, recovery="validated stage boundaries only")


def group_context(v,local,name):
    a = bootstrap(local)
    j = safe(v,v/name)
    root = safe(j,j/"out/R175/guarded")
    a.j,a.root = j,root
    return NS(a=a,j=j,root=root,v=v,files={},scans=a.PARTITIONS[name],device=None,
              dp=None,software=None,sessions={},plan=None,stamp=None)


def plan_check(c,reviewed=None):
    a = c.a
    check(c,c.j/DRIVER,GUARDED)
    obj = read(c,c.root/"plan.json")
    proof = obj["approval"]
    need(proof["manifest"]==str(c.v/REVIEW) and
         (reviewed is None or reviewed==proof["reviewed_sha"]),"wrong review")
    approval = a.approval(c.v/REVIEW,proof["reviewed_sha"])
    need(obj==expected(a,approval),"unexpected deployment plan")
    c.stamp = digest(json.dumps(obj,sort_keys=True).encode())
    a.plan_id,a.plan = c.stamp,obj
    c.plan = obj
    return c.stamp


def inventory(c,n):
    """Inspect open and old attempts without treating their partial outputs as measurements."""
    parent = safe(c.j,c.root/f"scan{n}")
    out = dict(geometry=[],author=[],fixed23=[])
    for d in sorted(parent.glob("attempt-*")):
        need(safe(parent,d).is_dir() and re.fullmatch(r"attempt-\d+",d.name),d)
        stages = []
        for p in [d/"train",*sorted(d.glob("extract-*"))]:
            f = safe(d,p/"status.json")
            if f.is_file():
                st = live(d,f)
                key = "train" if p.name=="train" else "extract"
                need(st["scan"]==n and st["attempt"]==str(d) and st["plan"]==c.stamp and
                     st[key]["log"]==str(p/(key+".log")),("foreign stage",f))
                stages.append(dict(folder=p.name,rc=st[key].get("rc"),pid=st[key].get("pid")))
        out["geometry"].append(dict(path=str(d),stages=stages,
                             sealed=safe(d,d/"complete.json").is_file()))
    for proto in PROTOCOLS:
        p = safe(c.j,c.j/f"out/scores/{LABEL}/{proto}/scan{n}")
        for d in sorted(p.glob("attempt-*")):
            need(safe(p,d).is_dir() and re.fullmatch(r"attempt-\d+",d.name),d)
            f = safe(d,d/"exit.json")
            entry = dict(path=str(d),rc=live(d,f)["rc"] if f.is_file() else None)
            out[proto].append(entry)
    return out


def deployment(c,wd,train):
    a = c.a
    with safe(wd,wd/"events.jsonl").open("rb") as f:
        launch = parse(f.readline())
    dp = safe(c.j,Path(launch["cwd"]))
    need(not c.dp or c.dp==dp,"mixed author checkout")
    monitor = safe(c.j,Path(train["command"][3]))
    if c.dp is None:
        c.dp = a.dp = dp
        a.monitor_path = monitor
        check(c,monitor,a.q.MONITOR)
        files = {"train.py":a.q.TRAIN,"render_and_mesh_extract.py":a.q.MESH,
                 "scripts/run_dtu_sparse_parallel.py":a.BATCH,"utils/general_utils.py":a.RNG}
        files.update({"scripts/dtu_eval/"+k:v for k,v in a.s.SCRIPTS.items()})
        for k,h in files.items():
            check(c,dp/k,h)
    need(a.monitor_path==monitor,"mixed monitors")
    exe = train["command"][0]
    need(Path(exe).is_absolute(),"invalid interpreter")
    a.sys = NS(executable=exe)


def check_session(c,n,wd,state,phase):
    folder = safe(wd,Path(state[phase]["log"])).parent
    status = read(c,folder/"status.json")
    d = safe(c.root,Path(status["session"]))
    need(d.parent==c.root and re.fullmatch(r"run-\d+",d.name),d)
    if d not in c.sessions:
        candidate = read(c,d/"candidate.json")
        need(candidate==c.plan,"mixed candidates")
        pre = read(c,d/"preflight.json")
        test = read(c,d/"regression.json")
        need(pre["plan"]==c.stamp and not pre["errors"] and test["cpu"] is True
             and test["other_branch_changes"] is False,"preflight")
        for key,count in (("multi",4),("single",1),("empty",0)):
            r = test["cases"][key]
            need(r["count"]==count and r["skipped"] is (count==0) and r["exact"] is True and
                 len(r["protected"])==8 and all(math.isfinite(x) for x in r["protected"]),
                 ("regression",key))
        run = live(d,d/"run.json")
        need(run["plan"]==c.stamp and run["label"]==LABEL and run["session"]==str(d) and
             run["argv"][0]==str(c.j/DRIVER) and run["argv"][1]=="run","run identity")
        argv = run["argv"]
        need(argv[argv.index("--manifest")+1]==str(c.v/REVIEW) and
             argv[argv.index("--reviewed-sha")+1]==c.plan["approval"]["reviewed_sha"] and
             run["protocol"]=="both" and run["requested"] and
             len(set(run["requested"]))==len(run["requested"]) and
             set(run["requested"])<=set(c.scans),"requested scans or review")
        need(set(pre["inputs"])==set(pre["truth"])=={str(k) for k in run["requested"]},"preflight partition")
        c.sessions[d] = (pre,run)
    pre,run = c.sessions[d]
    device = status["device"]
    need(n in run["requested"] and pre["inputs"][str(n)]==state["source"] and
         pre["truth"][str(n)]==c.plan["truth"][str(n)] and
         device==run["gpu"][0]==run["device"] and
         re.fullmatch(r"GPU-[a-fA-F0-9-]{36}",device) and (not c.device or c.device==device),
         ("GPU or preflight mismatch",n))
    c.device = device
    need(state["gpu"][phase]==c.a.gpu_record(state[phase]),("telemetry changed",phase))


def geometry(c,n,row):
    a = c.a
    f = c.root/f"scan{n}/complete.json"
    st = read(c,f)
    wd = safe(f.parent,Path(st["attempt"]))
    records = row["attempts"]["geometry"]
    need([t["path"] for t in records if t["sealed"]]==[str(wd)] and
         records[-1]["path"]==str(wd),("ambiguous training attempt",n))
    deployment(c,wd,st["train"])
    need(a.validate(n)==st and read(c,wd/"complete.json")==read(c,wd/"status.json")==st,
         "export changed")
    start = read(c,wd/"start.json")
    need(start["plan"]==c.stamp and start["scan"]==n and start["source"]==st["source"] and
         start["command"]==st["train"]["command"],"attempt identity")
    need(st["train"]["log"]==str(wd/"train/train.log") and
         re.fullmatch(r"extract-\d+",Path(st["extract"]["log"]).parent.name),"stage paths")
    for phase in ("train","extract"):
        check_session(c,n,wd,st,phase)
    hist = a.trace(n,wd,st["train"])
    need(hist==st["trace"]==read(c,wd/"trained.json")["trace"] and
         hist["skips"]==hist["empty"]==len(hist["skip_steps"]) and hist["steps"]==10000,
         "trace or skip mismatch")
    for key in ("field","mesh"):
        need(a.q.ply_status(safe(wd,Path(st[key]["path"])))==st[key],("PLY contents",key))
    req = a.score_request(n,"author")
    need(req["receipt"]==c.files[str(f)] and req["truth"]==c.plan["truth"][str(n)],"training or GT changed")
    row.update(complete=str(f),receipt=req["receipt"],attempt=str(wd),trace=hist,device=c.device,
               field=st["field"],mesh=st["mesh"],terminal_field_finite=st["field"]["bad"]==0,
               monitor_finite=hist["finite"],input=st["source"],truth=req["truth"])
    return req


def distances(core,raw,req,score):
    z = raw["metrics"]
    core.validate(score,z)
    need(all(type(v) in (int,float) and math.isfinite(v) for v in score.values()) and
         abs(score["overall"]-(score["mean_d2s"]+score["mean_s2d"])/2)<1e-10,"CD mismatch")
    art = raw["artifacts"]
    n = req["scan"]
    need(set(art)=={"culled_mesh.ply","fuse_post.ply",f"vis_{n:03d}_d2s.ply",f"vis_{n:03d}_s2d.ply"}
         and all(size>0 and pin(h) for size,h in art.values()) and
         art["fuse_post.ply"]==[Path(req["mesh"]["path"]).stat().st_size,req["mesh_sha"]] and
         art["culled_mesh.ply"][1]==raw["converted"]["sha256"] and raw["converted"]["bad"]==0
         and raw["converted"]["faces"]>0 and raw["downsampled"]>0,"scored mesh artifacts")
    outside = {}
    for side in ("d2s","s2d"):
        m = z[side]
        pin(m["sha256"])
        total,below = m["total"],m["below20"]
        need(type(total) is type(below) is int and 0<below<=total and
             0<=m["hits1"]<=m["hits5"]<=below/total+1e-10 and
             all(math.isfinite(m[k]) for k in ("mean","keep","cap20")) and
             0<=m["keep"]<20 and 0<=m["cap20"]<=20 and m["mean"]+1e-6>=m["cap20"],
             ("distance range",side))
        need(abs(m["cap20"]-((total-below)*20+below*m["keep"])/total)<1.e-5,("cap20",side))
        outside[side] = dict(total=total,below20=below,excluded=total-below,
                             excluded_fraction=(total-below)/total)
    for key in ("keep","cap20","mean"):
        need(abs(z[key]-(z["d2s"][key]+z["s2d"][key])/2)<1.e-10,key)
    for k in ("1","5"):
        p,r = (z[d]["hits"+k] for d in ("d2s","s2d"))
        need(abs(z["F"+k]-200*p*r/max(1e-12,p+r))<1.e-9,"F"+k)
    return dict(**score,F1=z["F1"],F5=z["F5"],cap20=z["cap20"],untrimmed=z["mean"],outside=outside)


def evaluation(c,n,proto,req,history):
    root = safe(c.j,c.j/f"out/scores/{LABEL}/{proto}/scan{n}")
    f = root/"complete.json"
    rec = read(c,f)
    wd = safe(root,Path(rec["attempt"]))
    need(wd.parent==root and re.fullmatch(r"attempt-\d+",wd.name) and
         [r["path"] for r in history if r["rc"]==0]==[str(wd)] and history[-1]["path"]==str(wd),
         ("ambiguous score",n,proto))
    need((rec["scan"],rec["mode"],rec["protocol"])==(n,LABEL,proto) and
         set(rec["files"])==FILES,"score receipt")
    files = {}
    for name,h in rec["files"].items():
        if name.endswith(".json"):
            files[name] = read(c,wd/name,h)
        else:
            check(c,wd/name,h)
    expected_req = dict(req,protocol=proto,seed=None if proto=="author" else 23)
    need(files["request.json"]==expected_req and rec["field_bad"]==req["field"]["bad"] and
         rec["field_total"]==req["field"]["vertices"] and rec["mesh"]==req["mesh_sha"],
         ("wrong export, score protocol or seed",n,proto))
    proc = files["process.json"]
    cmd = proc["command"]
    end = files["exit.json"]
    need(Path(cmd[0]).is_absolute() and cmd[1:]==["-Bu",str(c.j/DRIVER),LABEL,str(n),
         "--protocol",proto,"--worker",str(wd)] and end["rc"]==0 and
         proc["start"]==end["start"]<=end["stop"] and proc["pid"]>0,"scoring worker")
    calls = files["commands.json"]
    scratch = safe(c.j/"tmp",Path(calls["author"][2])).parent
    base = c.dp/"scripts/dtu_eval"
    need(scratch.parent==c.j/"tmp" and scratch.name.startswith(f"score-{n}-") and
         calls["author"]==[str(base/"evaluate_single_scene.py"),"--input_mesh",str(scratch/"fuse_post.ply"),
                            "--scan_id",str(n),"--dataset_dir",str(c.j/"data/small_overlap"),
                            "--DTU",str(c.j/"data/dtu_mesh_eval"),"--data_type","small_overlap"]
         and calls["metric"]==[str(base/"eval.py"),"--data",str(scratch/"culled_mesh.ply"),
                               "--scan",str(n),"--mode","mesh","--dataset_dir",str(c.j/"data/dtu_mesh_eval"),
                               "--vis_out_dir",str(scratch)] and 0<len(calls["cpus"])<=2,
         "metric invocation")
    software = {k:calls[k] for k in SOFT}
    need(all(software.values()) and (c.software is None or c.software==software),"inconsistent scoring versions")
    c.software = software
    raw = files["distances.json"]
    need(files["results.json"]==rec["results"] and all(rec[k]==raw["metrics"][k]
         for k in ("F1","F5","cap20")),"metric receipt")
    metrics = distances(c.a.s,raw,req,rec["results"])
    return dict(metrics,complete=str(f),receipt=c.files[str(f)],attempt=str(wd),
                protocol=proto,seed=expected_req["seed"],mesh_sha=req["mesh_sha"])


def partial_trace(c,n,record):
    """Unsealed snapshot, with no contribution to counts or scores."""
    wd = safe(c.root/f"scan{n}",Path(record["path"]))
    events = safe(wd,wd/"events.jsonl")
    if not events.is_file():
        return None
    out = dict(sealed=False,attempt=str(wd),steps=0,empty=0,skips=0,first=None,last_event=None)
    with events.open("rb") as f:
        size = out["snapshot_bytes"] = os.fstat(f.fileno()).st_size
        while f.tell()<size:
            line = f.readline(size-f.tell())
            if not line.endswith(b"\n"):
                break
            e = parse(line)
            k = e["event"]
            if out["last_event"] is None:
                need(k=="launch" and e["mode"]=="D2" and e["monitor"]==c.a.q.MONITOR and
                     e["train"]==c.a.q.TRAIN and e["every"]==0 and
                     e["command"][1:]==c.a.q.train_options(c.j/f"data/small_overlap/scan{n}",wd/"model"),
                     ("open launch",n))
            out["last_event"] = k
            if k in ("bad_initial","first_nonfinite"):
                out["first"] = e["step"]
            if k=="step":
                empty = e["metrics"].get("denom")==0
                need(e["step"]==out["steps"]+1 and e["skipped"] is empty,("open step",n,e["step"]))
                out["steps"] += 1
                out["empty"] += int(empty)
                out["skips"] += int(e["skipped"])
    return out


def inspect(c,n):
    row = dict(scan=n,job=c.j.name,scores={},issues=[],attempts={},status="pending")
    try:
        row["attempts"] = history = inventory(c,n)
        geom = history["geometry"]
        done = safe(c.root,c.root/f"scan{n}/complete.json")
        if not done.exists():
            need(not any(safe(c.j,c.j/f"out/scores/{LABEL}/{k}/scan{n}/complete.json").exists()
                         for k in PROTOCOLS),"orphan score")
            if geom:
                stages = geom[-1]["stages"]
                row["partial"] = partial_trace(c,n,geom[-1])
                row["status"] = ("stage_failed" if stages and stages[-1]["rc"] not in (None,0)
                                 else "attempt_open")
            return row
        req = geometry(c,n,row)
        row["status"] = "exported"
        for proto in PROTOCOLS:
            p = safe(c.j,c.j/f"out/scores/{LABEL}/{proto}/scan{n}/complete.json")
            if p.exists():
                try:
                    row["scores"][proto] = evaluation(c,n,proto,req,history[proto])
                except Exception as exc:
                    row["issues"].append([proto,repr(exc)])
            elif history[proto] and history[proto][-1]["rc"] not in (None,0):
                row["status"] = "score_failed"
        if len(row["scores"])==2:
            row["status"] = "complete"
    except Exception as exc:
        row["issues"].append(["geometry",repr(exc)])
    if row["issues"]:
        row["status"] = "invalid"
    return row


def run_history(c):
    records = []
    for d in sorted(c.root.glob("run-*")):
        need(safe(c.root,d).is_dir() and re.fullmatch(r"run-\d+",d.name),d)
        log = safe(d,d/"run.json")
        exitfile = safe(d,d/"exit.json")
        r = live(d,log) if log.exists() else {}
        result = live(d,exitfile) if exitfile.exists() else None
        records.append(dict(path=str(d),requested=r.get("requested"),plan=r.get("plan"),
                            errors=r.get("errors"),exported=r.get("exported"),scored=r.get("scored"),
                            exit=result))
    return records


def baseline(v,a,manifest,h):
    """Only original author output. Fixed-seed unified CD cannot fill fixed23 here."""
    j = safe(v,v/D0)
    root = safe(j,j/AUDIT)
    need(manifest==root/"manifest.json","D0 must be the sealed independent batch")
    c = NS(j=j,files={})
    table = read(c,manifest,h)
    need(set(table)=={"scenes.csv","report.json","brief.txt"}|{f"scan{n}.json" for n in ORDER},
         "D0 manifest layout")
    for k in ("scenes.csv","brief.txt"):
        check(c,root/k,table[k])
    report = read(c,root/"report.json",table["report.json"])
    src = safe(j,j/"official-mast3r/DP-GS")
    summary = report["summary"]
    scripts = report["source"]["scripts"]
    need(report["program"]==OFFICIAL and report["root"]==str(src) and
         report["source"]["commit_reference"]==a.q.DP_PIN and not report["source"]["errors"] and
         report["batch_rc"]["train"]==report["batch_rc"]["eval"]==0 and
         summary["complete"] is True and all(summary["checks"].values()) and
         summary["validated_scores"]==15 and summary["all_15"]["scans"]==ORDER and
         scripts["train.py"]==a.q.TRAIN and scripts["render_and_mesh_extract.py"]==a.q.MESH and
         all(scripts["scripts/dtu_eval/"+k]==val for k,val in a.s.SCRIPTS.items()),"D0 source or closure")
    records = []
    for n in ORDER:
        item = f"scan{n}.json"
        row = read(c,root/item,table[item])
        folder = safe(j,src/f"output/DTU/scan{n}_mast3r_sfm_small_overlap")
        out = folder/"train/ours_10000"
        tr,ev = row["training"],row["evaluation"]
        mesh = row["geometry"]["post"]
        truth = {key:a.g.GT[key][-1] for key in a.g.names(n)}
        sig = digest(json.dumps(truth,sort_keys=True,separators=(",",":")).encode())
        need(row["scan"]==n and row["model"]==str(folder) and row["complete"] is True and
             row["status"]==dict(train="complete",mesh="complete",eval="complete") and
             tr["input"]==a.q.SCANS[str(n)] and ev["gt"]==sig and
             n==ORDER[ev["printed_matches"][0]],("D0 identities",n))
        for item,p in ((tr["field"],folder/a.FIELD),(mesh,folder/a.MESH)):
            ply = a.q.ply_status(safe(j,p))
            keys = ("sha256","path","bad","vertices","columns")
            need(all(item[k]==ply[k] for k in keys) and
                 (item is not mesh or (item["bad"]==0 and item["faces"]==ply["faces"]>0)),
                 ("D0 field or mesh",n))
        results = ev["result_file"]
        score = read(c,out/"results.json",results["sha256"])
        need(results["path"]==str(out/"results.json") and ev["metrics"]==score and
             set(score)==set(NAMES) and all(0<=z<20 for z in score.values()) and
             abs(score["overall"]-(score["mean_d2s"]+score["mean_s2d"])/2)<1.e-10,
             ("D0 score",n))
        records.append(dict(scan=n,field=tr["field"],mesh=mesh,scores={"author":score},
                            terminal_field_finite=tr["field"]["bad"]==0,trace=None))
    need(summary["nonfinite_rows"]==sum(r["field"]["bad"] for r in records) and
         summary["field_rows"]==sum(r["field"]["vertices"] for r in records) and
         abs(summary["all_15"]["mean_cd_mm"]-fmean(r["scores"]["author"]["overall"]
                                                  for r in records))<1e-10,"D0 summary")
    stable(c)
    return dict(manifest=str(manifest),sha256=h,records=records,files=c.files,
                fixed23=None,scope="A800 original author only. Empty masks and exclusions unobserved.")


def stable(c):
    for path,h in c.files.items():
        need(sha(safe(c.j,Path(path)))==h,("changed while auditing",path))


def describe(rows,proto):
    import numpy as np
    need([r["scan"] for r in rows]==ORDER,"full group required")
    stats = [r["scores"][proto] for r in rows]
    keys = list(NAMES)
    if "F1" in stats[0]:
        keys += ["F1","F5","cap20","untrimmed"]
    cd = [s["overall"] for s in stats]
    q1,q3 = map(float,np.quantile(cd,[.25,.75]))
    fence = q3+1.5*(q3-q1)
    result = dict(n=len(cd),means={k:fmean(m[k] for m in stats) for k in keys},median=median(cd),
                  worst_scan=ORDER[cd.index(max(cd))],worst=max(cd),upper_fence=fence,
                  high_cd=[n for n,x in zip(ORDER,cd) if x>fence])
    if "outside" in stats[0]:
        result["outliers20"] = {}
        for side in ("d2s","s2d"):
            arr = [m["outside"][side] for m in stats]
            result["outliers20"][side] = dict(mean_scene_fraction=fmean(z["excluded_fraction"] for z in arr),
                    excluded_points=sum(z["excluded"] for z in arr),points=sum(z["total"] for z in arr))
    return result


def paired(rows,ref):
    import numpy as np
    need([r["scan"] for r in rows]==[r["scan"] for r in ref]==ORDER,"incomplete pairing")
    diff = [{k:d["scores"]["author"][k]-b["scores"]["author"][k] for k in NAMES}
            for d,b in zip(rows,ref)]
    x = np.array([r["overall"] for r in diff],dtype=float)
    i = np.random.default_rng(173180).integers(0,len(x),size=(100000,len(x)))
    samples = x[i].mean(axis=1)
    loo = (x.sum()-x)/(len(x)-1)
    return dict(definition="V100 D2 minus A800 original D0, author protocol. Different runs and devices.",
                per_scan={str(n):d for n,d in zip(ORDER,diff)},
                means={k:fmean(d[k] for d in diff) for k in NAMES},median=float(np.median(x)),
                WTL=[int((x<0).sum()),int((x==0).sum()),int((x>0).sum())],
                worst=dict(scan=ORDER[int(x.argmax())],delta=float(x.max())),
                loo=[float(loo.min()),float(loo.max())],seed=173180,paired_bootstrap=100000,
                ci90=np.quantile(samples,[.05,.95]).tolist(),ci95=np.quantile(samples,[.025,.975]).tolist())


def collect(contexts,opts):
    issues,rows,groups = [],[],{}
    report = dict(schema="r175.guardreport.1",program=sha(HERE),driver=GUARDED,
                  mode="strict" if opts.strict else "progress",issues=issues,jobs=groups,rows=rows,
                  complete=False,comparison=None,d0=None,stats=None,
                  d0_note="No original author audit requested. Manual alignment pending.",
                  scope="Separate training runs. fixed23 is not unified. Histories are observational.")
    for c in contexts:
        job = groups[c.j.name] = dict(root=str(c.root),scans=c.scans)
        try:
            job["runs"] = run_history(c)
            for parent in [c.root,*[c.j/f"out/scores/{LABEL}/{k}" for k in PROTOCOLS]]:
                safe(c.j,parent)
                for p in parent.glob("scan*"):
                    need(safe(parent,p).name in {f"scan{n}" for n in c.scans},("crossed partition",p))
            if not safe(c.root,c.root/"plan.json").exists():
                need(not any(c.root.glob("scan*")) and
                     not any((c.j/f"out/scores/{LABEL}").glob("*/scan*")),"unplanned outputs")
                job["waiting_for_plan"] = True
                continue
            job["plan"] = plan_check(c,opts.reviewed_sha)
            job["approval"] = c.plan["approval"]
            for n in c.scans:
                r = inspect(c,n)
                rows.append(r)
                if r["issues"]:
                    issues.append([n,r["issues"]])
                print("CHECK175",n,r["status"],list(r["scores"]),flush=True)
            job.update(software=c.software,device=c.device,source=str(c.dp) if c.dp else None,files=c.files)
            stable(c)
        except Exception as exc:
            issues.append([c.j.name,repr(exc)])
    if len({c.stamp for c in contexts if c.stamp})>1:
        issues.append("different reviewed plans")
    if len({json.dumps(c.software,sort_keys=True) for c in contexts if c.software})>1:
        issues.append("different evaluation environments")
    if contexts[0].device and contexts[0].device==contexts[1].device:
        issues.append("same device assigned to both partitions")
    for c in contexts:
        present = {r["scan"] for r in rows}
        for n in c.scans:
            if n not in present:
                status = "waiting" if groups[c.j.name].get("waiting_for_plan") else "invalid"
                rows.append(dict(scan=n,status=status,job=c.j.name,attempts={},scores={},issues=[]))
    rows.sort(key=lambda r:r["scan"])
    need([r["scan"] for r in rows]==ORDER,"partition coverage")
    if opts.d0_manifest:
        try:
            report["d0"] = baseline(contexts[0].v,contexts[0].a,opts.d0_manifest,opts.d0_sha)
            report["d0_note"] = "Original A800 author scores only. D0 fixed23 unavailable."
        except Exception as exc:
            issues.append(["D0",repr(exc)])
            report["d0_note"] = "Requested D0 audit failed. Pairing withheld."
    verified = [r for r in rows if "trace" in r and r["status"]!="invalid"]
    report["counts"] = dict(exports=len(verified),scores={k:sum(k in r["scores"] for r in verified)
                    for k in PROTOCOLS},field_nonfinite=[r["scan"] for r in verified if not r["terminal_field_finite"]],
                    step_nonfinite=[r["scan"] for r in verified if not r["monitor_finite"]],
                    field_bad=sum(r["field"]["bad"] for r in verified),
                    field_rows=sum(r["field"]["vertices"] for r in verified),
                    steps=sum(r["trace"]["steps"] for r in verified),
                    active=sum(r["trace"]["active"] for r in verified),
                    empty=sum(r["trace"]["empty"] for r in verified),skips=sum(r["trace"]["skips"] for r in verified),
                    skipped_scenes=[r["scan"] for r in verified if r["trace"]["skips"]])
    if all(r["status"]=="complete" for r in rows) and not issues:
        report["stats"] = {k:describe(rows,k) for k in PROTOCOLS}
        if report["d0"]:
            ref = report["d0"]["records"]
            report["d0"]["stats"] = describe(ref,"author")
            report["comparison"] = paired(rows,ref)
        report["complete"] = True
    return report


def write_outputs(out,report):
    lines = ["GUARD175 "+("COMPLETE" if report["complete"] else "INCOMPLETE"),
             "CHECKED "+json.dumps(report["counts"],sort_keys=True),
             "scan status  field_bad/total   empty/skips  first_bad  author_mm  fixed23_mm  D0_author_mm"]
    ref = {r["scan"]:r for r in report["d0"]["records"]} if report["d0"] else {}
    table = []
    def num(v):
        return "-" if v is None else f"{v:.6f}"
    for r in report["rows"]:
        n = r["scan"]
        tr,field = r.get("trace",{}),r.get("field",{})
        baseline_row = ref.get(n,{})
        item = dict(scan=n,job=r["job"],status=r["status"],receipt=r.get("receipt"),
                    attempt=r.get("attempt"),bad=field.get("bad"),total=field.get("vertices"),
                    terminal_field_finite=r.get("terminal_field_finite"),
                    D0_bad=baseline_row.get("field",{}).get("bad"),
                    D0_total=baseline_row.get("field",{}).get("vertices"))
        for key in ("steps","active","pre_zero","inactive","singletons","empty","skips",
                    "skip_steps","first","bad_steps","finite"):
            item[key] = tr.get(key)
        for proto in PROTOCOLS:
            z = r["scores"].get(proto,{})
            for key in (*NAMES,"F1","F5","cap20","untrimmed","receipt","mesh_sha"):
                item[proto+"_"+key] = z.get(key)
            for side in ("d2s","s2d"):
                vals = z.get("outside",{}).get(side,{})
                for key in ("excluded","total","excluded_fraction"):
                    item[proto+"_"+side+"_"+key] = vals.get(key)
        for key in NAMES:
            item["D0_author_"+key] = baseline_row.get("scores",{}).get("author",{}).get(key)
            item["delta_author_"+key] = (report["comparison"]["per_scan"][str(n)][key]
                                         if report["comparison"] else None)
        table.append(item)
        lines.append(f"{n:3d} {r['status']:14s} {field.get('bad','-')}/{field.get('vertices','-')} "
                     f"{tr.get('empty','-')}/{tr.get('skips','-')} {tr.get('first') or ('0' if tr.get('first')==0 else '-')} "
                     f"{num(item['author_overall'])} {num(item['fixed23_overall'])} {num(item['D0_author_overall'])}")
        if r.get("partial"):
            live_stats = r["partial"]
            lines.append(f"  OPEN step={live_stats['steps']} empty={live_stats['empty']} "
                         f"skips={live_stats['skips']} first={live_stats['first']} last={live_stats['last_event']}")
        if r["issues"]:
            lines.append("  "+repr(r["issues"]))
        for k,previous in r["attempts"].items():
            for attempt in previous:
                if k=="geometry":
                    if not attempt["sealed"] or any(x["rc"] not in (None,0) for x in attempt["stages"]):
                        lines.append("  HISTORY "+str(attempt))
                elif attempt["rc"] not in (None,0):
                    lines.append("  FAILED "+k+" "+str(attempt))
    lines.append(report["d0_note"])
    for k,stats in (report["stats"] or {}).items():
        lines.append(f"{k} mean CD={stats['means']['overall']:.6f} d2s={stats['means']['mean_d2s']:.6f} "
                     f"s2d={stats['means']['mean_s2d']:.6f} median={stats['median']:.6f} "
                     f"high_CD={stats['high_cd']} outside20="+json.dumps(stats["outliers20"]))
    if report["comparison"]:
        p = report["comparison"]
        lines.append(f"D0 author={report['d0']['stats']['means']['overall']:.6f} "
                     f"D2-D0={p['means']['overall']:+.6f} W/T/L={p['WTL']} 95%={p['ci95']}")
        lines.append(p["definition"])
    lines.extend("REJECTED "+repr(issue) for issue in report["issues"])
    save(out,"summary.json",report)
    with (out/"scenes.csv").open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with (out/"brief.txt").open("x",encoding="utf8") as f:
        for line in lines:
            print(line,file=f)
            print(line,flush=True)
    save(out,"manifest.json",{k:sha(out/k) for k in ("summary.json","scenes.csv","brief.txt")})
    print("MANIFEST175",out/"manifest.json",sha(out/"manifest.json"),flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--progress",action="store_true")
    mode.add_argument("--strict",action="store_true")
    parser.add_argument("--reviewed-sha",type=pin,help="optional independent pin of the g1 reviewed manifest")
    parser.add_argument("--d0-manifest",type=Path,help="optional original A800 audit manifest")
    parser.add_argument("--d0-sha",type=pin)
    opts = parser.parse_args(argv)
    need(bool(opts.d0_manifest)==bool(opts.d0_sha),"supply both A800 references")
    return opts


def main():
    opts = arguments()
    v,j = [Path(os.environ[k]) for k in ("V","J")]
    need(__debug__ and sys.platform=="linux" and v.name=="VRLab" and
         v.parts[:3]==("/","XYAIFS00","HOME") and v.resolve(strict=True)==v and j.parent==v and
         j.name in JOBS and j.resolve(strict=True)==j and
         sha(safe(j,HERE))==pin(os.environ["GUARDREPORT_SHA"]),"deployment")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    out = safe(j,j/f"out/R175/guardreport/{time.time_ns()}")
    out.mkdir(parents=True)
    print("OUTPUT175",out,flush=True)
    try:
        report = collect([group_context(v,j,key) for key in JOBS],opts)
        write_outputs(out,report)
        return int(bool(report["issues"]) or (opts.strict and not report["complete"]))
    except Exception:
        with (out/"error.txt").open("x",encoding="utf8") as f:
            traceback.print_exc(file=f)
        raise


if __name__=="__main__":
    sys.exit(main())
