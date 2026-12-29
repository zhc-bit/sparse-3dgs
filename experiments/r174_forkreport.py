"""R174 scan110 seed-2 fork audit. Read-only source inspection, CPU only.

Keep the seedfork environment including SEED_ORIGIN. Export FORKREPORT_SHA.
SEEDFORK can point to the original deployed r174_seedfork.py.
--attempt takes .../out/R174/scan110/attempt-<ns>, not its D1 subdirectory.
--strict requires paired diagnostics and all three verified fixed23 scores.
No snapshots are deserialized. No training, mesh extraction or scoring runs.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
from types import ModuleType

HERE = Path(__file__).absolute()
DRIVER = "92e2a0511175539fc56915c154c12da7757a4cfca31ee6ef9b913dfe945bb889"
STATS = "79314bfe844d14df19a274267d4a1905ac58bdb41af2824df2cf1e75290bb268"
N, STEP = 110, 7814
TRIALS = ("seed_D1","replay_D1","replay_D2")
TERMS = ("image_loss","normal_loss","ncc_loss","scale_delta","gt_normal_loss","depth_smooth_loss")
GUIDED = "normal_guided_depth_loss"


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def pin(h):
    need(type(h) is str and re.fullmatch(r"[a-f0-9]{64}",h),"expected SHA256")
    return h


def unique(pairs):
    x = dict(pairs)
    need(len(x)==len(pairs),"duplicate JSON key")
    return x


def parse(text):
    return json.loads(text,object_pairs_hook=unique,
                      parse_constant=lambda k:need(False,("nonfinite JSON",k)))


def safe(d,p):
    need(p.is_absolute() and d in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path,h):
    code = path.read_bytes()
    need(hashlib.sha256(code).hexdigest()==h,("deployment",path))
    obj = ModuleType(path.stem)
    obj.__file__ = str(path)
    exec(compile(code,str(path),"exec"),vars(obj))
    return obj


def observe(c,path,expected=None):
    p = safe(c.j,path)
    digest = sha(p)
    need((expected is None or digest==expected) and c.hashes.setdefault(str(p),digest)==digest,
         ("changed evidence",p))
    return digest


def read(c,p,expected=None):
    b = safe(c.j,p).read_bytes()
    key = hashlib.sha256(b).hexdigest()
    need((expected is None or key==expected) and c.hashes.setdefault(str(p),key)==key,
         ("inconsistent JSON",p))
    return parse(b)


def bootstrap(j):
    s = load(safe(j,j/"src/r174_seedstats.py"),STATS)
    f = load(safe(j,Path(os.environ.get("SEEDFORK",HERE.with_name("r174_seedfork.py")))),DRIVER)
    need(f.STATS==STATS and (f.N,f.SEED,f.STEP)==(N,2,STEP),"fork adapter version")
    deps = {k:os.environ[k] for k in (*s.PINS,*s.ROOTS)}
    c = s.context(j,dict(deps,driver=str(s.FILE)))
    c.stats,c.f,c.hashes = s,f,{}
    c.base = safe(j,j/"out/R174/scan110")
    c.orig = safe(c.base,Path(os.environ["SEED_ORIGIN"]))
    need(c.orig.name=="complete.json" and c.orig.parent.name=="D1" and
         c.orig.parents[2]==c.base and re.fullmatch(r"attempt-\d+",c.orig.parents[1].name),"seed origin")
    c.ck = safe(c.orig.parent,c.orig.parent/"events.jsonl.fork.pt")
    observe(c,c.ck,f.FORK)
    observe(c,c.ck.with_suffix(".sha256"))
    need(c.ck.with_suffix(".sha256").read_text().strip()==f.FORK,"checkpoint sidecar")
    code = [(HERE,os.environ["FORKREPORT_SHA"]),(s.FILE,STATS),(f.HERE,DRIVER)]
    for p,h in code+[(Path(deps[k]),h) for k,h in s.PINS.items()]:
        observe(c,p,h)
    return c


def event_audit(c,d,t,iso):
    """Cross-check event counters and summarize the 100 steps strictly after the fork."""
    issue = None
    empties,skips,after,signals = [],[],[],[]
    count = 0
    predicted = 1 if d==c.orig.parent else STEP
    with safe(d,d/"events.jsonl").open("rb") as stream:
        for raw in stream:
            e = parse(raw)
            k,i = e["event"],e["step"]
            if k=="empty_final":
                need(issue is None,"duplicate empty marker")
                issue = e
            if k!="step":
                continue
            z = e["metrics"]
            bad = {a:b for a,b in z.items() if not math.isfinite(float(b))}
            need(i==predicted+count and not iso and type(e["skipped"]) is bool and
                 len(bad)==len(e["bad"]) and set(bad)==set(e["bad"]),("bad flags",i))
            count += 1
            if z.get("denom")==0:
                need(issue and issue["step"]==i and issue["pre"]==z["pre"] and z["pre"]>0 and
                     all(issue[k]==e[k] for k in ("counts","skipped","view","near"))
                     and len(e["counts"])==10 and e["counts"][-1]==0,("empty history",i))
                issue = None
                empties.append(i)
            need(issue is None,("stray empty marker",i))
            if e["skipped"]:
                need(z["denom"]==0 and z[GUIDED]==0,"unexpected skipped value")
                skips.append(i)
            if STEP<i<=STEP+100:
                after.append(dict(step=i,view=e["view"],near=e["near"],n=e["n"],
                                  bad=e["bad"],skipped=e["skipped"],denom=z.get("denom")))
            if i==STEP:
                signals = sorted(a for a in z if a.startswith("grad."))
                need(e==t["trigger"],"ambiguous trigger")
    need(issue is None and count==t["steps"] and len(empties)==t["empty"] and
         len(skips)==t["skips"] and count==(0 if iso else 10001-predicted),"trace length")
    if iso:
        return {}
    bad100 = [a["step"] for a in after if a["bad"]]
    need(len(after)==100==t["after_steps"] and len(bad100)==t["after_bad"] and
         t["after_finite"]==(not bad100),"100-step window")
    x = t["trigger"]
    z = x["metrics"]
    first = t.get("first_nonfinite")
    if first:
        need(first["step"]==t["first"] and set(first["bad"])<=set(first["metrics"]) and
             all(first["bad"][k]==first["metrics"][k] and not math.isfinite(float(first["bad"][k]))
                 for k in first["bad"]),"inconsistent first nonfinite record")
        if first["step"]==STEP:
            need(first["metrics"]==z and first["counts"]==x["counts"] and
                 first["pre"]==z.get("pre") and set(first["bad"])==set(x["bad"]) and
                 all(first[k]==x[k] for k in ("view","near")),"trigger witness mismatch")
    grad_bad = [k for k in signals if k in x["bad"]]
    witness = (first or {}).get("invalid_count_first_flat",{}) if t["first"]==STEP else {}
    need(all(k in witness and witness[k][0]>0 and witness[k][1]>=0 for k in grad_bad),
         "missing first gradient counts")
    return dict(pre=z.get("pre"),counts=x["counts"],numer=z.get("numer"),denom=z.get("denom"),
                guided=z.get(GUIDED),loss=z.get("loss"),other={k:z.get(k) for k in TERMS},bad=x["bad"],
                skipped=x["skipped"],empty_steps=empties,skip_steps=skips,
                gradients={k:z[k] for k in signals},bad_gradients=grad_bad,
                first_witness=witness,first_by_stage=t["first_bad_by_stage"],
                post100=after,post100_bad=bad100,post100_finite=not bad100)


def input_check(origin,test):
    a,b = origin["batch"],test.get("batch",{})
    restored,replay = test.get("restored",{}),test.get("replay",{})
    equal = dict(state=restored.get("matches") is True and
                 origin["fork"]["state"]==restored.get("actual")==restored.get("expected"),
                 checkpoint=origin["fork"]["sha256"]==replay.get("sha256"),
                 step=a["step"]==b.get("step")==STEP and restored.get("step")==replay.get("step")==STEP-1,
                 points=b.get("n")==replay.get("points")==a["n"])
    for k in ("args","cameras","device","torch","seed"):
        equal[k] = origin["setup"][k]==test["setup"].get(k)
    for k in ("view","near","n","rng"):
        equal[k] = a[k]==b.get(k)
    fields = sorted(set(a["inputs"])|set(b.get("inputs",{})))
    for k in fields:
        equal["inputs."+k] = a["inputs"].get(k)==b.get("inputs",{}).get(k)
    return dict(equal=equal,differences=[k for k,v in equal.items() if not v])

def sealed(c,d,role,mode,req,meta=None):
    f = safe(d,d/"complete.json")
    st = read(c,f)
    expected = dict(req,r174=dict(req["r174"],role=role))
    iso = role=="isolate"
    seed = role=="seed"
    start = 0 if seed else STEP
    need(d.name==("isolation" if iso else mode) and st==read(c,d/"status.json") and
         st["attempt"]==str(d) and st["mode"]==mode and all(st[k]==v for k,v in expected.items()) and
         st["status"]==("isolation_only" if iso else "exported_unscored"),("arm identity",d))
    if meta is not None:
        need(meta==dict(path=str(d),status=st["status"],trace=st.get("trace"),
                        field=st.get("field"),mesh=st.get("mesh")),"report arm mismatch")
    exe = st["train"]["command"][0]
    args = c.q.train_options(c.j/f"data/small_overlap/scan{N}",d/"model")
    cmd = [expected["r174"]["driver"],*args]
    invocation = dict(train=[exe,"-u","-B",cmd[0],"_worker",*args])
    if not iso:
        invocation["extract"] = [exe,"-u","-B","render_and_mesh_extract.py",*c.q.mesh_options(N,d/"model")]
    for stage,argv in invocation.items():
        run = st[stage]
        log = d/(stage+".log")
        need(run["rc"]==0 and run["command"]==argv and run["log"]==str(log) and
             0<=run["seconds"]<math.inf,("launcher",stage))
        observe(c,log)
    path = safe(d,d/"events.jsonl")
    event_sha = observe(c,path,st["events_sha256"])
    t = c.p.trace(path,STEP)
    recorded = read(c,d/"trace.json")
    need(recorded==(c.p.trace(path) if seed else t),"recorded trace changed")
    launch,setup,r = t["launch"],t["setup"],t["r174"]
    need(launch["train"]==c.q.TRAIN and launch["monitor"]==c.q.MONITOR and launch["mode"]==mode
         and launch["command"]==r["command"]==cmd and launch["cwd"]==str(c.dp)
         and launch["every"]==(250 if seed else 0)
         and r["target"]==start and r["seed"]==setup["seed"]==2
         and all(r[k]==expected["r174"][k] for k in ("role","driver","sha256"))
         and setup["model"]==str(d/"model") and setup["args"]["source_path"]==args[1]
         and sorted(setup["cameras"])==["0022","0025","0028"],"launch or seed")
    need(t["end"]=="complete" and "error" not in t and t["complete"]["first_nonfinite"]==t["first"]
         and "bad_initial" not in t and (not iso or t["complete"]["step"]==STEP),"worker completion")
    if seed:
        need("replay" not in t and "restored" not in t and t["first"]==STEP and t["empty"]==3
             and c.p.empty_fault(t) and t["fork"]["previous"]==STEP-1 and
             t["fork"]["path"]==str(c.ck) and t["fork"]["sha256"]==c.f.FORK and
             t["fork"]["size"]==c.ck.stat().st_size and pin(t["fork"]["state"]),"seed fork")
    else:
        need(t["replay"]["source"]==str(c.ck) and t["replay"]["sha256"]==c.f.FORK and
             t["replay"]["step"]==STEP-1 and "fork" not in t,"checkpoint replay")
    batch = t.get("batch")
    if batch:
        pin(batch["rng"])
        for h in batch["inputs"].values():
            pin(h)
        need(batch["step"]==STEP and batch["n"]>0,"trigger batch")
        if not iso:
            need(all(t["trigger"][k]==batch[k] for k in ("view","near","n")),"step vs batch")
    if seed:
        need(batch and batch["view"]=="0028" and batch["near"]=="0025" and
             {"pre_mask","final_mask","depth_pred","depth","rgb"}<=set(batch["inputs"]) and
             t["trigger"]["metrics"]["pre"]==1 and t["trigger"]["counts"]==[0]*10,
             "different seed trigger")
    observed = event_audit(c,d,t,iso)
    item = dict(path=str(d),role=role,mode=mode,status=st["status"],interpreter=exe,
                complete_sha256=c.hashes[str(f)],events_sha256=event_sha,setup=setup,batch=batch,
                restored=t.get("restored"),first=t["first"],steps=t["steps"],
                monitor_finite=t["finite"] if not iso else None,trigger=observed)
    if iso:
        need(not any(k in st for k in ("field","mesh","extract","trace")) and t["isolation"]
             and t["steps"]==0,"isolation output")
        for k,e in t["isolation"].items():
            need(e["step"]==STEP and type(e["active"]) is bool and (not e["active"] or
                 all(type(v) is int and v>=0 for v in e["bad"].values())),("isolation term",k))
        item["terms"] = t["isolation"]
        item["isolation_ok"] = c.p.isolation_ok(t)
    else:
        need(t["full"] and t["complete"]["step"]==10000 and
             st["trace"]=={k:t[k] for k in ("steps","first","finite","empty","skips")},"training summary")
        for k,rel in (("field","point_cloud/iteration_10000/point_cloud.ply"),
                      ("mesh","train/ours_10000/fuse_post.ply")):
            p = safe(d,d/"model"/rel)
            item[k] = c.q.ply_status(p)
            need(item[k]==st[k],("native PLY contents",k))
            observe(c,p,st[k]["sha256"])
        need(item["mesh"]["faces"]>0 and item["mesh"]["bad"]==0,"invalid native surface")
        item["field_finite"] = item["field"]["bad"]==0
    observe(c,path,event_sha)
    return item,t


def existing_score(c,key,row):
    f = Path(row["path"])/"complete.json"
    role,mode = row["role"],row["mode"]
    label = f"R174-{role}-{mode}-post-{row['complete_sha256'][:16]}"
    done = safe(c.j,c.j/f"out/scores/{label}/fixed23/scan{N}/complete.json")
    row["score_path"] = str(done)
    if not done.is_file():
        row["score"] = None
        return
    if key=="seed_D1":
        a = c.a
        os.environ["R174_DRIVER_SHA"] = c.stats.PINS["CAP"]
    else:
        os.environ["R174_DRIVER_SHA"] = DRIVER
        code = c.f.pin(Path(c.deploy["SCORE174"]),c.stats.PINS["SCORE174"])
        a = c.f.dynamic(c.f.adapt_score(code))
    req = a.request(c.j,c.dp,c.gt,c.q,c.s,f,False,"fixed23")
    need(req["label"]==label and req["receipt"]==row["complete_sha256"] and
         req["mesh_stage"]=="post" and req["native_post"]==row["mesh"]["sha256"]
         and req["field"]==row["field"] and req["mesh"]==row["mesh"] and
         req["run"]["events"]==row["events_sha256"] and req["adapter"]==sha(a.FILE)
         and req["density_mm"]==.2 and req["truncation_mm"]==20 and not req["mask_cull"],
         ("wrong score request",key))
    rec = read(c,done)
    row["score"] = ans = c.stats.validated_score(c,done,req)
    need(ans["receipt_sha256"]==c.hashes[str(done)] and
         abs((ans["mean_d2s"]+ans["mean_s2d"])/2-ans["overall"])<1.e-10,"score aggregation")
    for name,h in rec["files"].items():
        observe(c,safe(done.parent,Path(rec["attempt"])/name),h)
    wd = Path(rec["attempt"])
    cmd = read(c,wd/"process.json")["command"]
    need(cmd[1:]==["-Bu",str(a.FILE),label,str(N),"--protocol","fixed23","--worker",str(wd)],
         "score subprocess identity")


def find(c,request,args):
    matches = []
    for req in c.base.glob("attempt-*/request.json"):
        if read(c,req)==request:
            matches.append(req.parent)
    need(len(matches)<=1,"ambiguous replay batch")
    if args.attempt:
        need(matches==[safe(c.base,args.attempt)],"attempt does not match this seed and fork")
    if not matches:
        need(not args.report_sha256,"missing pinned report")
        return None,None
    d = matches[0]
    need(d.parent==c.base and re.fullmatch("attempt-[0-9]+",d.name),"attempt directory")
    file = safe(d,d/"report.json")
    if not file.exists() and not args.report_sha256:
        return d,None
    report = read(c,file,args.report_sha256)
    need(report["request"]==request,"replay report request")
    return d,report

def conclude(c,report,arms,traces):
    p = c.p
    origin,base = traces["seed_D1"],traces["replay_D1"]
    iso,d2 = traces.get("isolate_D1"),traces.get("replay_D2")
    test = None
    if base["first"]!=STEP or not p.same_input(origin,base):
        expected = "not_reproduced_no_D2"
    elif not (p.empty_fault(origin) and p.empty_fault(base)):
        expected = "other_first_failure_no_D2"
    elif not iso or not p.same_input(origin,iso) or not p.isolation_ok(iso):
        expected = "isolation_inconclusive_no_D2"
    else:
        need(d2 is not None,"D2 unexpectedly absent")
        test = p.pair_test(origin,base,d2)
        expected = "paired_diagnostics" if test["batch_equal"] else "batch_mismatch_no_attribution"
    wanted = {"replay_D1"}
    if expected!="not_reproduced_no_D2":
        wanted.add("isolate_D1")
    if test is not None:
        wanted.add("replay_D2")
    need(report["status"]==expected and report.get("test")==test and
         set(report["arms"])==wanted==set(arms)-{"seed_D1"} and "end" in report,
         "recorded gate outcome differs from a fresh trace review")
    reasons = []
    for key,item in arms.items():
        if key!="seed_D1":
            diffs = item["match"]["differences"]
            if diffs:
                reasons.append(key+": mismatch "+",".join(diffs))
            if item["interpreter"]!=arms["seed_D1"]["interpreter"]:
                reasons.append(key+": interpreter changed")
    if base["first"]!=STEP:
        reasons.append("replay_D1 first nonfinite step "+str(base["first"]))
    if not p.empty_fault(base):
        reasons.append("replay_D1 did not isolate zero over zero at the first fault")
    if iso is None:
        reasons.append("no isolated backward witness")
    elif not p.isolation_ok(iso):
        reasons.append("isolated bad scalar or gradient terms differ from the two required terms")
    if d2 is None:
        reasons.append("no protected replay")
    elif not test["step_corrected"]:
        reasons.append("protected step did not pass the original paired test")
    for key in ("seed_D1","replay_D1"):
        if not arms[key]["trigger"]["bad_gradients"]:
            reasons.append(key+": no invalid trigger gradient witnessed")
    if d2:
        a,b,w = [arms[k]["trigger"] for k in TRIALS]
        if not (a["counts"]==b["counts"]==w["counts"]==[0]*10 and
                a["pre"]==b["pre"]==w["pre"]==1 and a["numer"]==b["numer"]==w["numer"]==0):
            reasons.append("different propagation evidence")
        if not w["gradients"] or w["bad_gradients"] or not math.isfinite(float(w["loss"])):
            reasons.append("no finite protected backward witness")
        if not a["other"]==b["other"]==w["other"]:
            reasons.append("non-propagation loss terms differ from seed")
    if expected!="paired_diagnostics" or not test or not test["step_corrected"]:
        need(reasons,"no explanation for closed gate")
    result = dict(gate=expected,original_test=test,local_evidence=not reasons,
                  no_attribution_reasons=reasons,subsequent_100_finite=None,
                  complete_monitor_finite=None,terminal_field_finite=None)
    if d2:
        t = arms["replay_D2"]
        result.update(subsequent_100_finite=t["trigger"]["post100_finite"],
                      complete_monitor_finite=t["monitor_finite"],terminal_field_finite=t["field_finite"],
                      additional_skips=[x for x in t["trigger"]["skip_steps"] if x!=STEP])
        ref = arms["replay_D1"]["trigger"]["post100"]
        result["post100_camera_differences"] = [a["step"] for a,b in zip(ref,t["trigger"]["post100"])
            if (a["view"],a["near"])!=(b["view"],b["near"])]
    return result


def run(c,args):
    s = c.stats
    orig = c.orig
    observe(c,orig,args.origin_sha256)
    row = {}
    s.training(c,N,2,orig,row)
    need(row["fork_sha256"]==c.f.FORK,"different checkpoint")
    job = s.job_request(c,N,2)
    read(c,orig.parents[1]/"request.json")
    read(c,orig.parents[1]/"report.json")
    seed,origin = sealed(c,orig.parent,"seed","D1",job)
    existing_score(c,"seed_D1",seed)
    rec = dict(driver=str(c.f.HERE),sha256=DRIVER,role="replay",seed=2,target=STEP,checkpoint=str(c.ck),
               checkpoint_sha256=c.f.FORK,origin_events=seed["events_sha256"],
               origin_receipt=seed["complete_sha256"],pair=str(c.p.FILE),pair_sha256=s.PINS["PAIR"],
               capture_driver=s.PINS["CAP"],stats=STATS)
    req = dict(job,r174=rec)
    d,report = find(c,req,args)
    arms,traces = {"seed_D1":seed},{"seed_D1":origin}
    result = dict(schema="r174.forkreport.1",scan=N,seed=2,step=STEP,branch_after=STEP-1,
                  fork_state=origin["fork"]["state"],request=req,origin=str(orig),arms=arms,
                  attempt=str(d) if d else None,local_evidence=False,three_verified=False,cd_mm={},
                  scope="One recorded checkpoint, one protected rule. Terminal differences are descriptive.")
    if not d or report is None:
        result.update(gate="request_without_report" if d else "no_replay_request",
                      no_attribution_reasons=["no completed replay report for this checkpoint"])
    else:
        result.update(gate=report["status"],report_sha256=c.hashes[str(d/"report.json")])
        issues = []
        for key,meta in report["arms"].items():
            need(key in ("replay_D1","isolate_D1","replay_D2"),"unknown replay arm")
            role,mode = key.split("_")
            wd = safe(d,d/("isolation" if role=="isolate" else mode))
            need(meta["path"]==str(wd),"foreign arm path")
            if meta["status"]=="failed":
                state = read(c,wd/"status.json")
                need(state["status"]=="failed" and state["r174"]==dict(rec,role=role)
                     and state["attempt"]==str(wd) and state["mode"]==mode and state["scan"]==N,
                     "failed arm identity")
                info = dict(path=str(wd),status="failed",error=state["error"])
                errorlog = safe(wd,wd/"events.jsonl")
                if errorlog.is_file():
                    info["events_sha256"] = observe(c,errorlog)
                    t = c.p.trace(errorlog,STEP)
                    info.update(last=t["last"],first=t["first"],end=t["end"],
                                restored=t.get("restored"),match=input_check(origin,t))
                arms[key] = info
                issues.append(key+" failed: "+state["error"])
                continue
            row,t = sealed(c,wd,role,mode,req,meta)
            arms[key],traces[key] = row,t
            row["match"] = input_check(origin,t)
        if report["status"]=="started":
            issues.append("no terminal replay report")
        need(report.get("export_failures",0)==sum(x["status"]=="failed" for x in arms.values()),
             "failure accounting")
        if issues:
            result["no_attribution_reasons"] = issues
        else:
            result.update(conclude(c,report,arms,traces))
            if result["gate"]=="paired_diagnostics" and result["original_test"]["step_corrected"]:
                for key in TRIALS[1:]:
                    existing_score(c,key,arms[key])
    scores = {k:arms.get(k,{}).get("score") for k in TRIALS}
    result["cd_mm"] = {k:x["overall"] if x is not None else None for k,x in scores.items()}
    result["missing_scores"] = [k for k,v in scores.items() if v is None]
    result["three_verified"] = not result["missing_scores"]
    if result["three_verified"]:
        need(scores["seed_D1"]["software"]==scores["replay_D1"]["software"]==scores["replay_D2"]["software"],
             "mixed scoring versions")
        a,b,x = [result["cd_mm"][k] for k in TRIALS]
        result["descriptive_delta_mm"] = dict(replay_minus_seed=b-a,protected_minus_replay=x-b)
    for p,h in c.hashes.items():
        need(sha(safe(c.j,Path(p)))==h,("source changed while reading",p))
    result["evidence_sha256"] = c.hashes
    return result


def brief(r):
    lines = [f"FORK174 scan110 seed2 step7814 {r['gate']} local={r['local_evidence']}"]
    for key,val in r["arms"].items():
        if val["status"]=="failed":
            lines.append(f"{key} FAILED {val['error']}")
        elif key=="isolate_D1":
            lines.append("isolation "+str(val["isolation_ok"])+" bad-elements "+
                         str({k:sum(e["bad"].values()) for k,e in val["terms"].items() if e["active"]}))
        else:
            z = val["trigger"]
            cd = r["cd_mm"][key]
            text = "-" if cd is None else f"{cd:.6f}"
            lines.append(f"{key} fixed23={text} badPLY={val['field']['bad']}/{val['field']['vertices']} "
                         f"finite={val['monitor_finite']} first={val['first']}")
            lines.append(f"  mask {z['pre']} -> {z['counts']} skipped={z['skipped']} "
                         f"bad_grad={len(z['bad_gradients'])} bad100={len(z['post100_bad'])} "
                         f"empty={len(z['empty_steps'])} skips={len(z['skip_steps'])}")
    lines.extend("NO ATTRIBUTION "+x for x in r["no_attribution_reasons"])
    if r["missing_scores"]:
        lines.append("UNSCORED OR UNAVAILABLE "+",".join(r["missing_scores"]))
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attempt",type=Path)
    p.add_argument("--origin-sha256",type=pin)
    p.add_argument("--report-sha256",type=pin)
    p.add_argument("--strict",action="store_true")
    a = p.parse_args()
    v,j = (Path(os.environ[k]) for k in ("V","J"))
    need(__debug__ and sys.platform=="linux" and v.name=="VRLab" and v.parts[:3]==("/","XYAIFS00","HOME")
         and v.resolve(strict=True)==v and j==v/"r174-2918555-g1" and j.resolve(strict=True)==j
         and sha(safe(j,HERE))==pin(os.environ["FORKREPORT_SHA"]),"deployment")
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",GIT_OPTIONAL_LOCKS="0",PYTHONDONTWRITEBYTECODE="1")
    d = safe(j,j/f"out/R174/forkreport/{time.time_ns()}")
    d.mkdir(parents=True)
    print("OUTPUT174",d,flush=True)
    try:
        c = bootstrap(j)
        report = run(c,a)
        c.stats.save(d/"summary.json",report)
        text = brief(report)
        with (d/"brief.txt").open("x") as stream:
            stream.write(text)
        c.stats.save(d/"manifest.json",{k:sha(d/k) for k in ("summary.json","brief.txt")})
        print(text,end="",flush=True)
        print("VERIFIED174",sha(d/"manifest.json"),flush=True)
        if a.strict and not (report["three_verified"] and report["local_evidence"]):
            return 1
        return 0
    except Exception:
        with (d/"error.txt").open("x") as stream:
            traceback.print_exc(file=stream)
        raise


if __name__=="__main__":
    sys.exit(main())

