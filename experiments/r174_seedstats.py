"""Read-only training audit and optional CPU scores for the two R174 jobs.

In each J export V J DP Q CAP PAIR GT173 SCORE173 SCORE174 after run.env.
python -Bu r174_seedstats.py local [--score] [--strict]
From either J, pass explicit absolute paths to the two local summary.json files.
python -Bu r174_seedstats.py merge --g0 .../summary.json --g1 .../summary.json --strict
Only the native post-cluster D1 surface and fixed23 evaluation enter the triplets.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

FILE = Path(__file__).absolute()
PLAN = {"r174-2918555-g0": [122, 65], "r174-2918555-g1": [40, 110]}
PINS = {
    "Q": "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854",
    "CAP": "e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db",
    "PAIR": "2a583794ba1355a21c8b54d0a9efe5c75acfe34b24777e50b290a82ae6ce090a",
    "GT173": "9e96f60d28f605adc3f9da34ae90c9bec405ce3a736f99d47ffe8137cff77982",
    "SCORE173": "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566",
    "SCORE174": "08307985d985945f25aa098d5e50e7ccb78bab44bc1004abd66aee722940110c",
}
ROOTS = ("DP", "HOME", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR")
METRICS = ("overall", "mean_d2s", "mean_s2d", "F1", "F5", "cap20")
VERSION = "R174-D1-012-fixed23-v1"


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def inside(j, path):
    p = Path(path)
    need(j in p.parents and p.is_absolute() and p.resolve() == p and not p.is_symlink(), p)
    return p


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def imported(path, pin):
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), mod.__dict__)
    return mod


def context(j, deploy):
    # During merge, the only replayed environment names are these concrete paths.
    need(j.name in PLAN and set(deploy) == set(ROOTS) | set(PINS) | {"driver"}, "job paths")
    paths = {k: inside(j, v) for k, v in deploy.items()}
    need(sha(paths["driver"]) == sha(FILE), "different summary driver")
    for key, pin in PINS.items():
        need(sha(paths[key]) == pin, key)
    os.environ.update({k: str(paths[k]) for k in (*ROOTS, *PINS)})
    os.environ.update(V=str(j.parent), J=str(j), R174_PAIR_SHA=PINS["PAIR"],
                      R174_DRIVER_SHA=PINS["CAP"], PYTHONDONTWRITEBYTECODE="1")
    pair = imported(paths["PAIR"], PINS["PAIR"])
    pair.init()
    score = imported(paths["SCORE173"], PINS["SCORE173"])
    adapter = imported(paths["SCORE174"], PINS["SCORE174"])
    root, dp, gt, q = score.configure()
    need(root == pair.j == j and dp == pair.dp and q.DP_PIN == pair.q.DP_PIN and
         tuple(sum(PLAN.values(), [])) == pair.SENSITIVITY, "inconsistent job")
    return SimpleNamespace(j=j, deploy=deploy, dp=dp, gt=gt, q=q, p=pair, s=score, a=adapter)


def arm(c, seed):
    if seed == 0:
        return c.p.r.receipt("capture", seed=0)
    return c.p.r.receipt("seed", seed=seed, pair=str(c.p.FILE), pair_sha256=PINS["PAIR"])


def job_request(c, n, seed):
    return dict(scan=n, source=c.q.SCANS[str(n)], commit=c.q.DP_PIN, queue=PINS["Q"],
                monitor=c.q.MONITOR, r174=arm(c, seed))


def training(c, n, seed, file, row):
    q = c.q
    src = inside(c.j, c.j/f"data/small_overlap/scan{n}")
    stamp = sha(file)
    state = read(file)
    wd = inside(c.j, state["attempt"])
    parent = file.parent
    need((wd == parent if seed else wd.parent == parent and re.fullmatch(r"attempt-\d+", wd.name))
         and state == read(inside(wd, wd/"status.json")), "training attempt")
    need(all(state[k] == v for k,v in job_request(c,n,seed).items())
         and state["mode"] == "D1" and state["status"] == "exported_unscored"
         and q.verify_data(src,n) == state["source"], "training identity")
    row.update(attempt=str(wd), receipt_sha256=stamp, source=state["source"], logs={})
    train, extract = state["train"], state["extract"]
    args = q.train_options(src,wd/"model")
    exe = train["command"][0]
    command = [str(c.p.r.SCRIPT), *args]
    need(train["command"] == [exe,"-u","-B",command[0],"_worker",*args]
         and extract["command"] == [exe,"-u","-B","render_and_mesh_extract.py",*q.mesh_options(n,wd/"model")],
         "training or extraction options")
    for name, stage in (("train", train), ("extract", extract)):
        log = inside(wd, wd/(name+".log"))
        need(stage["rc"] == 0 and stage["log"] == str(log) and
             math.isfinite(stage["seconds"]) and stage["seconds"] >= 0, name)
        row["logs"][name] = sha(log)
    for name, rel in (("field","point_cloud/iteration_10000/point_cloud.ply"),
                      ("mesh","train/ours_10000/fuse_post.ply")):
        path = inside(wd, wd/"model"/rel)
        need(state[name]["path"] == str(path) and sha(path) == state[name]["sha256"], name)
    field, mesh = state["field"], state["mesh"]
    need(0 <= field["bad"] <= field["vertices"] and field["vertices"] > 0 and
         mesh["bad"] == 0 and mesh["vertices"] > 0 and mesh["faces"] > 0, "invalid export")
    events = inside(wd, wd/"events.jsonl")
    eh = sha(events)
    t = c.p.trace(events)
    setup, event = t["setup"], t["r174"]
    need(sha(events) == eh and t["full"] and t["steps"] == 10000 and t["skips"] == 0
         and t["complete"]["first_nonfinite"] == t["first"]
         and all(t[k] == state["trace"][k] for k in ("steps","first","empty"))
         and "replay" not in t and "error" not in t, "training trace")
    need(t["launch"]["train"] == q.TRAIN and t["launch"]["monitor"] == q.MONITOR
         and t["launch"]["mode"] == "D1" and t["launch"]["command"] == event["command"] == command
         and setup["seed"] == event["seed"] == seed and event["target"] == 0
         and all(event[k] == state["r174"][k] for k in ("driver","sha256","role"))
         and setup["args"]["source_path"] == str(src) and setup["model"] == str(wd/"model"),
         "launch, source or seed")
    if seed:
        req = inside(wd.parent, wd.parent/"request.json")
        report = inside(wd.parent, wd.parent/"report.json")
        r = read(report)
        trace = inside(wd, wd/"trace.json")
        meta = dict(path=str(wd), **{k:state[k] for k in ("status","trace","field","mesh")})
        need(r["request"] == read(req) == job_request(c,n,seed) and r["status"] == "seed_exported_unscored"
             and r["arms"] == {"seed_D1":meta} and not r.get("export_failures")
             and state["events_sha256"] == eh and read(trace) == t
             and state["trace"]["finite"] == t["finite"], "seed task report")
        row.update(request_sha256=sha(req), report_sha256=sha(report), trace_sha256=sha(trace))
    if "fork" in t:
        ck = inside(wd, wd/"events.jsonl.fork.pt")
        event = t["fork"]
        need(event["path"] == str(ck) and event["previous"] + 1 == event["step"] == t["first"]
             and sha(ck) == event["sha256"] == inside(wd, ck.with_suffix(".sha256")).read_text().strip(),
             "fork state")
        row.update(fork_sha256=event["sha256"])
    need(sha(file) == stamp, "changed training receipt")
    row.update(status="exported_unscored", available=True, correct_trace=t["finite"],
               first=t["first"], active=t["active"], empty=t["empty"], singletons=t["singletons"],
               bad_steps=t["bad_steps"], first_by_stage=t["first_bad_by_stage"],
               first_event=t.get("first_nonfinite",t.get("bad_initial")), events_sha256=eh,
               train_s=train["seconds"], extract_s=extract["seconds"], field_rows=field["vertices"],
               field_bad=field["bad"], field_finite=field["bad"] == 0, field_sha256=field["sha256"],
               mesh_faces=mesh["faces"], mesh_sha256=mesh["sha256"], cameras=setup["cameras"],
               device=setup["device"], torch=setup["torch"], interpreter=exe)


def validated_score(c, file, req):
    stamp = sha(file)
    rec = read(file)
    wd = inside(file.parent, rec["attempt"])
    label = req.get("label", req["mode"])
    need(wd.parent == file.parent and re.fullmatch(r"attempt-\d+",wd.name)
         and rec["mode"] == label and rec["scan"] == req["scan"]
         and rec["protocol"] == req["protocol"] == "fixed23" and req["seed"] == 23
         and rec["mesh"] == req["mesh"]["sha256"] and rec["field_bad"] == req["field"]["bad"]
         and rec["field_total"] == req["field"]["vertices"], "score receipt identity")
    files = ("request.json","commands.json","process.json","evaluate.log",
             "results.json","distances.json","exit.json")
    need({k:sha(inside(wd, wd/k)) for k in files} == rec["files"], "score file hash")
    exitinfo, result = read(wd/"exit.json"), read(wd/"results.json")
    need(read(wd/"request.json") == req and exitinfo["rc"] == 0 and result == rec["results"],
         "score request or exit")
    stat = read(wd/"distances.json")["metrics"]
    c.s.validate(result, stat)
    need(all(stat[k] == rec[k] for k in ("F1","F5","cap20")) and
         0 <= rec["F1"] <= rec["F5"] <= 100.00000001 and 0 <= rec["cap20"] <= 20.00000001
         and sha(file) == stamp, "distance summary")
    cmds = read(wd/"commands.json")
    return dict(result, **{k:rec[k] for k in ("F1","F5","cap20")}, completion=str(file),
                receipt_sha256=stamp, seconds=exitinfo["stop"]-exitinfo["start"],
                software={k:cmds[k] for k in ("python","numpy","torch","sklearn","open3d","trimesh","joblib")})


def score(c,n,seed,file,row,run):
    label = f"R174-seed-D1-post-{row['receipt_sha256'][:16]}" if seed else "D1"
    done = inside(c.j,c.j/f"out/scores/{label}/fixed23/scan{n}/complete.json")
    row.update(score_label=label, score_receipt=str(done))
    if not done.is_file() and run is None:
        return
    if seed:
        req = c.a.request(c.j,c.dp,c.gt,c.q,c.s,file,False,"fixed23")
        argv = [str(c.a.FILE),"--complete",str(file)]
    else:
        req = c.s.inputs(c.j,c.dp,c.gt,c.q,n,"D1","fixed23")
        argv = [str(c.s.SCRIPT),"D1",str(n)]
    need(req.get("label",req["mode"]) == label and req["mode"] == "D1"
         and req["receipt"] == row["receipt_sha256"] and req["mesh"]["sha256"] == row["mesh_sha256"],
         "evaluation label")
    if not done.is_file():
        cmd = [sys.executable,"-Bu",*argv,"--protocol","fixed23"]
        log = run/f"score-{n}-{seed}-{label}.log"
        print("SCORE174",n,seed,label,log,flush=True)
        with log.open("xb") as output:
            job = subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
        need(job.returncode == 0 and done.is_file(), ("score failed",job.returncode))
    row.update(score=validated_score(c,done,req), status="scored")

def attempts(j, folders):
    seen = []
    for d in folders:
        path = inside(j, d/"status.json")
        record = dict(path=str(d), status="pending")
        if path.is_file():
            s = read(path)
            record.update(status=s["status"], error=s.get("error"), sha256=sha(path))
            if s["status"] != "exported_unscored":
                record.update(trace=s.get("trace"), field=s.get("field"),
                              train_rc=s.get("train",{}).get("rc"),
                              extract_rc=s.get("extract",{}).get("rc"))
                events = inside(j,d/"events.jsonl")
                if events.exists():
                    record.update(events=str(events), events_sha256=sha(events))
                    with events.open("rb") as f:
                        for line in f:
                            try:
                                e = json.loads(line)
                            except ValueError:
                                record["partial_event"] = True
                                break
                            if e.get("event") in ("first_nonfinite","bad_initial","error","complete"):
                                record[e["event"]] = e
        seen.append(record)
    return seen


def distribution(v):
    return dict(seed_values=v, mean=statistics.fmean(v), median=statistics.median(v), range=max(v)-min(v))


def triplet(rows,errors):
    unique = [x for x in rows if not x.get("duplicate")]
    scored = [x for x in unique if x.get("score")]
    valid = not errors and [x["seed"] for x in scored] == [0,1,2]
    return dict(expected=3, status={str(k):[x["status"] for x in rows if x["seed"]==k] for k in range(3)},
                ambiguous=sorted({x["seed"] for x in rows if x.get("duplicate")}), scored=len(scored),
                exported=sum(x["available"] for x in unique),
                trace_finite=sum(x["correct_trace"] is True for x in unique),
                field_finite=sum(x["field_finite"] is True for x in unique),
                first={str(x["seed"]):x.get("first") for x in unique},
                valid_triplet=valid, metrics=({k:distribution([x["score"][k] for x in scored])
                                              for k in METRICS} if valid else None))


def scene(c,n,run):
    j = c.j
    rows, errors, ignored = [], [], []
    cap = inside(j,j/f"out/D1/scan{n}")
    pair = inside(j,j/f"out/R174/scan{n}")
    jobs = {0:[cap/"complete.json"],1:[],2:[]}
    for wd in sorted(pair.glob("attempt-*")):
        try:
            path = inside(pair,wd/"request.json")
            need(re.fullmatch(r"attempt-\d+",wd.name), wd)
            task = read(path)
            rec = task["r174"]
            if rec["role"] == "replay":
                ignored.append(str(wd))
                continue
            seed = rec["seed"]
            need(type(seed) is int and seed in (1,2) and task == job_request(c,n,seed), "seed request")
            jobs[seed].append(inside(wd,wd/"D1/complete.json"))
        except Exception as e:
            errors.append(dict(path=str(wd), error=repr(e)))
    for seed,files in jobs.items():
        dup = len(files)>1
        if dup:
            errors.append(dict(seed=seed, error="ambiguous seed attempts"))
        for file in files or [None]:
            x = dict(scan=n, seed=seed, mode="D1", role="seed" if seed else "capture", duplicate=dup,
                     receipt=str(file) if file else None, status="pending", available=False,
                     score=None, correct_trace=None, field_finite=None)
            rows.append(x)
            try:
                if not file:
                    continue
                inside(j,file)
                x["attempts"] = attempts(j,[file.parent] if seed else sorted(cap.glob("attempt-*")))
                if not file.exists():
                    if any(a["status"]=="failed" for a in x["attempts"]):
                        x["status"]="failed"
                    continue
                if not seed and sum(a["status"]=="exported_unscored" for a in x["attempts"]) != 1:
                    x["duplicate"]=True
                    raise ValueError("ambiguous original capture")
                training(c,n,seed,file,x)
                score(c,n,seed,file,x,None if dup else run)
            except Exception as e:
                x.update(status="score_failed" if x["available"] else "unverified", error=repr(e))
                errors.append(dict(seed=seed, receipt=x["receipt"], error=repr(e)))
    trained = [x for x in rows if x["available"]]
    if len({(x["device"],x["torch"],x["interpreter"]) for x in trained}) > 1:
        errors.append(dict(error="mixed training environments"))
    if len({json.dumps(x["score"]["software"],sort_keys=True) for x in rows if x["score"]}) > 1:
        errors.append(dict(error="mixed scoring environments"))
    return dict(scan=n,job=j.name,rows=rows,errors=errors,excluded_replays=ignored,seeds=triplet(rows,errors))


def body(scenes):
    errs = [dict(scan=s["scan"],**err) for s in scenes for err in s["errors"]]
    results = [x for s in scenes for x in s["rows"]]
    if len({x["torch"] for x in results if x["available"]})>1:
        errs.append(dict(error="different PyTorch versions"))
    if len({json.dumps(x["score"]["software"],sort_keys=True) for x in results if x["score"]})>1:
        errs.append(dict(error="different scoring versions"))
    ok = not errs and all(s["seeds"]["valid_triplet"] for s in scenes)
    total = None
    if ok:
        total = {}
        for k in METRICS:
            values = [x["seeds"]["metrics"][k] for x in scenes]
            total[k] = dict(equal_scene_seed_means=distribution([
                statistics.fmean(v["seed_values"][i] for v in values) for i in range(3)]),
                mean_within_scene_range=statistics.fmean(v["range"] for v in values))
    return dict(version=VERSION, driver_sha256=sha(FILE), pins=PINS, protocol="fixed23", evaluation_seed=23,
                requested=[s["scan"] for s in scenes], expected=len(scenes)*3, complete=ok,
                scored=sum(s["seeds"]["scored"] for s in scenes), scenes=scenes, errors=errs, aggregate=total,
                units="distances in mm, F1 and F5 in percent",
                caveat="GPU assignment follows job names. Device model is logged, physical UUID needs external evidence. "
                       "An available score does not establish a finite trajectory or a finite field.")


def evaluate(c,run):
    result = []
    for n in PLAN[c.j.name]:
        try:
            item = scene(c,n,run)
        except Exception as e:
            errors=[dict(error=repr(e))]
            item = dict(scan=n,job=c.j.name,rows=[],errors=errors,excluded_replays=[],seeds=triplet([],errors))
        diag = item["seeds"]
        print("SEEDS174",c.j.name,n,diag["scored"],"/3","trace_finite",diag["trace_finite"],
              "field_finite",diag["field_finite"],"CD",diag["metrics"]["overall"] if diag["metrics"] else None,
              item["errors"],flush=True)
        result.append(item)
    return dict(body(result),kind="local",job=str(c.j),deployment=c.deploy)


def publish(root,summary):
    dest = root/"summary.json"
    for s in summary["scenes"]:
        save(root/f"scan{s['scan']}.json",s)
    save(dest,summary)
    sealed = {f.name:sha(f) for f in sorted(root.iterdir()) if f.is_file()}
    save(root/"seal.json",sealed)
    print("SUMMARY174",dest,sha(dest),"seal",sha(root/"seal.json"),
          "scored",summary["scored"],"/",summary["expected"],"errors",len(summary["errors"]),flush=True)


def verify_part(j,path):
    root = inside(j,j/"out/R174")
    path = inside(root,path)
    folder = path.parent
    need(folder.parent == root and re.fullmatch(r"seedstats-local-\d+",folder.name)
         and path.name == "summary.json","explicit local summary")
    seal = inside(folder,folder/"seal.json")
    before = sha(seal)
    files = read(seal)
    need(set(files) >= {"summary.json",*(f"scan{n}.json" for n in PLAN[j.name])}, "incomplete manifest")
    for name,h in files.items():
        need(Path(name).name == name and sha(inside(folder,folder/name)) == h, "summary file changed")
    summary = read(path)
    need(summary["job"] == str(j) and summary["requested"] == PLAN[j.name] and
         summary["driver_sha256"] == sha(FILE) and summary["pins"] == PINS, "wrong partition")
    with patch.dict(os.environ,{}):
        c = context(j,summary["deployment"])
        current = evaluate(c,None)
    # Re-evaluation is strictly read-only. Never trust an old summary after new training or scoring.
    need(current == summary and sha(seal)==before and sha(path)==files[path.name], "stale or edited snapshot")
    for item in current["scenes"]:
        need(read(folder/f"scan{item['scan']}.json")==item, "scene summary changed")
    return current["scenes"],dict(job=str(j), summary=str(path), sha256=files[path.name], seal_sha256=before)


def merge(v,parts):
    scenes, references = [], []
    for name,path in zip(PLAN,parts,strict=True):
        j = inside(v,v/name)
        current, ref = verify_part(j,path)
        references.append(ref)
        scenes.extend(current)
    need([x["scan"] for x in scenes] == sum(PLAN.values(),[]), "missing or duplicated scenes")
    return dict(body(scenes),kind="merged",sources=references)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action",choices=("local","merge"))
    parser.add_argument("--g0",type=Path)
    parser.add_argument("--g1",type=Path)
    parser.add_argument("--score",action="store_true")
    parser.add_argument("--strict",action="store_true",help="fail when any required score is missing")
    a = parser.parse_args(argv)
    need((a.action=="local" and a.g0 is None and a.g1 is None) or
         (a.action=="merge" and a.g0 and a.g1 and not a.score), "local [--score] or merge --g0 ... --g1 ...")
    v = Path(os.environ["V"])
    j = inside(v,os.environ["J"])
    need(v.parts[:3]==("/","XYAIFS00","HOME") and v.name=="VRLab" and v.resolve(strict=True)==v and
         j.parent==v and j.name in PLAN and j.is_dir(), "job root")
    inside(j,FILE)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = inside(j,j/f"out/R174/seedstats-{a.action}-{time.time_ns()}")
    root.mkdir(parents=True)
    try:
        if a.action=="local":
            deploy = {k:os.environ[k] for k in (*PINS,*ROOTS)}
            deploy["driver"]=str(FILE)
            c = context(j,deploy)
            report = evaluate(c,root if a.score else None)
        else:
            report = merge(v,[a.g0,a.g1])
        publish(root,report)
    except Exception as e:
        save(root/"failure.json",dict(error=repr(e),time=time.time()))
        raise
    return int(bool(report["errors"]) or (a.strict and not report["complete"]))


if __name__ == "__main__":
    sys.exit(main())
