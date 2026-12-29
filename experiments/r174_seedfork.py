"""Strict same-seed replay adapter for R174 sensitivity capture in scan110.

Export the original seed job environment plus SEED_ORIGIN, the absolute
.../out/R174/scan110/attempt-*/D1/complete.json of the recorded seed 2 run.
audit | replay | score --complete .../D1/complete.json (or D2)
All three original launchers and all prior products are read-only.
"""
import hashlib
import os
from pathlib import Path
import re
import sys
from types import ModuleType

HERE = Path(__file__).absolute()
STATS = "79314bfe844d14df19a274267d4a1905ac58bdb41af2824df2cf1e75290bb268"
FORK = "486358f8d1a3362a2ac08d7977b37889757eb12b8f31a6b8131c92acd255f366"
N, SEED, STEP = 110, 2, 7814


def need(test, why):
    if not test:
        raise ValueError(why)


def pin(file, expected):
    data = file.read_bytes()
    need(hashlib.sha256(data).hexdigest()==expected, file)
    return data.decode('utf-8')


def once(text, before, after):
    need(text.count(before)==1, before)
    return text.replace(before, after, 1)


def adapt_worker(src):
    src = once(src, 'check(seed in ((1, 2) if role == "seed" else (0,)), "seed")',
               'check(seed == 2 and target == 7814 and role in ("isolate","replay"), "seed replay")')
    src = once(src, 'safe(Path(os.environ["R173_REPLAY"]), j/"out/D1")',
               'safe(Path(os.environ["R173_REPLAY"]), j/"out/R174/scan110")')
    src = once(src, 'ck.parent.parent.name == src.name',
               'ck.parent.name == "D1" and ck.parent.parent.parent.name == src.name')
    return src


def adapt_score(src):
    return once(src, 'ck = g.safe(Path(rec["checkpoint"]), j/f"out/D1/scan{n}")',
                '''ck = g.safe(Path(rec["checkpoint"]), j/f"out/R174/scan{n}")
        need(n == 110 and rec["seed"] == 2 and rec["target"] == 7814
             and ck == Path(os.environ["SEED_ORIGIN"]).parent/"events.jsonl.fork.pt"
             and rec["origin_events"] == s.sha(g.safe(ck.parent/"events.jsonl", j))
             and rec["origin_receipt"] == s.sha(g.safe(ck.parent/"complete.json", j)),
             "seed capture mismatch")''')


def dynamic(src):
    mod = ModuleType('r174_seed_adapter')
    mod.__file__ = str(HERE)
    exec(compile(src, str(HERE), 'exec'), vars(mod))
    return mod


def main():
    root = Path(os.environ["V"])
    j = Path(os.environ["J"])
    need(__debug__ and root.is_absolute() and root.name == "VRLab" and root.resolve(strict=True)==root
         and root.parts[:3] == ("/","XYAIFS00","HOME") and j == root/"r174-2918555-g1"
         and j.resolve(strict=True)==j and j in HERE.parents and HERE.resolve(strict=True)==HERE, "root")
    path = j/"src/r174_seedstats.py"
    need(path.resolve(strict=True)==path, "stats path")
    mod = ModuleType('r174_seedstats')
    mod.__file__ = str(path)
    exec(compile(pin(path, STATS), str(path), 'exec'), vars(mod))
    s = mod
    orig = s.inside(j/"out/R174/scan110", os.environ["SEED_ORIGIN"])
    need(orig.name=="complete.json" and orig.parent.name=="D1" and
         orig.parents[2] == j/"out/R174/scan110" and re.fullmatch("attempt-[0-9]+",orig.parents[1].name),
         "seed origin")
    ck = s.inside(orig.parent, orig.parent/"events.jsonl.fork.pt")
    need(s.sha(ck)==FORK and s.inside(orig.parent,ck.with_suffix(".sha256")).read_text().strip()==FORK,
         "fork pin")
    own = s.sha(HERE)
    cmd = sys.argv[1]
    if cmd == "_worker":
        need(os.environ["R173_REPLAY"]==str(ck) and os.environ["R174_CHECKPOINT_SHA"]==FORK
             and os.environ["R174_DRIVER_SHA"]==own, "worker parameters")
        r = dynamic(adapt_worker(pin(s.inside(j,os.environ["CAP"]),s.PINS["CAP"])))
        return r.run_worker(sys.argv[2:])
    scoring = cmd=="score" or cmd.startswith("R174-replay-")
    need(scoring or (cmd in ("audit","replay") and len(sys.argv)==2), "action")
    c = s.context(j,dict({k:os.environ[k] for k in (*s.PINS,*s.ROOTS)}, driver=str(path)))
    p = c.p
    row = {}
    s.training(c,N,SEED,orig,row)
    t = s.read(orig.parent/"trace.json")
    need(t["full"] and t["first"]==STEP and t["empty"]==3 and t["fork"]["previous"]==STEP-1
         and t["fork"]["sha256"]==FORK and p.empty_fault(t)
         and t["trigger"]["metrics"]["pre"]==1 and t["trigger"]["counts"]==[0]*10
         and t["batch"]["view"]=="0028" and t["batch"]["near"]=="0025", "trigger identity")
    print("SEED_FORK",N,SEED,STEP,t["fork"]["state"],row["events_sha256"],flush=True)
    if cmd=="audit":
        return
    rec = dict(driver=str(HERE),sha256=own,role="replay",seed=SEED,target=STEP,
               checkpoint=str(ck),checkpoint_sha256=FORK,origin_events=row["events_sha256"],
               origin_receipt=s.sha(orig),pair=str(p.FILE),pair_sha256=s.PINS["PAIR"],
               capture_driver=s.PINS["CAP"],stats=STATS)
    job = dict(s.job_request(c,N,SEED),r174=rec)
    if scoring:
        need(os.environ.get("R174_DRIVER_SHA") in (own,s.PINS["CAP"]), "score environment")
        os.environ.update(R174_DRIVER_SHA=own, R174_PAIR_SHA=s.PINS["PAIR"])
        if cmd=="score":
            sys.argv.pop(1)
            need("--complete" in sys.argv and "--worker" not in sys.argv,"explicit scoring input")
            result = sys.argv[sys.argv.index("--complete")+1]
        else:
            need("--worker" in sys.argv,"unexpected worker")
            result = os.environ["R174_SCORE_INPUT"]
        f = s.inside(orig.parents[2],result)
        need(f.name=="complete.json" and f.parent.name in ("D1","D2") and
             f.parents[2]==orig.parents[2] and f.parents[1]!=orig.parents[1],"attempt")
        report = s.read(s.inside(f.parents[1],f.parents[1]/"report.json"))
        done = s.read(f)
        need(done["r174"]==rec and report["request"]==job and report["status"]=="paired_diagnostics"
             and report["test"]["batch_equal"] and report["test"]["step_corrected"]
             and s.sha(s.inside(f.parent,f.parent/"events.jsonl"))==done["events_sha256"], "paired receipt")
        a = dynamic(adapt_score(pin(s.inside(j,os.environ["SCORE174"]),s.PINS["SCORE174"])))
        return a.main()
    import fcntl
    import subprocess
    with s.inside(j,j/"logs/r173.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = p.reserve(N,job)
        if target is None:
            return
        print("SEED_ATTEMPT",target,flush=True)
        p.r.SCRIPT = HERE
        with (target/"gpu.csv").open("x") as stream:
            proc = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,name,memory.used,utilization.gpu,power.draw",
                                     "--format=csv","-l","15"],stdout=stream,stderr=subprocess.STDOUT)
            try:
                p.perform(target,N,job["source"],t,job)
            finally:
                proc.terminate()
                proc.wait()
        need(s.sha(orig)==rec["origin_receipt"] and s.sha(ck)==FORK and s.sha(HERE)==own,"changed origin")


if __name__=="__main__":
    main()
