"""Append never-attempted Pile CD jobs only. Not a summary or acceptance tool.

  check --first 12 --count 4 --progress /abs/.../progress.json --sha256 SHA
  run   --first 12 --count 4 --progress /abs/.../progress.json --sha256 SHA

Use Linux python -Bu. Set SLICE176_SHA plus COMPACT176, COMPACT176_SHA and
the full PACK2_176 rescore environment. No prefix arguments for --first 1.
Every checkpoint is cumulative, addressed by one-based global job number.
Only the original PACK2_176 rescore run --method Pile --strict can publish.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
PACK2 = "b592d3e58e2e2c034ed720ae9b6b1bbdae199db679c9656f80871a9b488f15d5"
COMPACT = "f6e370c56468ce41fc4fff7c055b42d57d21a5cf0bfe085bd7d5e0f11ad91893"
FORMAT = "r176.slice.1"
METHOD = "Pile"


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("action",choices=("check","run"))
    p.add_argument("--first",type=int,required=True,help="one-based next job in the original 45")
    p.add_argument("--count",type=int,required=True,help="number of strictly new jobs")
    p.add_argument("--progress",type=Path,help="preceding trusted cumulative progress.json")
    p.add_argument("--sha256",help="independently recorded SHA256 of --progress")
    p.add_argument("--cohort",default="main")
    p.add_argument("--wait",action="store_true",help="wait for the same exclusive DTU score lock")
    p.add_argument("--per-job-mib",type=int,default=768)
    p.add_argument("--capacity-gib",type=float,default=80.)
    p.add_argument("--reserve-gib",type=float,default=8.)
    a = p.parse_args(argv)
    need(1<=a.first<=a.first+a.count-1<=45,"explicit nonempty 1..45 interval required")
    need(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,39}",a.cohort),"cohort")
    if a.first==1:
        need(a.progress is None and a.sha256 is None,"empty prefix required")
    else:
        need(a.progress and a.progress.is_absolute() and re.fullmatch("[0-9a-f]{64}",a.sha256 or ""),
             "pin the immediately preceding progress.json by absolute path and SHA256")
    need(8<=a.reserve_gib<a.capacity_gib<=80 and a.per_job_mib>=512,"quota settings")
    a.mode = "cold"
    return a


def deploy(j):
    v = Path(os.environ["V"])
    need(__debug__ and v.name=="VRLab" and j.is_absolute() and v==j.parent and
         j.resolve(strict=True)==j and j.is_dir(),"workspace")
    f = Path(os.environ["PACK2_176"])
    need(j in f.parents and f.resolve(strict=True)==f and not f.is_symlink(),"pack2 path")
    code = f.read_bytes()
    need(hashlib.sha256(code).hexdigest()==os.environ["PACK2_176_SHA"]==PACK2,"pack2 release")
    r = ModuleType(f.stem)
    r.__file__ = str(f)
    exec(compile(code,str(f),"exec"),vars(r))
    w = r.bridge(j)
    ctx = w.setup(j,"rescore")
    cp = Path(os.environ.get("COMPACT176",HERE.with_name("r176_compact.py")))
    need(os.environ["COMPACT176_SHA"]==COMPACT,"compact release")
    cc = r.load(j,cp,COMPACT)
    need(cc.PACK2==PACK2 and str(cp) not in ctx.files and str(HERE) not in ctx.files and
         cp!=HERE,"release alias")
    r.check(j,HERE,os.environ["SLICE176_SHA"])
    ctx.files.update({str(HERE):os.environ["SLICE176_SHA"],str(cp):COMPACT})
    w.verify_release(ctx)
    return NS(j=j,r=r,w=w,ctx=ctx,R=ctx.target,cc=cc)


def guard(d,c):
    d.guard()
    d.w.verify_release(d.ctx)
    o,b,R = c.o,c.b,d.R
    need(o.checksum(c.label)==c.plan["identity_sha"] and o.checksum(R.HERE)==c.plan["driver"]==d.w.RESCORE
         and b.input_seal(c.j)==c.plan["inputs"] and o.checksum(c.script)==c.u.EVALUATOR
         and o.checksum(c.worker)==R.WORKER and o.checksum(c.u.THIS)==R.UNIFIED==d.w.UNIFIED
         and o.checksum(b.THIS)==R.BENCH and o.checksum(o.FILE)==R.OREAD
         and (c.u.SEED,c.u.WORKERS)==(23,2) and o.checksum(c.j/"run.env")==c.ids["run_env"],
         "deployment drift")


def layout(d,root,keys,proofs):
    """Require exactly this prefix on disk, including one clean attempt per job."""
    safe = d.cc.safe
    store = safe(root,root/"jobs")
    for name in ("scores.json","bench-summary.json","complete.json"):
        need(not safe(root,root/name).exists(),"already published or partly published")
    sessions = safe(root,root/"sessions")
    if sessions.exists():
        for folder in sessions.iterdir():
            need(safe(sessions,folder).is_dir() and not safe(folder,folder/"failure.json").exists(),
                 ("failed session or invalid folder",folder))
    actual = {safe(store,p).name for p in store.iterdir()} if store.exists() else set()
    names = [pr["job"] for pr in proofs]
    need(names==keys[:len(names)] and actual==set(names),"not an exact prefix or already attempted")
    for pr in proofs:
        job = safe(store,store/pr["job"])
        cp = safe(job,job/"complete.json")
        need(pr["score_receipt"]==str(cp) and d.w.sha(cp)==d.w.pin(pr["score_sha"]),
             ("prefix receipt",job))
        wd = safe(job,Path(json.loads(cp.read_bytes())["attempt"]))
        need(wd.parent==job and re.fullmatch("attempt-[0-9]+",wd.name)
             and set(job.iterdir())=={cp,wd} and not safe(wd,wd/"error.json").exists()
             and d.w.sha(safe(wd,wd/"complete.json"))==pr["score_sha"],("duplicate or failed job",job))


def storage(d,p,x):
    """Check stored bytes, never substitute a compressed hash for an original PLY hash."""
    live = []
    for key,path in x.paths.items():
        if path.exists():
            need(p.sha(path)==x.hashes[key],("live PLY",path))
            live.append(key)
    if not x.cp.exists():
        need(len(live)==3,"missing PLY without published archive")
        return dict(live=live,archive=None)
    h = p.sha(x.cp)
    q = p.read(x.cp,h)
    folder = p.safe(x.cp.parent,Path(q["attempt"]))
    v2 = q["schema"]==d.r.SCHEMA
    need((v2 or q["schema"]==p.SCHEMA) and q["program"]==(PACK2 if v2 else d.r.PACK)
         and q["unified"]==p.UNIFIED and q["block"]==p.BLOCK and q["sources"]==p.source_refs(x)
         and q["receipt"]==str(x.receipt) and q["receipt_sha256"]==x.stamp and
         folder.parent==x.cp.parent and re.fullmatch("pack-[0-9]+",folder.name)
         and p.sha(p.safe(folder,folder/"complete.json"))==h and set(q["entries"])==set(p.KEYS)
         and {f.name for f in folder.iterdir()}=={"complete.json",*(k+".bin" for k in p.KEYS)},
         ("archive provenance",x.cp))
    for k,e in q["entries"].items():
        blob = p.safe(folder,folder/(k+".bin"))
        need(e["file"]==blob.name and e["name"]==x.names[k] and e["original_sha256"]==x.hashes[k]
             and e["original_bytes"]>0 and e["bytes"]==blob.stat().st_size>0
             and p.sha(blob)==p.pin(e["sha256"]),("stored blob",blob))
        if k in live:
            need(e["original_bytes"]==x.paths[k].stat().st_size,"live size")
        if v2 and k=="d2s":
            need(e==d.r.wrapped(e["pointorder"]) and e["pointorder"]["data_down"]==x.down,
                 "point-order metadata")
    need(p.sha(x.cp)==h,"changed archive")
    return dict(live=live,archive=dict(path=str(x.cp),sha256=h,schema=q["schema"]))


def preflight(d,c,a,rows,root,log):
    """Runs in a separate fork, retaining the parent's exclusive lock."""
    try:
        R = d.R
        p = d.r.reader(c.j).p
        io = NS(j=c.j,p=p)
        sw = c.u.versions(False)
        R.versions_check(sw,None)
        checked = []
        if a.first>1:
            src = dict(path=str(a.progress),sha256=a.sha256,first=1,count=None,kind="progress")
            refs = d.cc.select(io,src)
            q = p.read(a.progress,a.sha256)
            need(q["plan"]==c.plan and q["method"]==METHOD and q["cold_jobs"]==45
                 and len(refs)==a.first-1 and q["complete"] is False and q["published"] is None
                 and not q["issues"] and not q["interrupted"],"wrong prefix, plan or timing issues")
            R.versions_check(sw,q["versions"])
            layout(d,root,[c.b.key(r) for r in rows],q["sources"])
            for row,(cp,h) in zip(rows,refs):
                x = p.layout(c.j,c.u,cp,h)
                origin = R.origin(c,METHOD,row)
                need(x.req==R.request(c,METHOD,row,origin,sw),"mismatched cold job")
                for name,digest in x.r["files"].items():
                    if name not in x.names.values():
                        need(p.sha(p.safe(x.wd,x.wd/name))==p.pin(digest),("score evidence",name))
                need(p.read(x.wd/"request.json")==x.req and p.read(x.wd/"result.json")==x.r["result"]
                     and p.read(x.wd/"source.json")["cold"]==origin and
                     p.read(x.wd/"output/metrics.json")==x.r["result"]["score"] and
                     p.read(x.wd/"output/risk.json")==x.r["result"]["row"],"metadata mismatch")
                evidence = storage(d,p,x)
                p.twin(x)
                checked.append(dict(job=c.b.key(row),score_sha=h,**evidence))
            need(p.sha(a.progress)==a.sha256,"prefix changed")
        for row in rows[a.first-1:a.first-1+a.count]:
            R.origin(c,METHOD,row)
            R.domain(c,row["scan"])
        guard(d,c)
        c.u.write_json(log/"prefix.json",dict(versions=sw,checked=checked,decoded=False,
                                             formal_acceptance=False))
    except BaseException:
        c.u.write_json(log/"prefix-error.json",dict(error=traceback.format_exc()))
        raise


def space(c,a,count,path):
    b = c.b.budget(c.j,a,count)
    c.u.write_json(path,b)
    need(b["ok"],("quota or reserve",b))


def checkpoint(d,c,a,root,session,keys,sw,scores,proofs,log):
    n = len(scores)
    meta = dict(schema=FORMAT,program=d.ctx.files[str(HERE)],journal=str(log),
                prefix=None if not a.progress else dict(path=str(a.progress),sha256=a.sha256),
                first=a.first,requested=a.count,last=n,formal_acceptance=False,
                prefix_redecoded=False,requires_full_acceptance=True)
    q = dict(plan=c.plan,method=METHOD,cold_jobs=45,expected=45,scored=n,
             new_scores=n-a.first+1,complete=(n==45),unscored_cold=keys[n:],missing_cold=[],
             versions=sw,issues={},interrupted=[],scores=scores,sources=proofs,
             geometry=None,published=None,slice=meta)
    tmp = d.cc.safe(session,session/"staged.json")
    dst = d.cc.safe(session,session/"progress.json")
    c.u.write_json(tmp,q)
    digest = d.w.sha(tmp)
    d.guard()
    os.link(tmp,dst)
    d.cc.syncdir(session)
    need(d.w.sha(dst)==digest and c.b.load(dst)==q,"checkpoint publication")
    print("SLICE176_PROGRESS",n,"/45",dst,digest,"--first",a.first,"--count",q["new_scores"],
          "NOT_ACCEPTED",flush=True)
    return dict(path=str(dst),sha256=digest,first=a.first,count=q["new_scores"],last=n)


def append(d,a,c,root,log):
    R,b,safe = d.R,c.b,d.cc.safe
    guard(d,c)
    rows,interrupted = R.cold_history(c,METHOD)
    keys = [b.key(q) for q in b.jobs(METHOD,"cold")]
    need(len(set(keys))==len(keys)==len(rows)==45 and list(map(b.key,rows))==keys
         and not interrupted and not any(row["issues"] for row in rows),"require 45 clean cold records")
    scores,proofs = [],[]
    if a.progress:
        p = safe(root,a.progress)
        need(p.name=="progress.json" and p.parent.parent==root/"sessions"
             and re.fullmatch("[0-9]+",p.parent.name) and p.stat().st_size<=16<<20
             and d.w.sha(p)==a.sha256,"prefix path or SHA256")
        q = b.load(p)
        scores,proofs = list(q["scores"]),list(q["sources"])
        need(q["plan"]==c.plan and q["method"]==METHOD and
             len(proofs)==len(scores)==a.first-1,"prefix length or cohort")
    layout(d,root,keys,proofs)
    space(c,a,a.count,log/"quota.json")
    print("SLICE176_PREFLIGHT",len(proofs),"old",a.count,"new",log,flush=True)
    d.w.isolated(lambda:preflight(d,c,a,rows,root,log))
    audit = b.load(log/"prefix.json")
    sw = audit["versions"]
    need([(x["job"],x["score_sha"]) for x in audit["checked"]]==
         [(x["job"],x["score_sha"]) for x in proofs],"prefix audit")
    def stable():
        guard(d,c)
        need(not a.progress or d.w.sha(a.progress)==a.sha256,"prior progress drift")
        layout(d,root,keys,proofs)
    stable()
    print("SLICE176_READY",keys[a.first-1:a.first-1+a.count],flush=True)
    if a.action=="check":
        return dict(status="preflight_only",selected=keys[a.first-1:a.first-1+a.count])
    result = None
    for i in range(a.first-1,a.first-1+a.count):
        row,key = rows[i],keys[i]
        stable()
        sub = safe(root,root/"jobs"/key)
        need(not sub.exists(),"job already attempted")
        space(c,a,a.first+a.count-1-i,log/(key+"-space.json"))
        session = safe(root,root/f"sessions/{time.time_ns()}")
        session.mkdir(parents=True,exist_ok=False)
        c.u.write_json(session/"start.json",dict(plan=c.plan,method=METHOD,job=key,number=i+1,
                                               journal=str(log),formal_acceptance=False))
        try:
            # Reserve the whole directory, not just complete.json. Never retry an interrupted job.
            d.guard()
            sub.mkdir(parents=True,exist_ok=False)
            R.child(c,METHOD,row,sub,sw)
            R.domain(c,row["scan"])
            item,proof,observed = R.checked(c,METHOD,row,sub,sw)
            need(sw==observed and proof["job"]==key,"unexpected score")
            scores.append(item)
            proofs.append(proof)
            stable()
            result = checkpoint(d,c,a,root,session,keys,sw,scores,proofs,log)
            c.u.write_json(log/(key+"-checkpoint.json"),result)
        except BaseException:
            c.u.write_json(session/"failure.json",dict(job=key,journal=str(log),time=time.time(),
                                                      error=traceback.format_exc()))
            raise
    return dict(status="new_jobs_only",progress=result)


def locked(d,a):
    root = d.cc.safe(d.j,d.j/"out/R176"/a.cohort/"rescore"/METHOD)
    need(d.cc.safe(d.j,root.parents[1]/"identity.json").is_file(),"unknown cohort")
    log = d.cc.safe(root,root/f"slices/{time.time_ns()}")
    log.mkdir(parents=True,exist_ok=False)
    print("SLICE176_LOG",log,flush=True)
    started = time.time_ns()
    def note(name,**info):
        with d.cc.safe(log,log/name).open("x",encoding="utf8") as f:
            json.dump(dict(info,started_ns=started,time_ns=time.time_ns(),formal_acceptance=False),
                      f,allow_nan=False,indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
    try:
        note("start.json",schema=FORMAT,files=d.ctx.files,
             arguments=dict(vars(a),progress=str(a.progress) if a.progress else None))
        c = d.R.load(d.j,a)
        d.w.charge(d.ctx,c.b)
        d.R.cpu(d.j,c.u.WORKERS)
        multiprocessing.set_start_method("fork",force=True)
        result = append(d,a,c,root,log)
        d.guard()
        note("done.json",**result)
        print("SLICE176_END",result["status"],"NOT_ACCEPTED",flush=True)
        return result
    except BaseException:
        note("failure.json",error=traceback.format_exc())
        print("SLICE176_FAILURE",log/"failure.json",file=sys.stderr,flush=True)
        raise


def main():
    a = parse()
    need(sys.platform=="linux" and __debug__ and sys.dont_write_bytecode,"use Linux python -Bu")
    d = deploy(Path(os.environ["J"]))
    with d.cc.exclusive(d,a.wait):
        locked(d,a)


if __name__=="__main__":
    main()
