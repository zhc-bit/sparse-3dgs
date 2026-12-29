"""Compatibility driver for verified archived R176 and R178 score products.

Set ARCHIVED176_SHA, PACK176, PACK176_SHA, and original deployment variables.
Only this launcher and r176_pack are new. Original programs and requests stay
unchanged. Keep stderr separate from machine-readable stdout.

  r176_archived.py rescore summary --method Pile --strict
  r176_archived.py rescore run --method Pile --limit 1
  r176_archived.py summary --cohort main --json
  r176_archived.py unified multi N --mesh PATH --sha256 HASH --views 3 --verify
  r176_archived.py dispatch geometry --scans 24 37 40 106 --cohort main
  r176_archived.py expand audit --index PATH --sha256 HASH

The launcher verifies existing score folders only through pack.verify_folder.
New measurements run the unchanged CPU measurement and publication path.
It never creates an archive, restores files, moves or removes originals.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
PACK = "e80eb9b61739c33b69170b091ddc29fef47a32120978c72ad578d92b558af70b"
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
RESCORE = "1dc54605a6f30db08c073af24488924028a7afa2bf42a28a560a1de89cc3aed9"
PINS = {
    "rescore": ("RESCORE176", "r176_rescore.py", RESCORE),
    "summary": ("SUMMARY176", "r176_summary.py",
                "092b192df1187aaa075f8c8eb4a7ea708455faa602776ce400da76262f30fc52"),
    "unified": ("UNIFIED175", "r175_unified.py", UNIFIED),
    "dispatch": ("DISPATCH178", "r178_dispatch.py",
                 "c7669449e20ee5c59bcd9c6b1b0c447309893903fd018b1b4e25f2c95380c160"),
    "expand": ("EXPAND178", "r178_expand.py",
               "20f0efd3735bf0c243fa0248ecc46cdde0df48f4f93f880dd5c0385aba452560"),
}
ROUTE = {"r176_rescore":"rescore","r175_unified":"unified"}


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def safe(j,p):
    p = Path(p)
    need(p.is_absolute() and j in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def pin(h):
    need(type(h) is str and re.fullmatch(r"[0-9a-f]{64}",h),"expected SHA256")
    return h


def load(j,p,h):
    code = safe(j,p).read_bytes()
    need(hashlib.sha256(code).hexdigest()==pin(h),("changed driver",p))
    m = ModuleType(p.stem)
    m.__file__ = str(p)
    exec(compile(code,str(p),"exec"),vars(m))
    return m


def verify_release(c):
    for path,h in c.files.items():
        need(sha(safe(c.j,Path(path)))==h,("release changed",path))


def setup(j,mode):
    env,name,h = PINS[mode]
    entry = safe(j,Path(os.environ.get(env,HERE.with_name(name))))
    pack_path = safe(j,Path(os.environ["PACK176"]))
    own,ph = pin(os.environ["ARCHIVED176_SHA"]),pin(os.environ["PACK176_SHA"])
    need(ph==PACK,"unsupported pack implementation")
    need(len({HERE,pack_path,entry})==3,"script aliases")
    files = {str(HERE):own,str(pack_path):ph,str(entry):h}
    c = NS(j=j,entry=entry,mode=mode,files=files,pack_path=pack_path,
           pack=None,isolate=False)
    verify_release(c)
    c.target = load(j,entry,h)
    return c


def isolated(fn):
    # Keep the cold score controller free of native libraries. A verifier child
    # inherits its score lock just like the original measurement children.
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if not pid:
        rc = 1
        try:
            fn()
            rc = 0
        except BaseException:
            traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(rc)
    _,status = os.waitpid(pid,0)
    need(os.waitstatus_to_exitcode(status)==0,"archived score verification failed")


def verifier(c,u):
    """Pass the untouched evaluator instance to the archive reader."""
    origin = safe(c.j,u.THIS)
    need(sha(origin)==UNIFIED and u.SEED==23 and u.WORKERS==2,"unified release")
    c.files[str(origin)] = UNIFIED

    def verify(root,record,req):
        if c.pack is None:
            c.pack = load(c.j,c.pack_path,c.files[str(c.pack_path)])
            need(callable(c.pack.verify_folder) and callable(c.pack.index),"pack API")
        need(req["mode"] in ("Pile","K5","multi") and req["program"]==UNIFIED and
             req["seed"]==u.SEED and req["workers"]==u.WORKERS and req["evaluator"]==u.EVALUATOR,
             "unsupported protocol")
        done = safe(c.j,root/"complete.json")
        h = sha(done)
        need(u.read_json(done)==record and record["request"]==req,"wrong receipt or request")
        wd = safe(root,Path(record["attempt"]))
        twin = safe(wd,wd/"complete.json")
        need(wd.parent==root and sha(twin)==h,"completion twin")
        index = safe(c.j,c.pack.index(c.j,h))
        archive_hash = sha(index) if index.is_file() else None
        verify_release(c)
        result = c.pack.verify_folder(c.j,u,root,record,req)
        need(sha(done)==sha(twin)==h and result==record["result"] and
             (sha(index) if index.is_file() else None)==archive_hash,"changed completion or archive")
        if archive_hash:
            print("ARCHIVE176",h,archive_hash,done,file=sys.stderr,flush=True)
        return result
    def checked(root,record,req):
        if c.isolate:
            isolated(lambda:verify(root,record,req))
            return record["result"]
        return verify(root,record,req)
    return checked


def proxy(c,u):
    # Binding only the new verifier to a facade preserves the original globals
    # in finish(), so the first publication is always checked from full files.
    obj = NS(**vars(u))
    obj.verify_folder = verifier(c,u)
    return obj


def charge(c,b):
    """Retain all original admission tests and additionally count sibling archives."""
    native = b.budget
    def budget(j,args,count):
        need(j==c.j,"foreign job")
        limits = native(j,args,count)
        tree = safe(j,j/"out/archives/r176")
        extra = 0
        if tree.exists():
            need(tree.is_dir(),tree)
            for folder,dirs,files in os.walk(tree,onerror=raise_oserror):
                for k in dirs+files:
                    p = Path(folder)/k
                    need(not p.is_symlink(),p)
                for k in files:
                    extra += (Path(folder)/k).stat().st_size
        used = limits["used"]+extra
        ok = limits["ok"] and min(limits["cap"]-used,limits["free"])>=limits["reserve"]+limits["projected"]
        return dict(limits,archived_bytes=extra,charged_bytes=used,ok=ok)
    def raise_oserror(e):
        raise e
    b.budget = budget


def adapt_reader(c):
    m = c.target
    native = m.load
    def wrapped(j,a):
        need(j==c.j,"foreign loader")
        value = native(j,a)
        context = value[1] if c.mode=="summary" else value
        need(context.plan["driver"]==RESCORE and context.plan["unified"]==UNIFIED,"source pins")
        context.u = proxy(c,context.u)
        if c.mode=="rescore" and a.action=="run":
            c.isolate = True
            charge(c,context.b)
        return value
    m.load = wrapped


def adapt_unified(c):
    # A private globals table for run_scene isolates the single call on an
    # existing receipt. The evaluator passed to pack is never modified.
    original = c.target
    launch = load(c.j,c.entry,UNIFIED)
    launch.verify_folder = verifier(c,original)
    launch.finish = original.finish
    c.target = launch


def adapt_expand(c):
    original = c.target.load
    def wrapped(j,p,h):
        need(j==c.j,"foreign expansion job")
        m = original(j,p,h)
        return proxy(c,m) if h==UNIFIED else m
    c.target.load = wrapped


def adapt_dispatch(c):
    """Route only score commands. Log both original and actual child programs."""
    original = c.target.command
    def command(ctx,name,args,gpu=False):
        if name not in ROUTE:
            return original(ctx,name,args,gpu=gpu)
        path,h = ctx.code[name]
        mode = ROUTE[name]
        key,_,expected = PINS[mode]
        need(ctx.j==c.j and not gpu and h==expected and args and
             ((mode=="rescore" and args[0]=="summary") or (mode=="unified" and args[0]=="multi")),
             "unexpected dispatch target")
        verify_release(c)
        c.target.checked(ctx.j,path,h)
        env = dict(os.environ,CUDA_VISIBLE_DEVICES="")
        env[key] = str(path)
        argv = [sys.executable,"-Bu",str(HERE),mode,*map(str,args)]
        log = safe(ctx.folder,ctx.folder/f"exec-{time.time_ns()}.log")
        ctx.event("start",dict(argv=argv,program=c.files[str(HERE)],log=log.name,
                               original=[str(path),h],archive_release=c.files))
        with log.open("xb") as dst:
            rc = subprocess.run(argv,env=env,cwd=c.j,stdout=dst,stderr=subprocess.STDOUT,check=False).returncode
        text = log.read_text(encoding="utf8",errors="replace")
        ctx.event("exit",dict(log=log.name,sha256=sha(log),rc=rc))
        if rc:
            print(text[-1200:],file=sys.stderr,flush=True)
            raise RuntimeError(f"{name} failed, see {log}")
        c.target.checked(ctx.j,path,h)
        verify_release(c)
        return text
    c.target.command = command


def invoke(c,args):
    if c.mode in ("rescore","summary"):
        adapt_reader(c)
    elif c.mode=="unified":
        need(args and args[0]=="multi","unified multi required")
        adapt_unified(c)
    elif c.mode=="dispatch":
        adapt_dispatch(c)
    elif c.mode=="expand":
        need(args and args[0]=="audit","expand audit required")
        adapt_expand(c)
    else:
        raise ValueError("unsupported operation")
    original = sys.argv
    sys.argv = [str(c.entry),*args]
    try:
        print("ARCHIVED176",c.mode,json.dumps(c.files,sort_keys=True),file=sys.stderr,flush=True)
        if c.mode=="expand":
            # Original expand audit has no lock of its own. Archive publication
            # and restoration take the matching exclusive lock.
            import fcntl
            with safe(c.j,c.j/"logs/dtu-score.lock").open("rb") as lock:
                fcntl.flock(lock,fcntl.LOCK_SH)
                return c.target.main()
        if c.mode=="summary":
            try:
                return c.target.main()
            except Exception as exc:
                print("R176 REJECT",type(exc).__name__,str(exc),file=sys.stderr)
                return 2
        return c.target.main()
    finally:
        sys.argv = original
        verify_release(c)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=tuple(PINS))
    p.add_argument("arguments",nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    v,j = [Path(os.environ[k]) for k in ("V","J")]
    need(__debug__ and sys.platform=="linux" and v.name=="VRLab" and v.parts[:3]==("/","XYAIFS00","HOME")
         and v.resolve(strict=True)==v and j.parent==v and j.resolve(strict=True)==j,"allocation")
    safe(j,HERE)
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    return invoke(setup(j,a.mode),a.arguments)


if __name__=="__main__":
    sys.exit(main())
