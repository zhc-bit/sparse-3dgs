"""Record fresh nearest/random pre-fit inputs, preserving the R177 driver and outputs.

Call with the original r177_run.py run --scan ... --views 10 --arm nearest
arguments. Timing is observational; sidecar serialization follows the
original completion receipt. Require a subsequent original verify.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace

HERE=Path(__file__).absolute()
RUN="470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537"


def need(q,msg):
    if not q:
        raise ValueError(str(msg))


def safe(root,p):
    need(root in p.parents and p.is_absolute() and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def attach(t):
    """Observe the original function return; no tensor or array edits."""
    original=t.imports
    cache={}
    def monitored(j):
        mods=original(j)
        f,m,*rest=mods
        def motion(C,n,w,*a,**kw):
            result=m.motion(C,n,w,*a,**kw)
            need(not cache and C.J==j,"capture identity")
            cache.update(w=w,u=result[0],n=n,np=C.np)
            return result
        proxy=SimpleNamespace(**vars(m))
        proxy.motion=motion
        return [f,proxy,*rest]
    compute=t.compute
    def call(C,W,tag,engine,d,cfg,args,event):
        need(args.operation=="run" and cfg["variant"] in ("nearest","random") and
             cfg["N"]==10 and cfg["fresh"] and cfg==t.policy(args.scan,args.views,args.arm),
             "control runs only")
        value=compute(C,W,tag,engine,d,cfg,args,event)
        need(cache["n"]==args.scan,"wrong scan")
        cache.update(d=d,cfg=cfg)
        return value
    t.imports=monitored
    t.compute=call
    return cache


def dump(np,path,table,reference):
    def validate(values):
        need(set(values)==set(reference),"array names")
        for k in reference:
            x=values[k]
            need(x.dtype.kind in "biuf" and np.isfinite(x).all() and
                 hashlib.sha256(np.ascontiguousarray(x)).hexdigest()==reference[k],("array",k))
    validate(table)
    with path.open("xb") as f:
        np.savez_compressed(f,**table)
        f.flush()
        os.fsync(f.fileno())
    with np.load(path,allow_pickle=False) as z:
        validate(z)
    return sha(path)


def finish(j,cache,program):
    n=cache["n"]
    variant=cache["cfg"]["variant"]
    need(variant in ("nearest","random") and n in (24,37,40,106),"control")
    d=safe(j/f"out/R177/scan{n}-n10/{variant}",cache["d"])
    need(d.name.startswith("attempt-") and d.name[8:].isdigit(),"attempt")
    cp=safe(d,d/"complete.json")
    h=sha(cp)
    q=json.loads(cp.read_bytes())
    need(q["config"]==cache["cfg"] and q["release"]["driver"]==RUN and
         q["parents"]=={} and q["points"]==10*504*672,"primary provenance")
    out=safe(j,j/"out/R179/snapshots"/d.name)
    out.mkdir(parents=True,exist_ok=False)
    files={}
    for file,key,ref in (("charts.npz","w",q["front"]),("movement.npz","u",q["motion"]["output"])):
        files[file]=dump(cache["np"],safe(out,out/file),cache[key],ref)
    need(sha(cp)==h and sha(HERE)==program,"receipt or script changed")
    stamp=dict(schema="r179.snapshot.1",source=str(cp),sha256=h,files=files,program=program)
    path=safe(out,out/"complete.json")
    with path.open("x") as f:
        json.dump(stamp,f,sort_keys=True,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    need(json.loads(path.read_bytes())==stamp and all(sha(out/k)==v for k,v in files.items()),
         "snapshot publication")
    print("SNAPSHOT179",out,sha(path),h,flush=True)
    return path


def main():
    j,v=(Path(os.environ[k]) for k in ("J","V"))
    need(__debug__ and j.parent==v and v.name=="VRLab" and j.resolve(strict=True)==j and
         v.parts[:3]==("/","XYAIFS00","HOME") and sys.platform=="linux","allocation")
    h=sha(safe(j,HERE))
    src=safe(j,Path(os.environ["RUN177"]))
    raw=src.read_bytes()
    need(h==os.environ["SNAPSHOT179_SHA"] and
         hashlib.sha256(raw).hexdigest()==RUN==os.environ["RUN177_SHA"],"driver pins")
    need(len(sys.argv)==8 and sys.argv[1]=="run" and sys.argv[2]=="--scan" and
         sys.argv[3] in ("24","37","40","106") and sys.argv[4:7]==["--views","10","--arm"] and
         sys.argv[7] in ("nearest","random"),"unexpected control arguments")
    t=ModuleType("r177_run")
    t.__file__=str(src)
    exec(compile(raw,str(src),"exec"),vars(t))
    cache=attach(t)
    t.main()
    need(sha(src)==RUN,"release changed")
    finish(j,cache,h)


if __name__=="__main__":
    main()
