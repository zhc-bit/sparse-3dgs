"""R179 gated cached arms for the eleven R178 expansion scenes.

plan|run --approval SHA --scan 55 --views 10 --arm aux|none|Original
verify --approval SHA --attempt /absolute/attempt-... --complete-sha SHA
For aux, --views 5 is also valid. No direct parent or DEV override.
Requires V, J, RUN179_SHA and the R178 expansion environment.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import time
import traceback
from types import FunctionType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
EXPAND = "20f0efd3735bf0c243fa0248ecc46cdde0df48f4f93f880dd5c0385aba452560"
ARMS = ((5,"aux"),(10,"aux"),(10,"none"),(10,"Original"))


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def context(j):
    v = Path(os.environ["V"])
    path = Path(os.environ.get("EXPAND178",HERE.with_name("r178_expand.py")))
    need(__debug__ and v.is_absolute() and v.name=="VRLab" and v.resolve(strict=True)==v and
         j.parent==v and j.resolve(strict=True)==j and Path(os.environ["J"])==j and
         all(p.is_absolute() and j in p.parents and p.resolve(strict=True)==p for p in (HERE,path)),
         "workspace")
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==os.environ["RUN178_SHA"]==EXPAND and
         hashlib.sha256(HERE.read_bytes()).hexdigest()==os.environ["RUN179_SHA"],"driver identity")
    x = importlib.util.module_from_spec(importlib.util.spec_from_file_location("r178_expand",path))
    exec(compile(raw,str(path),"exec"),x.__dict__)
    c = x.context(j)
    c.x = x
    need(c.driver==EXPAND and os.environ["RUN177_SHA"]==x.BASE,"R177/R178 release")
    c.tag = dict(c.new,driver=x.pin(os.environ["RUN179_SHA"]))
    pairs = x.load(j,Path(os.environ.get("PAIRS178",path.with_name("r178_pairs.py"))),x.PAIRS)
    c.r = x.load(j,Path(os.environ.get("READOUT178",path.with_name("r178_readout.py"))),pairs.READOUT)
    need(c.r.DRIVER==x.BASE and c.r.PORT==x.PORT and pairs.DEV==x.DEV and pairs.REST==x.REST and
         pairs.SOURCES==x.IDS,"model reader release")
    c.H = NS(SCANS=x.DEV+x.REST,SOURCES=x.IDS,TEST=pairs.VIEWS)
    c.code = {HERE:c.tag["driver"],path:EXPAND,c.b.HERE:x.BASE,pairs.THIS:x.PAIRS,c.r.HERE:pairs.READOUT,
              c.b.ROOT/"r176_worker.py":c.b.WORKER,Path(os.environ["PORT"]):x.PORT}
    c.code.update({c.b.ROOT/(k+".py"):h for k,h in c.b.PINS.items()})
    check_code(c)
    return c


def check_code(c):
    for p,h in c.code.items():
        need(c.x.sha(c.x.safe(c.j,p))==h,("program changed",p))


def policy(c,n,N,arm):
    need(type(n) is int and n in c.x.REST and type(N) is int and (N,arm) in ARMS,"R179 scope")
    cfg = dict(c.b.policy(c.x.DEV[0],N,arm),scan=n)
    need(all(dict(c.b.policy(k,N,arm),scan=n)==cfg for k in c.x.DEV) and
         cfg["fresh"] is False and cfg["sources"]==(3 if arm=="aux" else N),"cached policy")
    return cfg


def sealed(c,root,optional=False):
    """A failed attempt is never a substitute for a committed model."""
    x = c.x
    x.safe(c.j/"out",root)
    found = []
    for d in sorted(root.glob("attempt-*")):
        need(x.safe(root,d).is_dir() and re.fullmatch(r"attempt-\d+",d.name),"attempt path")
        p = x.safe(d,d/"complete.json")
        if p.exists():
            need(p.is_file() and not (d/"failure.log").exists(),"failed completion")
            found.append(d)
    need(len(found)==1 or (optional and not found),("unique completion required",root,len(found)))
    return found[0] if found else None


def record(c,obj,name):
    return c.x.read(obj.d,obj.d/name,obj.q["files"][name])


def ref(c,d,h):
    return dict(file=(d/"complete.json").relative_to(c.j).as_posix(),sha256=h)


def parent(c,doc,gate,n,N):
    x = c.x
    if n in x.DEV:
        # Already fully verified in the externally pinned R178 audit. Recheck
        # every receipt and every JSON object used here against that exact pin.
        row, = (r for r in doc["development"] if r["scan"]==n and r["N"]==N)
        p,q = x.ref(c.j,row["model"])
        d,h = p.parent,row["model"]["sha256"]
        need(d.parent==c.j/f"out/R177/scan{n}-n{N}/primary" and p.name=="complete.json"
             and q["release"]==c.old and q["config"]==x.policy(n,N) and
             q["parents"]=={} and q["engine"]==doc["engine"],"approved development parent")
        obj = NS(d=d,q=q)
        g = record(c,obj,"graph.json")
    else:
        d = sealed(c,c.j/f"out/R178/scan{n}-n{N}/primary")
        p = d/"complete.json"
        h = x.sha(p)
        m = c.r.model(c.j,d,h,c.H)  # all child hashes, field, camera order and mesh readback
        q,g = m.q,m.g
        x.product(c,d,q,doc,gate)
        need(q==x.read(d,p,h) and q["config"]==x.policy(n,N),"R178 parent identity")
    need(g["scan"]==n and g["N"]==N and g["seal"]==doc["view_seal"] and
         g["source"]==x.IDS[:N] and g["folder"]==str(c.j/"out/views177"),"parent cameras")
    return NS(q=q,d=d,g=g,h=h,link=ref(c,d,h))


def auxiliary(c,o,parents,N):
    a,b = parents["trio"],parents["primary"]
    f = record(c,a,"fixed.json")
    sig,ids = c.r.signature,c.x.IDS
    pins = {k:c.b.PINS["r177_"+k] for k in ("front","motion","consensus")}
    pins["auxiliary"] = c.b.PINS["r179_aux"]
    for role,r in (("A",f),("B",o)):
        need(r["digest"]==sig({k:v for k,v in r.items() if k!="digest"}) and
             r["pins"]==pins and r["version"]=="R179B-fixed-three-v1" and
             r["scan"]==a.g["scan"] and r["role"]==role and r["source"]==ids[:3] and
             r["positions"]==3*504*672,"fixed-three receipt")
    need(o["branch"]=="auxiliary" and o["reference"]==f["digest"] and o["observers"]==ids[3:N]
         and o["controller"]==f["controller"] and f["control_receipt"]==sig(a.q["motion"])
         and o["source_motion"]==f["fixed"]["motion"]==a.q["motion"]["output"] and
         o["source_front"]==f["fixed"]["front"]==a.q["front"] and
         o["source_input"]==a.g["input"] and f["fixed"]["camera"]["graph"]==sig(a.g) and
         o["observer_graph"]==sig(b.g) and o["temporary_depth"]=="D7 center" and
         o["original"]["signatures"]==f["observations"]["signatures"],"auxiliary parent leakage")
    checks = o["edge_checks"]
    expected = [[w,i,j] for w in (5,7) for i in range(N) for j in range(N) if i!=j and min(i,j)<3]
    need(checks["actual"]==expected and checks["cycles"]==checks["searches"]==len(expected) and
         checks["planes"]==49 and checks["windows"]==[7,5] and
         checks["additional_per_window"]==checks["reverse_per_window"]==3*(N-3),
         "incomplete auxiliary directions")


def same_targets(c,obj,parent):
    """ZIP metadata and compression are irrelevant. The arrays must be bitwise identical."""
    key = "targets.npz"
    if obj.q["files"][key]==parent.q["files"][key]:
        return True
    import numpy as np
    a,b = (c.x.safe(p.d,p.d/key) for p in (obj,parent))
    need(c.x.sha(a)==obj.q["files"][key] and c.x.sha(b)==parent.q["files"][key],"target checksum")
    with np.load(a,allow_pickle=False) as x, np.load(b,allow_pickle=False) as y:
        need(sorted(x.files)==sorted(y.files)==["mask","target","z"],"target archive")
        for k in x.files:
            left,right = x[k],y[k]
            if left.shape!=right.shape or left.dtype!=right.dtype or c.r.raw(left)!=c.r.raw(right):
                return False
    return True


def intervention(c,obj,parents):
    """Read the actual receipts. A cached none branch deliberately has no evidence.npz."""
    q = obj.q
    cfg = q["config"]
    n,N,v,s = (cfg[k] for k in ("scan","N","variant","sources"))
    b = parents["primary"]
    a = parents.get("trio",b)
    ids = c.x.IDS[:s]
    f = q["files"]
    need(q["parents"]=={k:p.h for k,p in parents.items()} and q["front"]==a.q["front"] and
         q["motion"]==a.q["motion"]==record(c,obj,"motion.json") and q["motion"]["fraction"]==.7 and
         q["engine"]==a.q["engine"]==b.q["engine"] and record(c,obj,"graph.json")==a.g and
         ("observers.json" not in f if v!="aux" else record(c,obj,"observers.json")==b.g),
         "cached source or observer changed")
    need(not {"front177.json","front177-start.json","charts.npz","movement.npz","failure.log",
              "fixed.json","regression.json"}.intersection(f) and "targets.npz" in f and
         "Pile/median.npz" in f and ("evidence.npz" in f)==(v!="none") and
         ("Pile/surface_all.ply" in f)==(s>3),"wrong cached output files")
    man = record(c,obj,"manifest.json")
    args = man["args"]
    need(man["root"]==str(obj.d) and man["config"]==cfg and man["release"]==q["release"] and
         args["parent"]==str(b.d) and args["trio"]==(str(a.d) if v=="aux" else "None") and
         args["cold"]=="None" and args["operation"]=="run" and args["arm"]==v and
         args["scan"]==str(n) and args["views"]==str(N) and 0<=float(args["device_gib"])<=32 and
         0<=float(args["host_gib"])<=60,"manifest parents or cache limits")
    events = c.x.safe(obj.d,obj.d/"events.jsonl")
    need(c.x.sha(events)==f["events.jsonl"],"events changed")
    stages = [json.loads(line)["stage"] for line in events.read_bytes().splitlines()]
    required = ["setup","cached_front","measure_and_solve","checkpoint","graph","extinction",
                "geometry_checks","optics","appearance_mesh","verified","finish"]
    need([x for x in stages if x in required]==required and stages[-1]=="finish" and
         not set(stages).intersection({"weights","input","front","motion","compatibility"}),
         "cached stage sequence")
    info = record(c,obj,"optics.json")
    o = record(c,obj,"observations.json")
    need(o["source"]==info["source"]==ids and info["label"]==cfg["optics"] and info["scan"]==n and
         info["points"]==q["points"]==s*504*672 and len(info["checks"])==3*s and
         all(t["invalid"]==t["error"]==0 for t in info["checks"]) and
         [t["iteration"] for t in info["trace"]]==[0,1,4,8,16,24,32,40,48],"optics scope")
    if v=="aux":
        auxiliary(c,o,parents,N)
        return
    need(o["third"] is False and o["branch"]==cfg["branch"] and info["passes"]==49,
         "ten-source branch")
    if v=="none":
        need(o["measured"]==o["propagated"]==info["propagated"]==0 and o["solver"]==o["windows"]=={}
             and o["anchors"]==dict(original=o["direct"],extra=0,joint=0,disagree=0,revised=0),
             "measurement or propagation remained")
        import numpy as np
        with np.load(obj.d/"targets.npz",allow_pickle=False) as z:
            need(set(z.files)=={"z","mask","target"} and c.r.raw(z["z"])==q["motion"]["output"]["z"]
                 and c.r.raw(z["mask"])==q["front"]["keep"] and int(z["mask"].sum())==o["direct"],
                 "none moved positions or altered anchor mask")
    else:
        base = record(c,b,"observations.json")
        freq = info["frequency"]
        first = record(c,b,"optics.json")["frequency"]
        need(v=="Original" and o["current"]["signatures"]==base["current"]["signatures"] and
             all(o[k]==base[k] for k in ("direct","measured","d","valid","mean","mass")) and
             same_targets(c,obj,b) and
             c.x.pin(freq["original"])==freq["fingerprint"]==first["original"],"original frequency control")


def prepare(c,n,N,arm,approval):
    cfg = policy(c,n,N,arm)
    x = c.x
    doc,gate = x.gate(c,approval)

    def sources(scan):
        result = {"primary":parent(c,doc,gate,scan,N)}
        if arm=="aux":
            result["trio"] = parent(c,doc,gate,scan,3)
        return result

    # The implementation check is separate from all performance metrics.
    development = {}
    for k in x.DEV:
        d = sealed(c,c.j/f"out/R177/scan{k}-n{N}/{arm}")
        h = x.sha(d/"complete.json")
        m = c.r.model(c.j,d,h,c.H)
        need(m.cfg==c.b.policy(k,N,arm) and m.q["release"]==c.old and
             m.q==x.read(d,d/"complete.json",h),"development arm identity")
        intervention(c,m,sources(k))
        development[str(k)] = ref(c,d,h)
    parents = sources(n)
    review = dict(schema="r179.extend.1",gate=gate,development=development,
                  parents={k:p.link for k,p in parents.items()},reader=c.x.sha(c.r.HERE),
                  pairs=x.PAIRS,base=x.BASE)
    root = x.safe(c.j,c.j/f"out/R179/scan{n}-n{N}/{arm}")
    return NS(cfg=cfg,doc=doc,review=review,parents=parents,root=root,approval=approval)


def current(c,t):
    """Recheck the approval, references, uniqueness and program pins before publication."""
    x = c.x
    check_code(c)
    doc,gate = x.gate(c,t.approval)
    need(doc==t.doc and gate==t.review["gate"],"approval changed")
    for rows in (t.review["development"],t.review["parents"]):
        for link in rows.values():
            p,_ = x.ref(c.j,link)
            need(sealed(c,p.parent.parent)==p.parent,"selection changed")


def product(c,t,d,q):
    cfg = t.cfg
    need(d.parent==t.root and re.fullmatch(r"attempt-\d+",d.name) and q["config"]==cfg and
         q["release"]==c.tag and q["engine"]==t.doc["engine"],"extension identity")
    obj = NS(q=q,d=d)
    man = record(c,obj,"manifest.json")
    need(man["review"]==t.review and man["gate"]==t.review["gate"] and
         man["args"]["approval"]==t.approval,"approval provenance")
    intervention(c,obj,t.parents)


def inspect(c,t,d,h):
    need(d==sealed(c,t.root),"wrong or ambiguous attempt")
    q = c.x.read(d,d/"complete.json",h)
    m = c.r.model(c.j,d,h,c.H)
    need(m.q==q,"completion changed")
    product(c,t,d,q)
    current(c,t)
    return q


def verify(j,d,complete_sha,approval_sha):
    c = context(j)
    c.x.safe(j/"out/R179",d)
    cfg = c.x.read(d,d/"complete.json",c.x.pin(complete_sha))["config"]
    t = prepare(c,cfg["scan"],cfg["N"],cfg["variant"],approval_sha)
    return inspect(c,t,d,complete_sha)


def cached_compute(c,t,C,W,d,a,event):
    """Reuse the pinned R177 function bodies with a private, narrower parent resolver.

    The original DEV-only policy and R177-only match stay untouched. The private
    resolver accepts only the exact R178 primary paths already verified above.
    """
    x,b = c.x,c.b
    by_N = {p.q["config"]["N"]:p for p in t.parents.values()}
    need(C.J==c.j and t.cfg==policy(c,a.scan,a.views,a.arm) and a.approval==t.approval and
         d.parent==t.root and not t.cfg["fresh"] and a.cold is None and
         a.parent==t.parents["primary"].d and a.trio==(t.parents["trio"].d if a.arm=="aux" else None),
         "cached parent selection")

    def requested(n,N,v):
        need(n==t.cfg["scan"] and N in by_N and v=="primary","unapproved source request")
        return x.policy(n,N)

    def selected(j,worker,path,cfg,engine,tag):
        p = by_N[cfg["N"]]
        need(j==c.j and worker is W and tag==c.tag and path==p.d and
             cfg==p.q["config"]==requested(cfg["scan"],cfg["N"],cfg["variant"]) and
             engine==p.q["engine"]==t.doc["engine"] and p.q["release"]==c.new and
             x.read(path,path/"complete.json",p.h)==p.q and p.q["files"]==b.files(W,path),
             "changed or unapproved source")
        x.product(c,path,p.q,t.doc,t.review["gate"])
        return p.q

    restore = FunctionType(b.restored.__code__,dict(vars(b),match=selected))
    compute = FunctionType(b.compute.__code__,dict(vars(b),policy=requested,restored=restore))
    return compute(C,W,c.tag,t.doc["engine"],d,t.cfg,a,event)


def attempt(c,t,W,P,a):
    j,x = c.j,c.x
    need(shutil.disk_usage(j).free>12*(1<<30),"available capacity")
    d = x.safe(t.root,t.root/f"attempt-{time.time_ns()}")
    d.mkdir(parents=True,exist_ok=False)
    a.parent = t.parents["primary"].d
    a.trio = t.parents["trio"].d if a.arm=="aux" else None
    a.cold = a.attempt = None
    P.seal(d/"manifest.json",dict(config=t.cfg,release=c.tag,root=str(d),gate=t.review["gate"],
                                  review=t.review,args={k:str(v) for k,v in vars(a).items()}))
    print("ATTEMPT",d,flush=True)
    start = time.perf_counter()
    try:
        with (d/"events.jsonl").open("x") as log:
            C,engine = P.runtime(j)
            need(engine==t.doc["engine"],"different Pile runtime")
            C.A.init()
            C.k.precise()
            C.k.reset39()

            def event(name,stats=None):
                C.torch.cuda.synchronize()
                item = dict(stage=name,elapsed=time.perf_counter()-start,utc_ns=time.time_ns(),
                            allocated=C.torch.cuda.memory_allocated(),detail=stats)
                print(json.dumps(item,allow_nan=False),file=log,flush=True)
                print("STAGE",name,round(item["elapsed"],3),flush=True)

            event("setup")
            with W.peaks(C.torch) as peaks:
                result = cached_compute(c,t,C,W,d,a,event)
            event("finish")
        result.update(config=t.cfg,release=c.tag,engine=engine,peaks=peaks,files=c.r.files(d),
                      seconds=time.perf_counter()-start,device=C.torch.cuda.get_device_name())
        product(c,t,d,result)
        current(c,t)
        for p in t.parents.values():
            need(p.q["files"]==c.r.files(p.d),"parent changed in flight")
        need(sealed(c,t.root,True) is None,"other completion")
        P.seal(d/"complete.json",result)
        h = x.sha(d/"complete.json")
        inspect(c,t,d,h)
    except BaseException:
        with (d/"failure.log").open("x") as f:
            traceback.print_exc(file=f)
        raise
    print("DONE179",d,h,result["seconds"],peaks,flush=True)


def execute(c,a):
    need(0<=a.device_gib<=32 and 0<=a.host_gib<=60,"cache budgets")
    t = prepare(c,a.scan,a.views,a.arm,a.approval)
    prior = sealed(c,t.root,True)
    if prior:
        h = c.x.sha(prior/"complete.json")
        inspect(c,t,prior,h)
        print("REUSED179",prior,h,flush=True)
    if a.operation=="plan":
        print("PLAN179",json.dumps(dict(config=t.cfg,review=t.review,existing=bool(prior)),
                                    sort_keys=True,allow_nan=False),flush=True)
        return
    if not prior:
        W,P = c.x.release(c)
        attempt(c,t,W,P,a)


def run(c,a):
    import fcntl
    with c.x.safe(c.j,c.j/"logs/r173.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(c,a)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ops = parser.add_subparsers(required=True,dest="operation")
    for name in ("plan","run"):
        p = ops.add_parser(name)
        p.add_argument("--approval",required=True)
        p.add_argument("--scan",type=int,required=True)
        p.add_argument("--views",type=int,choices=(5,10),required=True)
        p.add_argument("--arm",choices=("aux","none","Original"),required=True)
        p.add_argument("--device-gib",type=float,default=16.)
        p.add_argument("--host-gib",type=float,default=40.)
    v = ops.add_parser("verify")
    v.add_argument("--approval",required=True)
    v.add_argument("--attempt",required=True,type=Path)
    v.add_argument("--complete-sha",required=True)
    a = parser.parse_args()
    j = Path(os.environ["J"])
    if a.operation!="run":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.operation=="verify":
        verify(j,a.attempt,a.complete_sha,a.approval)
        print("VERIFIED179",a.attempt,a.complete_sha,flush=True)
    elif a.operation=="plan":
        execute(context(j),a)
    else:
        run(context(j),a)


if __name__=="__main__":
    main()
