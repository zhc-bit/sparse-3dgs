"""R177 development. Separate cached diagnostic arms from fresh full runs."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

HERE = Path(__file__).absolute()
ROOT = HERE.parent
PINS = {
    "r176_inputs": "538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b",
    "r177_views": "a76ea725c5ff73d60bd636debb40645fbce292408a6b7f75e2b2edebdcdcf4fa",
    "r177_front": "4cb60c5c0cdd807efc7974303eaf361feb365de1e92d7cc68b6c73e00c4c0225",
    "r177_consensus": "3981fb07f6a22d994195912c4b8740bfa68117bfd587010e1eb5602cca75dbfd",
    "r177_motion": "eebd4af9200e801d585e78c3939616321ffa4bab7febe042afefe458de2b2ec7",
    "r177_optics": "f6036fcb4a14a159af34e1611951cc1b650201ec341b6f7ab1e5165296058712",
    "r177_sh": "44f72dafea5172feb0163d51b7b61d7129b4bbffbcae63bfa3f74cd2813a9325",
    "r177_appearance": "1517237ff5bde1202273920500d8ae30a2af550a017f5eff8b721ce44c3142fc",
    "r177_verify": "2fd2b832da2b3913beb5fb32a2f4a755492f3801a7de6cbad322611fab85d1bc",
    "r179_aux": "9b05020d2eb0b4492e3149998b00c751d4165aca4f371697afd39405bcd60f8d"
}
WORKER = "fed9013973f64d7ce5847b0e0c88fbf047a200140058c0c1611e41a856e0207a"
DEV = (24,37,40,106)
STRATEGIES = ("information","nearest","random")
CHOICES = ("primary","nearest","random","equal180","full","none","third","MeanPile","Original","aux")


def need(test,msg):
    if not test:
        raise ValueError(str(msg))


def child(j,p):
    need(p.is_absolute() and j in p.parents and p.resolve()==p, p)
    return p


def policy(scan,N,variant):
    need(scan in DEV and N in (3,5,10) and variant in CHOICES,"development gate")
    need(N!=3 or variant=="primary","only primary at 3 views")
    sources = 3 if variant=="aux" else N
    return dict(scan=scan,N=N,variant=variant,sources=sources,
                strategy=variant if variant in STRATEGIES else "information",
                steps=180 if variant=="equal180" else 60*sources,
                branch=variant if variant in ("none","full","aux") else "sparse",
                third=variant=="third",optics=variant if variant in ("MeanPile","Original") else "Pile",
                fresh=variant in ("primary","nearest","random","equal180"),seed=601,
                size=[504,672],windows=[7,5],fraction=.70,fit=[48,24])


def release(j):
    import hashlib
    def check(p,h):
        with child(j,p).open("rb") as f:
            need(hashlib.file_digest(f,"sha256").hexdigest()==h,p)
    need(__debug__ and j.resolve(strict=True)==j and j.parent.name=="VRLab","workspace")
    check(HERE,os.environ["RUN177_SHA"])
    check(ROOT/"r176_worker.py",WORKER)
    for name,h in PINS.items():
        check(ROOT/(name+".py"),h)
    sys.path.insert(0,str(ROOT))
    import r176_worker as W
    need(Path(W.__file__)==ROOT/"r176_worker.py","worker")
    P = W.module(j,"PORT",W.PORT)
    tag = dict(driver=W.sha(HERE),modules=PINS,port=W.PORT,worker=WORKER)
    return W,P,tag


def imports(j):
    sys.path.insert(0,str(ROOT))
    modules = {}
    for key in PINS:
        mod = importlib.import_module(key)
        need(Path(mod.__file__).absolute()==ROOT/(key+".py"),key)
        modules[key] = mod
    F = modules["r177_front"]
    need(F.I.roots()[1]==j and tuple(F.V.DEV)==DEV,"allocation")
    return [modules["r"+x] for x in ("177_front","177_motion","177_optics","177_appearance","177_verify","179_aux")]


def files(W,d):
    return {p.relative_to(d).as_posix():W.sha(child(d,p)) for p in sorted(d.rglob("*"))
            if p.is_file() and p!=d/"complete.json"}


def match(j,W,x,config,engine,tag):
    d = child(j/"out/R177",x)
    q = W.read(j,d/"complete.json")
    need(q["config"]==config and q["engine"]==engine and q["release"]==tag,"identity drift")
    need(q["files"]==files(W,d),"changed product")
    return q


def snapshot(C,d,w,u,data,evidence):
    for name,table in (("charts",w),("movement",u),("evidence",evidence),("targets",data)):
        if not table:
            continue
        need(all(not a.dtype.hasobject and C.np.isfinite(a).all() for a in table.values()),name)
        with C.R.produce(d/(name+".npz")) as f:
            C.np.savez_compressed(f,**table)


def restored(C,W,F,M,x,config,engine,tag):
    n,N = config["scan"],config["N"]
    q = match(C.J,W,x,config,engine,tag)
    _,trip,_,g = F.read(C,n,N)
    need(g==W.read(C.J,x/"graph.json"),"input no longer matches")
    w = C.load(x/"charts.npz")
    u = C.load(x/"movement.npz")
    need({k:C.k.rawsha(v) for k,v in w.items()}==q["front"],"front checksum")
    F.validate_outputs(w,trip,g,C.A.N.cal)
    M.check_trip(w,trip)
    M.check_move(C,w,u)
    need({k:C.k.rawsha(v) for k,v in u.items()}==q["motion"]["output"],"motion checksum")
    return w,trip,g,u,q


def baseline(C,W,n,d,ref,w,trip,u,data,details):
    """Report independent cold drift separately from the exact same-input test."""
    root = child(C.J/"out/R176",ref)
    r = W.read(C.J,root/"receipt.json")
    need(root.name==f"scan{n}-r1" and r["scan"]==n and r["repeat"]==1 and
         r["method"]=="Pile" and r["mode"]=="cold" and r["initialization"]["worker"]==WORKER,
         "independent reference")
    proof = C.R.verify(child(root,root/"Pile"))
    need(proof["request"]["source"]==PINS["r176_inputs"] and proof["request"]["scan"]==n and
         r["field_sha"]==W.sha(root/"Pile/field.json") and r["mesh_sha"]==W.sha(root/"Pile/surface.ply"),
         "cold evidence")
    older = C.R.verify(child(root,root/"move-U70"))
    move0 = C.load(root/"move-U70/motion.npz")
    need(older["output"]==C.B.sig(move0),"cold motion")
    cold_obs = proof["request"]["observations"]
    with C.torch.no_grad():
        original,obs = C.prep(n,w,trip,u)
    evidence = dict(cold=str(root),cold_receipt=W.sha(root/"receipt.json"),
        front={k:C.k.rawsha(w[k])==h for k,h in r["front"].items()},
        motion={k:C.np.array_equal(u[k],t) for k,t in move0.items()},
        cold_observations={k:details[k]==v for k,v in cold_obs.items()},
        same_input={k:details[k]==v for k,v in obs.items()},
        identical_targets={k:C.np.array_equal(original[k],v) for k,v in data.items()})
    C.R.put(d/"regression.json",evidence)
    need(all(evidence["same_input"].values()) and all(evidence["identical_targets"].values()),
         "check first changed observation on frozen inputs")
    return evidence


def compute(C,W,tag,engine,d,cfg,args,event):
    F,M,O,A,V,B = imports(C.J)
    n,N = cfg["scan"],cfg["N"]
    parents = {}
    if cfg["fresh"]:
        model,api,_ = C.k.setup()
        net = C.k.getnet()
        C.k.reset39()
        C.k.precise()
        event("weights")
        _,trip,_,g = F.read(C,n,N,cfg["strategy"])
        event("input")
        w,summary,peak = F.estimate(C,trip,api,model,net,d,g)
        event("front",dict(anchors=int(summary["anchors"]),peak=int(peak)))
        u,motion = M.motion(C,n,w,steps=cfg["steps"])
        event("motion",dict(steps=cfg["steps"],control=motion["parameters"]))
    else:
        w,trip,g,u,q = restored(C,W,F,M,args.parent,policy(n,N,"primary"),engine,tag)
        motion = q["motion"]
        parents["primary"] = W.sha(args.parent/"complete.json")
        event("cached_front")
    evidence = {}
    if cfg["branch"]=="aux":
        w3,trip3,g3,u3,q3 = restored(C,W,F,M,args.trio,policy(n,3,"primary"),engine,tag)
        signed = W.read(C.J,args.trio/"fixed.json")
        parents["trio"] = W.sha(args.trio/"complete.json")
        data,cache,obs = B.auxiliary(C,n,w3,trip3,u3,w,trip,g,signed,g3,evidence=evidence)
        C.R.put(d/"observers.json",g)
        w,trip,g,u,motion = w3,trip3,g3,u3,q3["motion"]
    else:
        data,cache,obs = M.prep(C,n,w,trip,u,g,third=cfg["third"],branch=cfg["branch"],evidence=evidence)
    event("measure_and_solve")
    C.R.put(d/"graph.json",g)
    C.R.put(d/"observations.json",obs)
    C.R.put(d/"motion.json",motion)
    control = N==3
    if control:
        C.R.put(d/"fixed.json",B.freeze(C,n,w,trip,u,g,data,obs,motion))
        baseline(C,W,n,d,args.cold,w,trip,u,data,obs)
        event("compatibility")
    if cfg["variant"]=="primary":
        snapshot(C,d,w,u,data,evidence)
    else:
        snapshot(C,d,{}, {},data,evidence)
    event("checkpoint")
    front = {k:C.k.rawsha(v) for k,v in w.items()}
    ids = list(g["source"])
    need(len(ids)==cfg["sources"] and tuple(ids)==F.ORDER[:len(ids)],"source leak")
    request = dict(config=cfg,parents=parents,front=front,graph=F.V.signature(g),
                   observations=W.sha(d/"observations.json"),motion=W.sha(d/"motion.json"),
                   release=tag,engine=engine,upstream=C.P,weights=C.k.base.FILES,raft=C.k.SHA)
    C.R.put(d/"request.json",request)
    fd = d/"Pile"
    C.torch.cuda.empty_cache()
    # Optics writes a PTX directory. Deployment requires a fresh directory.
    field,info = O.solve(C,w,data,cache,d/"calibration",label=cfg["optics"],ids=ids,event=event,
                         cuda_cache_gib=args.device_gib,host_cache_gib=args.host_gib)
    C.R.put(d/"optics.json",info)
    event("optics")
    proof = A.build(C,w,trip,field,ids,fd,request,max_cache_gib=args.device_gib,
                    check_sh=V.audit if control else None)
    event("appearance_mesh")
    count = len(ids)*504*672
    need(info["points"]==count and info["source"]==ids and proof["fit"]["steps"]==24,"solver scope")
    meta = W.read(C.J,fd/"field.json")
    need(meta["count"]==count and meta["camera_ids"]==ids and meta["degree"]==3,
         "encoded source table")
    for name,fn in (("three","surface.ply"),("all","surface_all.ply" if len(ids)>3 else "surface.ply")):
        part = proof["mesh"][name]
        need(part["vertices"]>0 and part["faces"]>0 and part["sha"]==W.sha(fd/fn),"mesh readback")
    depth = C.load(fd/"median.npz")
    need(depth["z"].shape==(len(ids),504,672) and C.np.isfinite(depth["z"]).all() and
         all(C.np.array_equal(depth[k],w[k]) for k in ("K","E")),"median grid")
    need(proof["angular"]["bound"]<=1.e-5 and proof["field_sha"]==W.sha(fd/"field.json") and
         proof["field_sha"]==proof["mesh"]["field"],"field identity")
    event("verified",dict(count=count,field=proof["field_sha"]))
    return dict(front=front,motion=motion,proof=proof,parents=parents,points=count)


def attempt(j,W,P,tag,cfg,a):
    root = child(j,j/"out/R177"/f"scan{a.scan}-n{a.views}"/a.arm)
    need(shutil.disk_usage(j).free>12*(1<<30),"available capacity")
    d = child(root,root/f"attempt-{time.time_ns()}")
    d.mkdir(parents=True,exist_ok=False)
    P.seal(d/"manifest.json",dict(config=cfg,release=tag,root=str(d),args={k:str(v) for k,v in vars(a).items()}))
    print("ATTEMPT",d,flush=True)
    start = time.perf_counter()
    with (d/"events.jsonl").open("x") as log:
        try:
            C,engine = P.runtime(j)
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
                result = compute(C,W,tag,engine,d,cfg,a,event)
            event("finish")
        except BaseException:
            with (d/"failure.log").open("x") as f:
                traceback.print_exc(file=f)
            raise
    result.update(config=cfg,release=tag,engine=engine,peaks=peaks,files=files(W,d),
                  seconds=time.perf_counter()-start,device=C.torch.cuda.get_device_name())
    P.seal(d/"complete.json",result)
    match(j,W,d,cfg,engine,tag)
    print("DONE177",d,W.sha(d/"complete.json"),result["seconds"],peaks,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("plan","run","verify"))
    p.add_argument("--scan",type=int,choices=DEV)
    p.add_argument("--views",type=int,choices=(3,5,10))
    p.add_argument("--arm",choices=CHOICES,default="primary")
    for name in ("cold","parent","trio","attempt"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--device-gib",type=float,default=16.)
    p.add_argument("--host-gib",type=float,default=40.)
    a = p.parse_args()
    j = Path(os.environ["J"])
    W,P,tag = release(j)
    if a.operation=="plan":
        # Never import the CUDA runtime for this check.
        import r177_front as F
        need(F.I.roots()[1]==j and tuple(F.V.DEV)==DEV,"camera adapter")
        for n in DEV:
            for N in (3,5,10):
                q = [F.schedule(j/"out/views177",n,N,k) for k in STRATEGIES]
                print(n,N,q[0]["source"],[g["counts"]["closed"] for g in q],flush=True)
        print("PLAN177",tag["driver"],flush=True)
        return
    cfg = policy(a.scan,a.views,a.arm)
    if a.operation=="verify":
        x = child(j/"out/R177",a.attempt)
        engine = W.read(j,x/"complete.json")["engine"]
        q = match(j,W,x,cfg,engine,tag)
        print("VERIFIED177",a.scan,a.views,q["points"],q["proof"]["field_sha"])
        return
    need((a.cold is not None)==(a.views==3) and (a.parent is None)==cfg["fresh"] and
         (a.trio is not None)==(a.arm=="aux") and a.attempt is None,"reference selection")
    need(0<=a.device_gib<=32 and 0<=a.host_gib<=60,"cache budgets")
    import fcntl
    with child(j,j/"logs/r173.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempt(j,W,P,tag,cfg,a)


if __name__=="__main__":
    main()
