"""R178 primary expansion. Retain the 12 R177 development attempts in place.

audit --index /absolute/path/to/verified/dev/index.json --sha256 INDEX_SHA
approve --audit AUDIT_SHA --confirm-trios --confirm-cd-noise --reviewer NAME --reason TEXT
run --approval APPROVAL_SHA --scan 55 --views 3
verify --approval APPROVAL_SHA --attempt /absolute/attempt-... --complete-sha SHA

Require V, J, RUN178_SHA. Use R177_ROOT for separately installed R177 scripts.
plan and run additionally use the original RUN177_SHA and Pile environment.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).absolute()
BASE = "470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537"
PORT = "2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c"
PAIRS = "a450d31eef4f2e0e00baa43da036c925cf9d5f6fd68620775ac9c93e0c0405f1"
RESCORE = "1dc54605a6f30db08c073af24488924028a7afa2bf42a28a560a1de89cc3aed9"
DEV = (24, 37, 40, 106)
REST = (55, 63, 65, 69, 83, 97, 105, 110, 114, 118, 122)
COUNTS = (3,5,10)
IDS = [22,25,28,4,38,0,8,44,18,40]
OBS = {"measured","direct","propagated","d","valid","mass","mean"}


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def pin(s):
    need(isinstance(s,str) and re.fullmatch("[0-9a-f]{64}",s), "SHA256")
    return s


def safe(root,p):
    need(p.is_absolute() and root in p.parents and ".." not in p.parts and
         p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def unique(items):
    x = dict(items)
    need(len(x)==len(items),"duplicate key")
    return x


def encoded(x):
    return (json.dumps(x,sort_keys=True,ensure_ascii=True,allow_nan=False,indent=2)+"\n").encode()


def read(root,p,h=None):
    b = safe(root,p).read_bytes()
    need(h is None or hashlib.sha256(b).hexdigest()==pin(h),("changed",p))
    x = json.loads(b,object_pairs_hook=unique)
    encoded(x)   # reject nonfinite numbers, including overflow
    return x


def load(j,p,h):
    b = safe(j,p).read_bytes()
    need(hashlib.sha256(b).hexdigest()==h,("module",p))
    spec = importlib.util.spec_from_file_location(p.stem,p)
    m = importlib.util.module_from_spec(spec)
    exec(compile(b,str(p),"exec"),m.__dict__)
    return m


def policy(n,N):
    need(type(n) is int and n in DEV+REST and type(N) is int and N in COUNTS,"primary scope")
    return dict(scan=n,N=N,variant="primary",sources=N,strategy="information",steps=60*N,
                branch="sparse",third=False,optics="Pile",fresh=True,seed=601,size=[504,672],
                windows=[7,5],fraction=.70,fit=[48,24])


def context(j):
    v = Path(os.environ["V"])
    need(__debug__ and Path(os.environ["J"])==j and v.name=="VRLab" and
         v==v.resolve(strict=True) and j.parent==v and safe(v,j).is_dir(),"workspace")
    driver = sha(safe(j,HERE))
    need(driver==pin(os.environ["RUN178_SHA"]),"RUN178_SHA")
    root = Path(os.environ.get("R177_ROOT",HERE.parent))
    b = load(j,Path(os.environ.get("RUN177",root/"r177_run.py")),BASE)
    need(b.DEV==DEV and all(policy(n,N)==b.policy(n,N,"primary") for n in DEV for N in COUNTS),
         "changed primary policy")
    tag = dict(driver=BASE,modules=b.PINS,worker=b.WORKER,port=PORT)
    return SimpleNamespace(j=j,b=b,old=tag,new=dict(tag,driver=driver),driver=driver,
                           folder=safe(j,j/"out/R178/expand"))


def store(c,name,x):
    data = encoded(x)
    h = hashlib.sha256(data).hexdigest()
    p = safe(c.folder,c.folder/f"{name}-{h}.json")
    c.folder.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    need(p.read_bytes()==data,p)
    print(name.upper()+"178",h,p,flush=True)
    return h


def get(c,name,h):
    return read(c.folder,c.folder/f"{name}-{pin(h)}.json",h)


def ref(j,r):
    need(set(r)=={"file","sha256"},"reference")
    p = safe(j/"out",j/r["file"])
    return p,read(j,p,r["sha256"])


def trio(d,q,r1):
    reg = read(d,d/"regression.json")
    need(reg["cold"]==str(Path(r1["file"]).parent) and reg["cold_receipt"]==r1["sha256"]
         and set(reg["same_input"])==OBS and set(reg["identical_targets"])=={"mask","z","target"}
         and all(x is True for k in ("same_input","identical_targets") for x in reg[k].values()),
         ("same-input trio",d))
    p = q["proof"]["explicit_regression"]
    names = [f"source-{i}" for i in range(3)]+["translated"]
    need([x["view"] for x in p["views"]]==names and p["threshold"]==1.e-5 and
         all(x["points"]==q["points"] and x["pairs"]>0 and all(x[k] is True for k in
             ("contributors_equal","depth_equal","alpha_equal")) for x in p["views"]) and
         all(0<=p["max_"+k]==max(x[k+"_max"] for x in p["views"])<=1.e-5 for k in ("color","rgb")),
         ("SH3 audit",d))
    flags = {k:reg[k] for k in ("front","motion","cold_observations")}
    need(set(flags["cold_observations"])==OBS and set(flags["motion"])=={"z","delta"} and
         flags["front"] and all(type(x) is bool for v in flags.values() for x in v.values()),"cold report")
    return dict(independent_differences=[k+"."+key for k,v in flags.items() for key,x in v.items() if not x],
                same_input=True,max_rgb=p["max_rgb"],max_color=p["max_color"])


def calibration(c,p,spec):
    """Check the published 45 rows and their individual score/mesh identities."""
    noise = p.cold(c.j,spec)
    need(noise is not None,"R176 Pile repeated CD required")
    path,bench = ref(c.j,spec["summary"])
    scores,rows = ref(c.j,spec["scores"])
    root = path.parent
    cohort = root.parent.parent
    need(cohort.parent==c.j/"out/R176" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}",cohort.name)
         and root==cohort/"rescore/Pile" and path.name=="bench-summary.json" and scores==root/"scores.json",
         "R176 published tables")
    cp = safe(root,root/"complete.json")
    h = sha(cp)
    done = read(root,cp,h)
    plan = done["plan"]
    need(done["method"]=="Pile" and done["primary"] is True and done["geometry"]==bench["geometry"] and
         done["scores"]==str(scores) and done["scores_sha"]==spec["scores"]["sha256"] and
         done["benchmark_report"]==str(path) and done["benchmark_report_sha"]==spec["summary"]["sha256"]
         and plan["cohort"]==cohort.name and plan["driver"]==RESCORE and plan["benchmark"]==p.BENCH
         and plan["worker"]==c.old["worker"] and plan["unified"]==p.UNIFIED and plan["mode"]=="cold"
         and plan["seed"]==23 and plan["evaluator"]==p.EVALUATOR and plan["workers"]==2 and
         plan["identity_sha"]==sha(safe(cohort,cohort/"identity.json")) and
         plan["inputs"]==sha(safe(c.j,c.j/"pile/inputs176/sealed.json")),"cold provenance")
    sources = {x["job"]:x for x in done["sources"]}
    records = {x["job"]:x for x in bench["records"]}
    need(len(sources)==len(done["sources"])==45,"cold sources")
    cold = {}
    for row in rows:
        n,i = row["scan"],row["repeat"]
        key = f"scan{n}-r{i}"
        src,r = sources[key],records[key]
        sc = safe(root,root/"jobs"/key/"complete.json")
        rec = read(root,sc,src["score_sha"])
        req = rec["request"]
        rp = safe(cohort/"Pile/cold",Path(src["receipt"]))
        need(rp.name=="receipt.json" and rp.parent.name==key and rp.parent.parent.name=="products" and
             rp.parents[3]==cohort/"Pile/cold" and re.fullmatch(r"attempt-\d+-\d+",rp.parents[2].name),
             ("cold location",key))
        raw = read(cohort,rp,src["receipt_sha"])
        need(str(sc)==src["score_receipt"] and str(rp)==r["receipt"]==req["source"]["receipt"] and
             src["receipt_sha"]==req["source"]["receipt_sha"] and req["mode"]==raw["method"]=="Pile"
             and raw["mode"]=="cold" and req["scan"]==raw["scan"]==n and req["repeat"]==raw["repeat"]==i
             and raw["mesh_sha"]==src["mesh_sha"]==req["mesh_sha"]==row["mesh_sha"] and
             raw["initialization"]["worker"]==c.old["worker"] and req["versions"]==done["versions"]
             and req["rescore"]==plan and req["seed"]==23 and req["evaluator"]==p.EVALUATOR and
             req["program"]==p.UNIFIED and rec["result"]["score"]["chamfer_mm"]==row["cd_mm"],
             ("cold identity",key))
        if i==1:
            cold[str(n)] = dict(file=str(rp),sha256=src["receipt_sha"])
    return dict(complete=dict(file=str(cp),sha256=h),noise=noise,cd_mm=bench["geometry"]["cd_mm"],
                r1=cold,inputs=plan["inputs"],versions=done["versions"])


def approved_index(c,link):
    path,x = ref(c.j,link)
    need(x["schema"]=="r178.pairs.1" and x["verified"] is True and x["drivers"]["R177"]==BASE
         and x["r176"] is not None and len(x["runs"])==12 and
         {(r["scan"],r["N"]) for r in x["runs"]}=={(n,N) for n in DEV for N in COUNTS} and
         all(r["variant"]=="primary" and r["three"] and (r["N"]==3 or r["all"]) and
             r["readout"] is None for r in x["runs"]),"need the 12 development geometry rows only")
    for r in x["runs"]:
        model,_ = ref(c.j,r["model"])
        need(model.parent.parent==c.j/f'out/R177/scan{r["scan"]}-n{r["N"]}/primary'
             and model.name=="complete.json","original development path")
        for k in ("three","all"):
            if r[k]:
                ref(c.j,r[k])
    return x


def audit(c,index,h):
    j = c.j
    link = dict(file=str(safe(j/"out",index)),sha256=pin(h))
    x = approved_index(c,link)
    def module(key,name,digest):
        return load(j,Path(os.environ.get(key,HERE.with_name(name+".py"))),digest)
    p = module("PAIRS178","r178_pairs",PAIRS)
    r = module("READOUT178","r178_readout",p.READOUT)
    u = module("UNIFIED175","r175_unified",p.UNIFIED)
    labels = SimpleNamespace(SCANS=DEV+REST,SOURCES=IDS,TEST=p.VIEWS)
    rows,blocked = p.collect(j,x)
    need(not blocked,"missing controls")
    cal = calibration(c,p,x["r176"])
    seal = sha(safe(j,j/"out/views177/sealed.json"))
    out = []
    for row in sorted(x["runs"],key=lambda v:(v["scan"],v["N"])):
        n,N = row["scan"],row["N"]
        d = safe(j/"out/R177",j/row["model"]["file"]).parent
        m = r.model(j,d,row["model"]["sha256"],labels)
        need(m.q["release"]==c.old and m.cfg==policy(n,N) and m.q["parents"]=={} and
             m.g["seal"]==seal and m.g["folder"]==str(j/"out/views177"),"development identity")
        verify_scope(d,m.q)
        data = dict(scan=n,N=N,model=row["model"],engine=m.q["engine"],bytes=m.stamp["bytes"])
        for k in (("three",) if N==3 else ("three","all")):
            cp,rec = ref(j,row[k])
            req = rec["request"]
            need(req["versions"]==cal["versions"],"scoring version changed")
            safe(d,Path(req["mesh"]))
            result = u.verify_folder(cp.parent,rec,req)
            need(result["score"]["chamfer_mm"]==rows[n,f"P{N}.{k}"]["CD"] and
                 sha(safe(cp.parent,Path(rec["attempt"])/"complete.json"))==row[k]["sha256"],"score identity")
            data[k+"_mm"] = result["score"]["chamfer_mm"]
        if N==3:
            v = cal["cd_mm"][str(n)]
            delta = data["three_mm"]-v[0]
            data.update(trio(d,m.q,cal["r1"][str(n)]),cold_mm=v,minus_r1_mm=delta,
                        in_cold_range=min(v)<=data["three_mm"]<=max(v),
                        abs_over_delta=abs(delta)>cal["noise"]["delta_mm"])
        print("REVIEW178",json.dumps(data,sort_keys=True),flush=True)
        out.append(data)
    need(len({x["engine"] for x in out})==1,"mixed runtime")
    return dict(schema="r178.audit.1",index=link,driver=c.driver,base=BASE,engine=out[0]["engine"],
                calibration=cal,view_seal=seal,development=out)


def verify_scope(d,q):
    cfg = q["config"]
    n,N = cfg["scan"],cfg["N"]
    files = q["files"]
    required = {"charts.npz","movement.npz","evidence.npz","targets.npz","graph.json","manifest.json",
                "front177.json","front177-start.json","motion.json","observations.json","optics.json",
                "request.json","events.jsonl","Pile/median.npz","Pile/geometry.npz","Pile/angles.bin",
                "Pile/field.json","Pile/verification.json","Pile/surface.ply"}
    required |= {"regression.json","fixed.json"} if N==3 else {"Pile/surface_all.ply"}
    need(required<=set(files) and "failure.log" not in files,("incomplete",d,required-set(files)))
    info = read(d,d/"optics.json",files["optics.json"])
    obs = read(d,d/"observations.json",files["observations.json"])
    need(info["scan"]==n and info["label"]=="Pile" and info["source"]==obs["source"]==IDS[:N]
         and info["points"]==q["points"]==504*672*N and obs["branch"]=="sparse" and obs["third"] is False
         and [t["iteration"] for t in info["trace"]]==[0,1,4,8,16,24,32,40,48] and
         len(info["checks"])==3*N and all(t["invalid"]==t["error"]==0 for t in info["checks"]),
         "wrong field fit")
    stages = [json.loads(x)["stage"] for x in safe(d,d/"events.jsonl").read_bytes().splitlines()]
    phases = ["setup","weights","input","front","motion","measure_and_solve"]
    if N==3:
        phases.append("compatibility")
    phases += ["checkpoint","optics","appearance_mesh","verified","finish"]
    need([x for x in stages if x in phases]==phases and stages[-1]=="finish","stage sequence")


def reviewed(c,audit_sha):
    doc = get(c,"audit",audit_sha)
    need(doc["schema"]=="r178.audit.1" and doc["driver"]==c.driver and doc["base"]==BASE and
         len(doc["development"])==12 and pin(doc["engine"]),"audit release")
    x = approved_index(c,doc["index"])
    cal = doc["calibration"]
    need(cal["noise"]["input"]==x["r176"] and cal["inputs"]==sha(safe(c.j,c.j/"pile/inputs176/sealed.json"))
         and doc["view_seal"]==sha(safe(c.j,c.j/"out/views177/sealed.json")),"different inputs")
    for spec in (cal["complete"],x["r176"]["summary"],x["r176"]["scores"]):
        ref(c.j,spec)
    for k,row in zip(doc["development"],sorted(x["runs"],key=lambda r:(r["scan"],r["N"]))):
        need(all(k[key]==row[key] for key in ("scan","N","model")) and k["engine"]==doc["engine"]
             and (k["N"]!=3 or k["same_input"] is True),"development record")
    return doc


def signoff(c,audit_sha,reviewer,reason,trios,noise):
    need(trios is True and noise is True and reviewer.strip() and reason.strip(),
         "review the identical-input controls, independent drift and repeated CD before approval")
    doc = reviewed(c,audit_sha)
    return dict(schema="r178.approval.1",driver=c.driver,audit=audit_sha,index=doc["index"]["sha256"],
                reviewer=reviewer.strip(),reason=reason.strip(),confirmed_trios=True,confirmed_cd_noise=True)


def gate(c,h):
    x = get(c,"approval",h)
    need(x["schema"]=="r178.approval.1" and x["driver"]==c.driver and x["confirmed_trios"] is True
         and x["confirmed_cd_noise"] is True and x["reviewer"].strip() and x["reason"].strip(),
         "explicit review required")
    doc = reviewed(c,x["audit"])
    need(x["index"]==doc["index"]["sha256"],"approval mismatch")
    return doc,dict(schema="r178.expand.1",driver=c.driver,index=x["index"],approval=h,audit=x["audit"])


def product(c,d,q,doc,stamp):
    cfg = q["config"]
    n,N = cfg["scan"],cfg["N"]
    need(n in REST and cfg==policy(n,N) and d.parent==c.j/f"out/R178/scan{n}-n{N}/primary" and
         re.fullmatch(r"attempt-\d+",d.name) and q["parents"]=={} and q["release"]==c.new and
         q["engine"]==doc["engine"],"expanded model identity")
    man = read(d,d/"manifest.json")
    need(man["config"]==cfg and man["release"]==c.new and man["root"]==str(d)
         and man["gate"]==stamp and man["args"]["approval"]==stamp["approval"],"approval provenance")
    verify_scope(d,q)
    if N==3:
        triple = doc["calibration"]["r1"][str(n)]
        need(man["args"]["cold"]==str(Path(triple["file"]).parent),"cold reference")
        trio(d,q,triple)
    g = read(d,d/"graph.json")
    req = read(d,d/"request.json")
    proof = read(d,d/"Pile/verification.json")
    field = read(d,d/"Pile/field.json")
    files = q["files"]
    need(g["seal"]==doc["view_seal"] and g["scan"]==n and g["N"]==N and g["source"]==IDS[:N] and
         g["third"] is None and g["strategy"]=="information" and all(req[k]==q[k] for k in
         ("config","release","engine","parents","front")) and field["request"]==req,"request")
    need(q["motion"]==read(d,d/"motion.json") and q["motion"]["steps"]==60*N and q["proof"]==proof
         and field["count"]==q["points"] and field["degree"]==3 and field["camera_ids"]==IDS[:N]
         and proof["fit"]["steps"]==24 and proof["fit"]["cameras"]==IDS[:N] and
         0<=proof["angular"]["bound"]<=1.e-5 and
         proof["field_sha"]==proof["mesh"]["field"]==files["Pile/field.json"],"field")
    for name in ("three","all"):
        mesh = proof["mesh"][name]
        key = "Pile/surface_all.ply" if N>3 and name=="all" else "Pile/surface.ply"
        need(mesh["sha"]==files[key] and mesh["path"]==str(d/key) and mesh["faces"]>0
             and mesh["vertices"]>0,"mesh")


def verify(j,d,complete_sha,approval_sha):
    """CPU only. Pin both the attempt and the independent review supplied by the caller."""
    c = context(j)
    doc,stamp = gate(c,approval_sha)
    safe(j/"out/R178",d)
    q = read(d,d/"complete.json",pin(complete_sha))
    product(c,d,q,doc,stamp)
    need(q["files"]==c.b.files(SimpleNamespace(sha=sha),d) and
         sha(d/"complete.json")==complete_sha,"changed product")
    return q


def release(c):
    need(os.environ["RUN177_SHA"]==BASE,"RUN177_SHA")
    W,P,tag = c.b.release(c.j)
    need(tag==c.old,"parent modules")
    return W,P


def plan(c):
    release(c)
    # As in r177_run.plan, inspect schedules without the CUDA runtime. The SH
    # implementation imports the engine mounted later by P.runtime().
    import r177_front as F
    need(Path(F.__file__)==c.b.ROOT/"r177_front.py" and F.I.roots()[1]==c.j and
         tuple(F.V.DEV)==DEV and tuple(F.V.SCANS)==DEV+REST and list(F.ORDER)==IDS,"camera allocation")
    for n in REST:
        for N in COUNTS:
            g = F.schedule(c.j/"out/views177",n,N,"information")
            need(g["source"]==IDS[:N] and g["third"] is None,"diagnostic leakage")
            print(n,N,g["source"],g["counts"]["closed"],policy(n,N)["steps"])
    print("PLAN178",c.driver,"reuse",len(DEV)*3,"new",len(REST)*3,flush=True)


def run(c,a):
    import fcntl
    j = c.j
    need(a.scan in REST and a.views in COUNTS and 0<=a.device_gib<=32 and 0<=a.host_gib<=60,"scope")
    cfg = policy(a.scan,a.views)
    with safe(j,j/"logs/r173.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        doc,stamp = gate(c,a.approval)
        root = safe(j,j/f"out/R178/scan{a.scan}-n{a.views}/primary")
        prior = list(root.glob("attempt-*/complete.json"))
        need(len(prior)<=1,"ambiguous completed attempts")
        if prior:
            cp = safe(root,prior[0])
            h = sha(cp)
            verify(j,cp.parent,h,a.approval)
            print("REUSED178",cp.parent,h,flush=True)
            return
        W,P = release(c)
        a.cold = None
        if a.views==3:
            rp,raw = ref(j,doc["calibration"]["r1"][str(a.scan)])
            need(raw["scan"]==a.scan and raw["repeat"]==1 and raw["method"]=="Pile" and
                 raw["mode"]=="cold","first independent run")
            a.cold = safe(j/"out/R176",rp.parent)
        a.trio = a.parent = a.attempt = None
        a.arm = "primary"
        need((a.cold is not None)==(a.views==3) and cfg["fresh"],"reference selection")
        attempt(c,W,P,root,cfg,a,doc,stamp)


def attempt(c,W,P,root,cfg,a,doc,stamp):
    # Original r177_run.attempt lifecycle, separate namespace and review provenance.
    j,tag = c.j,c.new
    need(shutil.disk_usage(j).free>12*(1<<30),"available capacity")
    d = safe(root,root/f"attempt-{time.time_ns()}")
    d.mkdir(parents=True,exist_ok=False)
    P.seal(d/"manifest.json",dict(config=cfg,release=tag,root=str(d),gate=stamp,
                                  args={k:str(v) for k,v in vars(a).items()}))
    print("ATTEMPT",d,flush=True)
    start = time.perf_counter()
    with (d/"events.jsonl").open("x") as log:
        try:
            C,engine = P.runtime(j)
            need(engine==doc["engine"],"different Pile runtime")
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
                result = c.b.compute(C,W,tag,engine,d,cfg,a,event)
            event("finish")
        except BaseException:
            with (d/"failure.log").open("x") as f:
                traceback.print_exc(file=f)
            raise
    result.update(config=cfg,release=tag,engine=engine,peaks=peaks,files=c.b.files(W,d),
                  seconds=time.perf_counter()-start,device=C.torch.cuda.get_device_name())
    product(c,d,result,doc,stamp)
    P.seal(d/"complete.json",result)
    h = W.sha(d/"complete.json")
    verify(j,d,h,a.approval)
    print("DONE178",d,h,result["seconds"],peaks,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ops = p.add_subparsers(required=True,dest="operation")
    ops.add_parser("plan")
    audit_cmd = ops.add_parser("audit")
    audit_cmd.add_argument("--index",required=True,type=Path)
    audit_cmd.add_argument("--sha256",required=True)
    approve = ops.add_parser("approve")
    approve.add_argument("--audit",required=True)
    approve.add_argument("--reviewer",required=True)
    approve.add_argument("--reason",required=True)
    approve.add_argument("--confirm-trios",action="store_true",required=True)
    approve.add_argument("--confirm-cd-noise",action="store_true",required=True)
    runner = ops.add_parser("run")
    runner.add_argument("--scan",type=int,choices=REST,required=True)
    runner.add_argument("--views",type=int,choices=COUNTS,required=True)
    runner.add_argument("--device-gib",type=float,default=16.)
    runner.add_argument("--host-gib",type=float,default=40.)
    check = ops.add_parser("verify")
    check.add_argument("--attempt",type=Path,required=True)
    check.add_argument("--complete-sha",required=True)
    for cmd in (runner,check):
        cmd.add_argument("--approval",required=True)
    a = p.parse_args()
    j = Path(os.environ["J"])
    if a.operation=="verify":
        verify(j,a.attempt,a.complete_sha,a.approval)
        print("VERIFIED178",a.attempt,a.complete_sha)
        return
    c = context(j)
    if a.operation=="audit":
        doc = audit(c,a.index,a.sha256)
        noise = doc["calibration"]["noise"]
        print("NOISE178",json.dumps({k:noise[k] for k in ("r_mm","delta_mm","issues","interrupted")}))
        store(c,"audit",doc)
    elif a.operation=="approve":
        store(c,"approval",signoff(c,a.audit,a.reviewer,a.reason,a.confirm_trios,a.confirm_cd_noise))
    elif a.operation=="plan":
        plan(c)
    else:
        run(c,a)


if __name__=="__main__":
    main()
