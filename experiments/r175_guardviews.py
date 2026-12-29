"""R175 guarded D2 only. Audit all 15 fields before any held-view prediction.

Use A800 J with the unmodified DPP build and original R175 readout environment.
  audit --audit /.../guardreport/NS/manifest.json --audit-sha H
  run ... --build /.../viewbuild/attempt-NS --build-sha H [--scans 24 37]
  verify ... --build ... --build-sha H [--report MANIFEST --report-sha H]
Inputs are read-only. All code is loaded in the main job. No scoring, training,
checkpoint loading, fallback to D0, or GPU access in audit/verify.
"""
import argparse
import ast
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import FunctionType, ModuleType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
MAIN = "r173-2915348"
JOBS = ("r174-2918555-g0","r174-2918555-g1")
PARTS = {JOBS[0]:[24,63,65,69,97,106,114,122],JOBS[1]:[37,40,55,83,105,110,118]}
LABEL = "R175-guarded-D2"
ORDER = sorted(sum(PARTS.values(),[]))
VIEWS = "11082bc0408592a001d82401a626682a8cdb7f6213843f4a96375877f6161990"
BUILD = "25f287044c30b1836c52846eeeb6037eae874424f3ff4ba02f8738762c761eff"
ROUND = "a79d38abcbe2059df915e24484d035c432520b4874be2b49d78dd5270a5a1315"
REPORT = "111ff6e44446c04c6d5961a4c72f61e3328b4de03816450e9f18fdc598a7b4cb"
GUARDED = "f66ca905fe3b05bf1a9284d93722811b5fb9c97f7171161a4ce4d020b09d51ba"
BENCH = "04a358ff3d604de0cf9099b92d0db935fc11a6c9dfb0f80c386cf161469ca957"
WORKER = "fed9013973f64d7ce5847b0e0c88fbf047a200140058c0c1611e41a856e0207a"
SCHEMA = "r175.guardviews.1"


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def pin(h):
    need(type(h) is str and re.fullmatch("[0-9a-f]{64}",h),"expected SHA256")
    return h


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def raw(j,p,h):
    code = safe(j,p).read_bytes()
    need(hashlib.sha256(code).hexdigest()==pin(h),("code identity",p))
    return code


def load(j,p,h):
    m = ModuleType(p.stem)
    m.__file__ = str(p)
    exec(compile(raw(j,p,h),str(p),"exec"),vars(m))
    return m


def bind(f,**changes):
    # A private function globals table, never a modification to a published module.
    new = FunctionType(f.__code__,dict(f.__globals__,**changes),f.__name__,f.__defaults__,f.__closure__)
    new.__kwdefaults__ = f.__kwdefaults__
    return new


def setup():
    v,j = (Path(os.environ[k]) for k in ("V","J"))
    need(__debug__ and v.name=="VRLab" and v.is_absolute() and v.resolve(strict=True)==v
         and j.name==MAIN and j.parent==v and safe(v,j).is_dir() and safe(j,HERE).is_file()
         and ((sys.platform=="linux" and v.parts[:3]==("/","XYAIFS00","HOME")) or
              (os.name=="nt" and v.drive.upper()=="D:" and
               ("reports","round175","guardviews") in list(zip(v.parts,v.parts[1:],v.parts[2:])))),
         "use the main A800 job")
    for name,h in (("VIEWS175_SHA",VIEWS),("ULP175_SHA",ROUND),("VIEWBUILD175_SHA",BUILD),
                   ("GUARDREPORT_SHA",REPORT),("GUARDED175_SHA",GUARDED)):
        need(os.environ.get(name,h)==h,name)
    own = pin(os.environ["GUARDVIEWS175_SHA"])
    directory = Path(os.environ["V175"])
    view = directory/"r175_views.py"
    rnd = Path(os.environ.get("ULP175",directory/"r175_roundoff.py"))
    report = Path(os.environ["GUARDREPORT175"])
    driver = Path(os.environ["GUARDED175"])
    codes = {HERE:own,view:VIEWS,directory/"r175_viewbuild.py":BUILD,
             rnd:ROUND,report:REPORT,driver:GUARDED}
    for p,h in codes.items():
        raw(j,p,h)
    R = load(j,view,VIEWS)
    U = load(j,rnd,ROUND)
    G = load(j,report,REPORT)
    B = R.builder()
    need(B.roots()[0]==j and U.PIN==VIEWS and R.BUILD==BUILD and G.GUARDED==GUARDED and
         G.LABEL==LABEL and G.JOBS==JOBS and G.ORDER==list(R.ORDER)==ORDER and G.D0==MAIN
         and B.OREAD==G.OFFICIAL,"driver family")
    for var,h in (("OREAD",B.OREAD),("HELD178",B.HELD),("SCORE173",G.SCORE)):
        path = Path(os.environ[var])
        raw(j,path,h)
        codes[path] = h
    s = load(j,Path(os.environ["SCORE173"]),G.SCORE)
    for var,h in (("Q",s.QUEUE),("GT173",s.TRUTH)):
        path = Path(os.environ[var])
        raw(j,path,h)
        codes[path] = h
    for k in ("DP","R175_VIEW_SRC"):
        safe(j,Path(os.environ[k]))
    # Only the local loader's driver path is redirected. G.collect, deployment
    # checks and both immutable worker command lines keep the old DRIVER path.
    boot = bind(G.bootstrap,DRIVER=driver.relative_to(j))
    group = bind(G.group_context,bootstrap=boot)
    return NS(j=j,v=v,src=B.roots()[1],B=B,R=R,U=U,G=G,group=group,codes=codes,own=own,
              dest=safe(j,j/"out/R175/guardviews"))


def audit_files(c,args):
    B,G,p = c.B,c.G,args.audit
    valid = {c.v/k/"out/R175/guardreport" for k in JOBS}
    need(p.name=="manifest.json" and p.parent.name.isdecimal() and p.parent.parent in valid
         and safe(c.v,p).is_file(),"strict guardreport manifest location")
    hashes = G.parse(B.checked(p,pin(args.audit_sha)))
    need(set(hashes)=={"brief.txt","scenes.csv","summary.json"},"guardreport inventory")
    files = {k:B.checked(safe(p.parent,p.parent/k),pin(h)) for k,h in hashes.items()}
    report = G.parse(files["summary.json"])
    need(report["schema"]=="r175.guardreport.1" and report["program"]==REPORT and
         report["driver"]==GUARDED and report["mode"]=="strict" and report["complete"] is True
         and report["issues"]==[] and set(report["jobs"])==set(JOBS),"strict report required")
    return report,hashes


def gate(r):
    a = r["counts"]
    need(a["exports"]==15 and a["scores"]==dict(author=15,fixed23=15) and
         a["field_nonfinite"]==a["step_nonfinite"]==[] and a["field_bad"]==0 and
         a["field_rows"]>0 and a["steps"]==150000 and a["empty"]==a["skips"] and
         [x["scan"] for x in r["rows"]]==ORDER,"need 15 finite fields, 150000 steps and 30 scores")
    need(set(r["stats"])=={"author","fixed23"} and all(z["n"]==15 for z in r["stats"].values()),
         "score summary")
    for row in r["rows"]:
        n = row["scan"]
        t = row["trace"]
        need(n in PARTS[row["job"]] and r["jobs"][row["job"]]["scans"]==PARTS[row["job"]]
             and row["status"]=="complete" and row["issues"]==[] and
             row["terminal_field_finite"] is row["monitor_finite"] is t["finite"] is True and
             t["bad_steps"]==0 and t["first"] is None and t["steps"]==10000 and
             t["skips"]==t["empty"]==len(t["skip_steps"]) and
             row["field"]["bad"]==row["mesh"]["bad"]==0 and row["field"]["vertices"]>0
             and not row["field"]["columns"] and set(row["scores"])=={"author","fixed23"},
             ("not eligible",n))
        for name,seed in (("author",None),("fixed23",23)):
            rec = row["scores"][name]
            need(rec["mesh_sha"]==row["mesh"]["sha256"] and rec["protocol"]==name and
                 rec["seed"]==seed and pin(rec["receipt"]),("different attempt or protocol",n))
    need(a["field_rows"]==sum(x["field"]["vertices"] for x in r["rows"]) and
         a["skips"]==sum(x["trace"]["skips"] for x in r["rows"]),"guarded counters")


def reviewed(c,args):
    G,B = c.G,c.B
    r,hashes = audit_files(c,args)
    gate(r)
    h = pin(r["jobs"][JOBS[1]]["approval"]["reviewed_sha"])
    need(args.reviewed_sha is None or h==args.reviewed_sha,"review pin")
    # An optional D0 section is revalidated only at the original, fixed audit.
    # No D0 model, measurement or table is ever passed to the field reader.
    d0 = r.get("d0")
    opts = NS(strict=True,reviewed_sha=h,d0_manifest=None,d0_sha=None)
    if d0 is not None:
        opts.d0_manifest = safe(c.j,c.j/G.AUDIT/"manifest.json")
        need(d0["manifest"]==str(opts.d0_manifest),"unexpected D0 origin")
        opts.d0_sha = pin(d0["sha256"])
    groups = {k:c.group(c.v,c.j,k) for k in JOBS}
    actual = G.collect(list(groups.values()),opts)
    need(actual["complete"] and not actual["issues"],("guarded audit rejected",actual["issues"]))
    gate(actual)
    need(B.canonical(actual)==B.canonical(r),"strict report changed")
    stamp = dict(label=LABEL,program=c.own,views=VIEWS,roundoff=ROUND,build_helper=BUILD,
                 driver=GUARDED,guardreport=REPORT,manifest=str(args.audit),audit=args.audit_sha,
                 summary=hashes["summary.json"],reviewed=h,plan=groups[JOBS[0]].stamp)
    need(groups[JOBS[1]].stamp==stamp["plan"],"mixed D2 plans")
    return NS(groups=groups,stamp=stamp,report=r,rows={x["scan"]:x for x in r["rows"]})


def device_anchor(c):
    p = safe(c.j,c.j/"out/R176/main/identity.json")
    data = p.read_bytes()
    h = c.B.sha(data)
    need(os.environ.get("R176_IDENTITY_SHA",h)==h,"A800 benchmark identity")
    rec = c.G.parse(data)
    gpu = rec["gpu"]
    need(rec["ids"]["benchmark"]==BENCH and rec["ids"]["worker"]==WORKER and
         "A800" in gpu["model"] and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}",gpu["uuid"]),
         "original A800 identity")
    return dict(benchmark_identity=h,gpu=gpu)


def require_a800(anchor):
    need(sys.platform=="linux","no local GPU")
    cmd = ["nvidia-smi","--query-gpu=uuid,name,driver_version,memory.total","--format=csv,noheader,nounits"]
    lines = subprocess.check_output(cmd,text=True,timeout=10).strip().splitlines()
    rows = list(csv.reader(lines,skipinitialspace=True))
    need(len(rows)==1 and len(rows[0])==4 and
         dict(zip(("uuid","model","driver","total_MiB"),rows[0]))==anchor["gpu"],
         "not the single original A800")


def active(c,args):
    B = c.B
    o = B.load(c.j,Path(os.environ["OREAD"]),B.OREAD,"guard_oread")
    H = B.load(c.j,Path(os.environ["HELD178"]),B.HELD,"guard_held")
    H.cv2.setNumThreads(1)
    H.cv2.ocl.setUseOpenCL(False)
    need(list(o.ORDER)==ORDER,"official scene identities")
    for k,h in o.PINS.items():
        need(B.file_sha(safe(c.src,c.src/k))==h,("author source changed",k))
    prepared = B.prepare(c.j,c.src)
    record = root = binary = None
    if args.build:
        record,root,binary = B.verify(c.j,args.build,args.build_sha)
        need(prepared==record["request"] and "A800" in record["runtime"]["device"],
             "calibrated A800 evaluation build")
    return NS(o=o,H=H,anchor=device_anchor(c),record=record,root=root,binary=binary)


def field(c,review,x,row):
    n = row["scan"]
    B,o = c.B,x.o
    ctx = review.groups[row["job"]]
    a = ctx.a
    need(ctx.j==c.v/row["job"] and n in ctx.scans and n in PARTS[row["job"]]
         and ctx.plan["commit"]==o.COMMIT and review.rows[n]==row,"guarded source")
    parent = safe(ctx.j,ctx.root/f"scan{n}")
    wd = safe(parent,Path(row["attempt"]))
    need(wd.parent==parent and re.fullmatch(r"attempt-\d+",wd.name),"guarded attempt")
    model = safe(wd,wd/"model")
    live = a.validate(n)
    need(live["attempt"]==str(wd) and live["trace"]==row["trace"] and live["field"]==row["field"]
         and live["mesh"]==row["mesh"] and live["source"]==row["input"] and live["mode"]=="D2" and
         live["label"]==LABEL and live["guarded"] is True and live["status"]=="exported_unscored" and
         B.file_sha(safe(parent,parent/"complete.json"))==row["receipt"],"guarded export changed")
    trained = c.G.parse(B.checked(safe(wd,wd/"trained.json"),ctx.files[str(wd/"trained.json")]))
    cfg = B.checked(safe(model,model/"cfg_args"),trained["hashes"]["cfg_args"])
    node = ast.parse(cfg,mode="eval").body
    need(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="Namespace"
         and not node.args and all(p.arg for p in node.keywords),"model settings")
    params = {p.arg:ast.literal_eval(p.value) for p in node.keywords}
    need(len(params)==len(node.keywords) and params["white_background"] is False
         and params["sh_degree"]==2,"require unmodified SH2 on black")
    # D2 has exact 10,000-row monitor evidence and stage receipts in place of
    # the D0 batch console postfix. Preserve all independent field inspections.
    train = o.field_artifacts(ctx.j,ctx.dp,n,model,dict(initial_points=None,last=None))
    ply = train["field"]
    main_hash,initial = o.scene_inputs(c.j,n)
    need(main_hash==row["input"]==train["input"]==o.DATA[n][0] and
         initial==trained["hashes"]["input.ply"]==train["initial"]["sha256"] and
         train["cameras_sha256"]==trained["hashes"]["cameras.json"] and
         train["configuration"]["sha256"]==trained["hashes"]["cfg_args"] and
         ply["path"]==str(safe(model,model/a.FIELD)) and ply["vertices"]>0 and
         all(ply[k]==row["field"][k] for k in ("path","vertices","bad","columns","sha256"))
         and ply["bad"]==0 and ply["columns"]=={},"training or SH2 identity")
    return dict(label=LABEL,guarded=True,guard=review.stamp,device=x.anchor,
                audit_row=B.sig(row),training_job=row["job"],attempt=str(wd),receipt=row["receipt"],
                events=row["trace"]["events_sha256"],skips=row["trace"]["skips"],
                score_receipts={k:v["receipt"] for k,v in row["scores"].items()},
                source=main_hash,config=train["configuration"]["sha256"],input_ply=initial,
                cameras=train["cameras_sha256"],field=ply["sha256"],bad=ply["bad"],bad_columns=ply["columns"],
                vertices=ply["vertices"],cloud=ply["path"],train=live["train"]["command"])


def ready(c,audit,x,bank):
    # Validate the entire cohort including held calibration before starting CUDA.
    result = {}
    for n in ORDER:
        model = field(c,audit,x,audit.rows[n])
        pose = c.R.pose(x.H,bank,n)
        ctx = audit.groups[audit.rows[n]["job"]]
        camera = safe(ctx.j,ctx.j/f"data/small_overlap/scan{n}/cameras.npz")
        need(c.B.file_sha(camera)==pose["camera"],("different training/held calibration",n))
        result[n] = dict(model=model,pose=pose)
    return result


def readouts(c,args,audit,x,bank,target,expected,event):
    B,R,H = c.B,c.R,x.H
    gpu = []
    def start():
        if not gpu:
            require_a800(x.anchor)
            A,detail = B.runtime(c.j,x.root,x.binary)
            need(detail==x.record["runtime"],"not the original DPP runtime")
            require_a800(x.anchor)
            event("runtime",dict(device=x.anchor,meta=detail))
            gpu.append(A)
        return gpu[0]

    def model(B0,j0,src,o,row):
        need(B0 is B and j0==c.j and src==c.src and o is x.o,"different reader")
        f = field(c,audit,x,row)
        need(f==expected[row["scan"]]["model"],"field changed after eligibility")
        return f

    # Keep the original request, scene, rendering, temporal ordering, independent
    # checkpoint and aggregate logic. Only the field provenance and ULP validator
    # differ from the original r175_views.scene call.
    stream = bind(R.stream,validate=c.U.validator(R.validate))
    scene = bind(R.scene,field=model,stream=stream)
    rows = []
    for n in ORDER:
        if args.operation=="audit":
            r = dict(scan=n,state="eligible",**expected[n])
        else:
            write = args.operation=="run" and n in args.scans
            r = scene(B,c.j,H,x.o,bank,target,c.src,audit.rows[n],c.dest,
                      x.record,args.build_sha,write,event,start)
            need(r["model"]==expected[n]["model"] and r["state"] in ("not_scored","incomplete","complete")
                 and (not write or r["state"]=="complete"),("unavailable D2 field",n))
            if r["state"]=="complete":
                path = safe(c.dest,Path(r["path"]))
                request = c.G.parse(safe(path.parent,path.parent/"request.json").read_bytes())
                need(request["pose"]==expected[n]["pose"] and request["model"]==r["model"] and
                     path==c.dest/f"scan{n}"/B.sig(request)/"complete.json" and
                     request["program"]==VIEWS and request["build"]==args.build_sha and
                     request["verified"]==target and request["views"]==list(H.TEST) and
                     request["scan"]==n and B.file_sha(path)==r["sha256"],"result provenance")
        rows.append(r)
        event("scene",dict(scan=n,job=audit.rows[n]["job"],state=r["state"],sha=r.get("sha256")))
        print("GUARDVIEW175",n,r["state"],flush=True)
    if gpu:
        require_a800(x.anchor)
    return rows


def compare(c,p,h,rows,summary,key):
    B = c.B
    need(p.name=="manifest.json" and safe(c.dest,p).parent.parent==c.dest/"reports" and
         p.parent.name.isdecimal(),"previous D2 manifest")
    files = c.G.parse(B.checked(p,h))
    need(set(files)=={"report.json","scenes.csv"},"report inventory")
    old = c.G.parse(B.checked(safe(p.parent,p.parent/"report.json"),pin(files["report.json"])))
    table = B.checked(safe(p.parent,p.parent/"scenes.csv"),pin(files["scenes.csv"]))
    need(old["identity"]==key and old["summary"]==summary and old["rows"]==rows and
         old["operation"] in ("run","verify") and summary["complete15"] is True and
         table==scene_table(c,rows),"D2 aggregate changed")


def scene_table(c,rows):
    table = [dict(label=LABEL,scan=r["scan"],state=r["state"],training_job=r["model"]["training_job"],
                  field=r["model"]["field"],vertices=r["model"]["vertices"],skips=r["model"]["skips"],
                  guarded_receipt=r["model"]["receipt"],views_receipt=r.get("sha256"),
                  **{k+"_"+v:r.get("mean_camera",{}).get(k+"_"+v)
                     for k in c.R.PARTS for v in c.R.KEYS}) for r in rows]
    return c.R.csv_bytes(table)


def execute(c,args,event):
    B,G = c.B,c.G
    audit = reviewed(c,args)
    event("strict",audit.stamp)
    x = active(c,args)
    bank,target = c.R.targets(B,x.H)
    expected = ready(c,audit,x,bank)
    event("eligible",dict(label=LABEL,all15=True,held=target,anchor=x.anchor))
    print("ELIGIBLE175",LABEL,"15 fields 150000 steps 30 geometry scores",flush=True)
    rows = readouts(c,args,audit,x,bank,target,expected,event)
    summary = c.R.totals(rows)
    # All science inputs remain owned by the original jobs. Audit their sealed
    # evidence again before publishing the top-level result.
    need(reviewed(c,args).report==audit.report,"guarded evidence changed during readout")
    for p,h in c.codes.items():
        raw(c.j,p,h)
    need(device_anchor(c)==x.anchor and B.file_sha(safe(bank.d,bank.d/"verified.json"))==target,
         "device or held verification changed")
    bank.check_sources()
    if args.build:
        need(B.verify(c.j,args.build,args.build_sha)[0]==x.record,"build changed")
    for r in rows:
        if r["state"]=="complete":
            p = safe(c.dest,Path(r["path"]))
            done = G.parse(B.checked(p,r["sha256"]))
            need(done["scan"]==r["scan"] and done["field"]==r["model"]["field"] and
                 set(done["files"])=={"request.json","summary.json","metrics.csv",
                                     *(f"cam-{v:02d}.json" for v in x.H.TEST)},"view inventory")
            for k,h in done["files"].items():
                B.checked(safe(p.parent,p.parent/k),h)
    key = dict(schema=SCHEMA,label=LABEL,guard=audit.stamp,held=target,build=args.build_sha,
               anchor=x.anchor,history=B.PIN,training="V100 two job D2",evaluation="same A800 DPP")
    if args.report:
        compare(c,args.report,args.report_sha,rows,summary,key)
    report = dict(identity=key,operation=args.operation,requested=args.scans,rows=rows,summary=summary,
                  verified_manifest=str(args.report) if args.report else None,verified_sha=args.report_sha)
    d = safe(c.dest,c.dest/f"reports/{time.time_ns()}")
    d.mkdir(parents=True,exist_ok=False)
    hashes = {"report.json":B.save(d/"report.json",report),
              "scenes.csv":B.publish(d/"scenes.csv",scene_table(c,rows))}
    h = B.save(d/"manifest.json",hashes)
    event("report",dict(path=str(d),sha=h,complete15=summary["complete15"]))
    print("GUARDVIEWS175",d/"manifest.json",h,summary["evaluable_count"],"/15",flush=True)
    need(args.operation!="verify" or summary["complete15"],"verification requires 375 held cameras")
    return report


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("audit","run","verify"))
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--audit-sha",required=True,type=pin)
    p.add_argument("--reviewed-sha",type=pin)
    p.add_argument("--build",type=Path)
    p.add_argument("--build-sha",type=pin)
    p.add_argument("--scans",nargs="+",type=int,choices=ORDER)
    p.add_argument("--report",type=Path)
    p.add_argument("--report-sha",type=pin)
    a = p.parse_args(argv)
    need(bool(a.build)==bool(a.build_sha) and (a.operation=="audit" or a.build),"DPP build and pin")
    need(bool(a.report)==bool(a.report_sha) and (not a.report or a.operation=="verify"),"previous report")
    need(not a.scans or (a.operation=="run" and len(set(a.scans))==len(a.scans)),"run selection")
    a.scans = a.scans or list(ORDER)
    return a


def main(argv=None):
    args = parse(argv)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    c = setup()
    with c.B.operation(c.j,"guardviews175",args,args.operation=="run") as event:
        execute(c,args,event)


if __name__=="__main__":
    main()
