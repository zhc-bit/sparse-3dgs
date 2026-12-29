"""R175 post-freeze appearance. Only unmodified, all-finite, audited official SH2 fields.

python -Bu r175_views.py audit --audit "$AUDIT" --audit-sha "$AUDIT_SHA"
python -Bu r175_views.py run --audit "$AUDIT" --audit-sha "$AUDIT_SHA" \
    --build "$DPP" --build-sha "$DPP_SHA" [--scans 24 37]
Use verify in place of run to recheck the stored cameras and aggregate, without CUDA.
Set V, J, DP, VIEWBUILD175_SHA, VIEWS175_SHA, OREAD, HELD178 and R175_VIEW_SRC.
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys
import time
import traceback

THIS = Path(__file__).absolute()
BUILD = "25f287044c30b1836c52846eeeb6037eae874424f3ff4ba02f8738762c761eff"
KEYS = ("psnr","ssim","L5","L20","L200","hit1","hit5","miss_rate","mean_alpha")
PARTS = ("whole","fg")
ORDER = (24,37,40,55,63,65,69,83,97,105,106,110,114,118,122)
TRAIN = (22,25,28)


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def builder():
    j = Path(os.environ["J"])
    p = THIS.with_name("r175_viewbuild.py")
    need(__debug__ and j in p.parents and p.resolve()==p and THIS.resolve()==THIS and
         hashlib.sha256(THIS.read_bytes()).hexdigest()==os.environ["VIEWS175_SHA"],"script deployment")
    code = p.read_bytes()
    need(hashlib.sha256(code).hexdigest()==os.environ["VIEWBUILD175_SHA"]==BUILD,"build helper")
    spec = importlib.util.spec_from_file_location("r175_viewbuild",p)
    obj = importlib.util.module_from_spec(spec)
    exec(compile(code,str(p),"exec"),obj.__dict__)
    return obj


def audit(B,j,src,o,d,pin):
    base = B.safe(j,j/"out/R175/official-audit")
    need(B.safe(base,d).parent==base and d.name.isdecimal(),"use a timestamped OREAD audit")
    files = json.loads(B.checked(B.safe(d,d/"manifest.json"),pin))
    need(set(files)=={f"scan{n}.json" for n in ORDER}|{"report.json","brief.txt","scenes.csv"},
         "audit inventory")
    raw = {k:B.checked(B.safe(d,d/k),v) for k,v in files.items()}
    report = json.loads(raw["report.json"])
    facts = report["source"]
    need(report["program"]==B.OREAD and report["root"]==str(src)
         and not facts["errors"] and facts["scripts"]==o.PINS and facts["commit_reference"]==o.COMMIT
         and list(o.ORDER)==list(ORDER),"audit source")
    for k,h in o.PINS.items():
        need(B.file_sha(B.safe(src,src/k))==h,("modified official source",k))
    rows = {n:json.loads(raw[f"scan{n}.json"]) for n in ORDER}
    need(all(n==r["scan"] for n,r in rows.items()),"audit scan identity")
    rebuilt = o.summary(list(rows.values()),facts,report["log_index"],report["batch_rc"])
    need(report["summary"]==json.loads(B.canonical(rebuilt)),"audit summary")
    return rows,files


def field(B,j,src,o,row):
    """Recheck the immutable training output and all source inputs, independent of mesh success."""
    n = row["scan"]
    path = B.safe(src,src/o.model_name(n))
    train = row["training"]
    cmd = row["commands"]["train"]
    need(row["status"]["train"]=="complete" and row["model"]==str(path)
         and len(cmd)==1 and cmd[0]["match"] and row["progress"]["saved_10000"]
         and row["progress"]["bar"]==10000 and row["progress"]["training_end"],"author training closure")
    current = o.field_artifacts(j,src,n,path,row["progress"])
    need(current==train and current["input"]==o.DATA[n][0],"model, initial points, cameras or input drift")
    cfg = ast.parse(B.checked(B.safe(path,path/"cfg_args"),train["configuration"]["sha256"]),mode="eval")
    params = {a.arg:ast.literal_eval(a.value) for a in cfg.body.keywords}
    need(params["white_background"] is False and params["sh_degree"]==2,"unexpected appearance")
    cloud = train["field"]
    need(0<=cloud["bad"]<=cloud["vertices"] and cloud["vertices"]>0
         and bool(cloud["bad"])==bool(cloud["columns"]),"field audit counts")
    return dict(source=train["input"],config=train["configuration"]["sha256"],
                input_ply=train["initial"]["sha256"],cameras=train["cameras_sha256"],
                field=cloud["sha256"],bad=cloud["bad"],bad_columns=cloud["columns"],
                vertices=cloud["vertices"],cloud=cloud["path"],train=cmd)


def targets(B,H):
    bank = H.Held()
    p = B.safe(bank.d,bank.d/"verified.json")
    proof = json.loads(p.read_bytes())
    need(proof["ready"]==bank.ready and proof["views"]==375 and proof["members"]==1125
         and proof["cameras"]==bank.db["cameras"] and proof["packages"]==bank.db["packages"]
         and set(proof["scans"])==set(map(str,ORDER))
         and all(x["views"]==25 for x in proof["scans"].values()),"run r178_held.py verify first")
    need(len(set(H.TEST))==len(H.TEST)==25 and not set(TRAIN)&set(H.TEST) and
         set(H.SCANS)==set(ORDER),"held camera split")
    bank.check_sources()
    return bank,B.file_sha(p)


def pose(H,bank,n):
    """Physical world metres -> normalized DP-GS coordinates via R46 units()."""
    np = H.np
    raw = H._camera_file(bank.j,n,bank.db)
    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
        mat = a["scale_mat_0"].astype(np.float32)
        need(all(np.array_equal(a[f"scale_mat_{v}"].astype(np.float32),mat)
                 for v in (*TRAIN,*H.TEST)),"nonuniform scale matrices")
    need(mat.shape==(4,4) and np.isfinite(mat).all() and mat[0,0]>0
         and np.array_equal(mat[:3,:3],np.eye(3)*mat[0,0]) and np.array_equal(mat[3],[0,0,0,1]),
         "normalized coordinate scale")
    return dict(unit=float(mat[0,0])/1000.,origin=(mat[:3,3].astype(float)/1000.).tolist(),
                camera=H.sha(raw),scale_mat=mat.tolist())


def tensor_hash(B,np,x):
    if hasattr(x,"detach"):
        x = x.detach().cpu().numpy()
    return B.sha(memoryview(np.ascontiguousarray(x)).cast("B"))


def measure(B,A,H,frame,truth,n,v):
    """The original R33 metric includes finite negative depths as misses. Never clamp input depth."""
    torch,np = A.torch,A.np
    A.check(frame)
    pred = {k:tensor_hash(B,np,frame[k]) for k in ("z","alpha","rgb")}
    masks = {k:(A.T(p,torch.bool),A.T(w,torch.bool)) for k,(p,w) in H.regions(truth.fg).items()}
    t = A.T(truth.rgb)/255.
    y = A.T(truth.depth_mm)
    z = frame["z"]
    result = A.measure(n,"DPGS",v,0.,frame["rgb"],z,frame["alpha"],t,y,masks)
    need([r["part"] for r in result]==list(PARTS),"region order")
    for r in result:
        name = r["part"]
        support = masks[name][0] & (y>0)
        neg = int(((z<0)&support).sum())
        tiny = int(((z>0)&(z<=.01)&support).sum())
        zero = int(((z==0)&support).sum())
        need(r["miss"]==neg+tiny+zero,"incorrect treatment of nonpositive depth")
        r.pop("render_seconds")
        r.update(negative=neg,zero=zero,small_positive=tiny,
                 hit1=r["within1"]/r["n"],hit5=r["within5"]/r["n"],miss_rate=r["miss"]/r["n"])
    return dict(rows=result,prediction=pred,negative_all=int((z<0).sum()),
                min_z_m=float(z.min()),max_z_m=float(z.max()),
                alpha_range=[float(frame["alpha"].min()),float(frame["alpha"].max())])


def render(B,A,H,g,n,v,K,E,bank,m):
    torch = A.torch
    with torch.no_grad():
        e = A.units(E,m)
        c = A.photo(v,e,K,1600,1200,True)
        err = A.axis(c,K,e,True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        frame = A.dpframe(A,g,v,K,E,m,1200,1600)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        A.check(frame)
        # The scene is frozen. Access pixels only after generating this camera's prediction.
        truth = bank.read(n,v)
        need(A.np.array_equal(truth.K,K) and A.np.array_equal(truth.E,E),"target camera mismatch")
        out = measure(B,A,H,frame,truth,n,v)
        out.update(axis=list(err),render_seconds=elapsed)
        return out


def validate(n,v,r,bank,H):
    names = H._names(n,v)
    _,mask,depth = [bank.db["files"][k] for k in names]
    need([x["part"] for x in r["rows"]]==list(PARTS) and
         set(r["prediction"])=={"z","alpha","rgb"} and
         all(re.fullmatch("[a-f0-9]{64}",s) for s in r["prediction"].values()),"camera result")
    need(len(r["axis"])==3 and r["axis"][0]<1.e-5 and r["axis"][1]<.005 and
         r["axis"][2]<.005 and r["render_seconds"]>=0 and 0<=r["negative_all"]<=1920000,
         "projection or frame counters")
    for row in r["rows"]:
        fg = row["part"]=="fg"
        need((row["scan"],row["camera"],row["arm"])==(n,v,"DPGS") and
             row["pixels"]==(mask["foreground"] if fg else 1920000) and
             row["windows"]==(mask["ssim_windows"] if fg else 1892100) and
             row["n"]==depth["fg_positive" if fg else "positive"]>0,"truth support")
        size = row["n"]
        need(0<=row["within1"]<=row["within5"]<=row["hit"]<=size and
             row["early"]+row["late"]+row["within5"]==row["hit"] and
             0<=row["negative"]<=r["negative_all"] and
             row["negative"]+row["zero"]+row["small_positive"]==row["miss"]==size-row["hit"]
             and row["hit1"]==row["within1"]/size and row["hit5"]==row["within5"]/size
             and row["miss_rate"]==row["miss"]/size and all(math.isfinite(row[k]) for k in KEYS)
             and 0<=row["L5"]<=row["L20"]<=row["L200"]<=200 and row["mse"]>0
             and abs(row["psnr"]+10.*math.log10(row["mse"]))<1.e-9,"metric consistency")


def stream(B,H,bank,d,request,event,draw=None):
    """Per-camera atomic checkpoints, revalidated before aggregation. No partial scene means."""
    n = request["scan"]
    job = B.sig(request)
    records,files = [],{}
    for v in H.TEST:
        K,E = bank.camera(n,v)
        identity = dict(job=job,scan=n,camera=v,K=tensor_hash(B,H.np,K),E=tensor_hash(B,H.np,E),
                        targets={k:bank.db["files"][k]["sha256"] for k in H._names(n,v)})
        p = B.safe(d,d/f"cam-{v:02d}.json")
        if not p.exists():
            need(draw is not None,("missing frame",n,v))
            value = dict(identity=identity,**draw(v,K,E))
            validate(n,v,value,bank,H)
            B.save(p,dict(record=value,sha256=B.sig(value)))
            event("camera",dict(scan=n,view=v,negative=value["negative_all"]))
        proof = json.loads(p.read_bytes())
        row = proof["record"]
        need(row["identity"]==identity and B.sig(row)==proof["sha256"],("foreign checkpoint",n,v))
        validate(n,v,row,bank,H)
        files[p.name] = B.file_sha(p)
        records.append(row)
    rows = [x for r in records for x in r["rows"]]
    need(len(rows)==50 and len(files)==25,"incomplete camera evidence")
    summary = {f"{part}_{key}":mean(x[key] for x in rows if x["part"]==part) for part in PARTS for key in KEYS}
    return dict(job=job,scan=n,views=25,files=files,mean_camera=summary,
                negative_pixels=sum(r["negative_all"] for r in records),
                negative_valid={part:sum(x["negative"] for x in rows if x["part"]==part) for part in PARTS},
                worst_axis_px=max(r["axis"][1] for r in records),rows=rows)


def csv_bytes(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f,fieldnames=sorted(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def outputs(d,B,req,summary,can_write):
    proof = {}
    for name,b in (("request.json",B.canonical(req)+b"\n"),
                   ("summary.json",B.canonical(summary)+b"\n"),("metrics.csv",csv_bytes(summary["rows"]))):
        p = B.safe(d,d/name)
        if can_write and not p.exists():
            B.publish(p,b)
        proof[name] = B.sha(b)
        B.checked(p,proof[name])
    done = B.safe(d,d/"complete.json")
    receipt = dict(job=B.sig(req),scan=req["scan"],field=req["model"]["field"],
                   files={**proof,**summary["files"]})
    if can_write and not done.exists():
        B.save(done,receipt)
    need(json.loads(done.read_bytes())==receipt,"result does not match receipt")
    return dict(path=str(done),sha256=B.file_sha(done),mean_camera=summary["mean_camera"],
                negative=summary["negative_pixels"],negative_valid=summary["negative_valid"])


def scene(B,j,H,o,bank,target_pin,src,row,request_dir,build_record,build_sha,run,event,start_gpu):
    n = row["scan"]
    info = field(B,j,src,o,row)
    out = dict(scan=n,model=info)
    if info["bad"]:
        return dict(out,state="unavailable_nonfinite",reason="original SH2 PLY contains nonfinite rows")
    m = pose(H,bank,n)
    req = dict(program=B.file_sha(THIS),oread=B.OREAD,held=B.HELD,manifest=H.MANIFEST,verified=target_pin,
               scan=n,model=info,pose=m,views=list(H.TEST),build=build_sha,history=B.PIN,
               runtime=build_record["runtime"],protocol="R170 DPP SH2 black background, R33 full, 25 cameras")
    d = B.safe(request_dir,request_dir/f"scan{n}"/B.sig(req))
    if not run and not B.safe(d,d/"complete.json").exists():
        return dict(out,state="incomplete" if d.exists() else "not_scored")
    fresh = run and not B.safe(d,d/"complete.json").exists()
    if fresh:
        d.mkdir(parents=True,exist_ok=True)
        p = B.safe(d,d/"request.json")
        if not p.exists():
            B.save(p,req)
        need(json.loads(p.read_bytes())==req,"different request")
        A = start_gpu()
        with A.torch.no_grad():
            g = A.load_model(Path(info["cloud"]),info["vertices"])
        draw = lambda v,K,E:render(B,A,H,g,n,v,K,E,bank,m)
    else:
        draw = None
    summary = stream(B,H,bank,d,req,event,draw)
    need(B.file_sha(Path(info["cloud"]))==info["field"] and B.file_sha(bank.d/"verified.json")==target_pin
         and pose(H,bank,n)==m and field(B,j,src,o,row)==info,"field or inputs changed")
    return dict(out,state="complete",**outputs(d,B,req,summary,fresh))


def totals(rows):
    need([x["scan"] for x in rows]==list(ORDER),"scene order")
    valid = [r for r in rows if r["state"]=="complete"]
    return dict(evaluable_count=len(valid),complete15=len(valid)==15,scored=[r["scan"] for r in valid],
                missing={str(r["scan"]):r["state"] for r in rows if r["state"]!="complete"},
                observed_subset_mean={k:mean(r["mean_camera"][k] for r in valid)
                                      for k in valid[0]["mean_camera"]} if valid else None,
                all15_mean={k:mean(r["mean_camera"][k] for r in valid)
                            for k in valid[0]["mean_camera"]} if len(valid)==15 else None)


def execute(B,j,src,args,event):
    o = B.load(j,Path(os.environ.get("OREAD",THIS.with_name("r175_official_read.py"))),B.OREAD,"oread175")
    H = B.load(j,Path(os.environ.get("HELD178",THIS.with_name("r178_held.py"))),B.HELD,"held175")
    H.cv2.setNumThreads(1)
    H.cv2.ocl.setUseOpenCL(False)
    assessed,hashes = audit(B,j,src,o,args.audit,args.audit_sha)
    event("audit",args.audit_sha)
    bank,target = targets(B,H)
    event("targets",target)
    if args.operation!="audit":
        need(args.build and args.build_sha,"--build and --build-sha required")
        record,root,so = B.verify(j,args.build,args.build_sha)
    gpu = []
    def start_gpu():
        if not gpu:
            A,detail = B.runtime(j,root,so)
            need(detail==record["runtime"],"runtime differs from DPP calibration")
            event("runtime",detail)
            gpu.append(A)
        return gpu[0]
    dest = B.safe(j,j/"out/R175/appearance")
    results = []
    for n,row in assessed.items():
        status = row["status"]["train"]
        try:
            if status!="complete":
                result = dict(scan=n,state="train_"+status,issues=row.get("issues",{}))
            elif args.operation=="audit":
                model = field(B,j,src,o,row)
                result = dict(scan=n,state="unavailable_nonfinite" if model["bad"] else "eligible",
                              model=model,pose=pose(H,bank,n))
            else:
                result = scene(B,j,H,o,bank,target,src,row,dest,record,args.build_sha,
                               args.operation=="run" and n in args.scans,event,start_gpu)
        except Exception:
            result = dict(scan=n,state="error",error=traceback.format_exc())
        results.append(dict(audit_row=hashes[f"scan{n}.json"],**result))
        event("scene",result)
        m = result.get("mean_camera")
        print("V175",n,result["state"],"bad",result.get("model",{}).get("bad","-"),
              f'psnr {m["fg_psnr"]:.4f} {m["whole_psnr"]:.4f} L200 {m["fg_L200"]:.4f}' if m else "",
              flush=True)
        if result["state"]=="error":
            print(result["error"],file=sys.stderr,flush=True)
    B.checked(args.audit/"manifest.json",args.audit_sha)
    need(B.file_sha(bank.d/"verified.json")==target,"held receipt changed")
    report = dict(operation=args.operation,audit=str(args.audit),audit_sha=args.audit_sha,
                  program=B.file_sha(THIS),build_sha=args.build_sha,held=target,requested=args.scans,
                  history=B.PIN,rows=results,summary=totals(results))
    d = B.safe(j,dest/f"reports/{time.time_ns()}")
    d.mkdir(parents=True)
    table = [dict(scan=r["scan"],state=r["state"],bad=r.get("model",{}).get("bad"),
                  field=r.get("model",{}).get("field"),negative=r.get("negative"),
                  **{f"{part}_{k}":r.get("mean_camera",{}).get(f"{part}_{k}") for part in PARTS for k in KEYS})
             for r in results]
    seal = dict(report=B.save(d/"report.json",report),table=B.publish(d/"scenes.csv",csv_bytes(table)))
    print("REPORT175",d,B.save(d/"manifest.json",seal),report["summary"]["evaluable_count"],"/15",flush=True)
    event("report",str(d))
    if any(x["state"]=="error" for x in results):
        raise RuntimeError("see report for failed scenes")


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("operation",choices=("audit","run","verify"))
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--audit-sha",required=True)
    p.add_argument("--build",type=Path)
    p.add_argument("--build-sha")
    p.add_argument("--scans",nargs="+",type=int,default=list(ORDER))
    a = p.parse_args()
    need(set(a.scans)<=set(ORDER) and len(set(a.scans))==len(a.scans),"scene selection")
    B = builder()
    j,src = B.roots()
    with B.operation(j,"views175",a,a.operation=="run") as event:
        execute(B,j,src,a,event)


if __name__=="__main__":
    main()
