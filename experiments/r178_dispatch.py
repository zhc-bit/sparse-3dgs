"""R178/179 post-freeze dispatch. No training, estimation or score implementation.

geometry  Run the pinned CPU multi evaluator. Existing products are verified.
readout   Require existing multi scores, then run the pinned 25-view reader.
mesh      Measure independent grid structure and occupancy, without rendering.
plan      Validate model receipts and source identities only.

By default use four development scans, each with 3,5,10 primary sources.
Supply --cohort NAME to recheck an already published R176 Pile cold calibration.
A nondevelopment job requires the R178 expansion driver's own approval.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).absolute()
DEV = (24, 37, 40, 106)
REST = (55, 63, 65, 69, 83, 97, 105, 110, 114, 118, 122)
RUN = "470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537"
PINS = {
    "r177_run": ("RUN177", RUN),
    "r178_pairs": ("PAIRS178", "a450d31eef4f2e0e00baa43da036c925cf9d5f6fd68620775ac9c93e0c0405f1"),
    "r178_readout": ("READOUT178", "49d21f52ce31123b03b2776fda639cc021a5beebfde5d3ed377a2d1f755f0074"),
    "r178_visible_readout": ("VISIBLE178", "ed5a19681a78dbcd22434bb9ee24b9a64fc468b7883b66d4b76827cc441b9c0f"),
    "r178_mesh": ("MESH178", "d751d06abc55dba532b382c84309b6b98ec71a7b1e61daa927736eb3aefa6974"),
    "r175_unified": ("UNIFIED175", "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"),
    "r176_rescore": ("RESCORE176", "1dc54605a6f30db08c073af24488924028a7afa2bf42a28a560a1de89cc3aed9"),
}


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def safe(root, path):
    need(path.is_absolute() and root in path.parents and path.resolve() == path
         and not path.is_symlink(), path)
    return path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(j, p, pin):
    need(sha(safe(j,p)) == pin, ("code or input drift",p))
    return p


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def publish(path, data):
    with path.open("xb") as f:
        f.write((json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode())
    return sha(path)


def ref(j, p, pin=None):
    h = sha(safe(j/"out",p))
    need(pin is None or pin == h, ("receipt pin",p))
    return dict(file=p.relative_to(j).as_posix(),sha256=h)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("operation",choices=("plan","geometry","readout","mesh"))
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--scans",nargs="+",type=int,choices=DEV+REST)
    choice.add_argument("--all",action="store_true",help="all 15 primary scans with expansion approval")
    p.add_argument("--views",nargs="+",type=int,choices=(3,5,10),default=[3,5,10],
                   help="always include 3 as fixed reference")
    p.add_argument("--aux",action="store_true",help="also score R179B auxiliary models on DEV")
    p.add_argument("--cohort",help="published R176 Pile rescore cohort, required for expansion")
    p.add_argument("--approval",help="R178 expansion approval SHA256")
    p.add_argument("--inputs",type=Path,help="pin an existing dispatch selection.json")
    p.add_argument("--sha256",help="SHA256 of --inputs")
    p.add_argument("--frustum-only",action="store_true",help="separate tag without visibility partition")
    p.add_argument("--verify-only",action="store_true",help="reject missing outputs, no new scoring")
    a = p.parse_args(argv)
    scans = a.scans or (DEV+REST if a.all else DEV)
    need(len(set(scans))==len(scans) and len(set(a.views))==len(a.views) and 3 in a.views,"scan or view set")
    a.scans = [n for n in DEV+REST if n in scans]
    a.views = sorted(a.views)
    a.expanded = bool(set(a.scans).intersection(REST))
    need(not a.aux or (not a.expanded and len(a.views)>1),"aux needs its DEV parents")
    need(not a.cohort or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}",a.cohort),"cohort")
    need((a.inputs is None)==(a.sha256 is None) and a.expanded==(a.approval is not None),"inputs or approval")
    need(not a.expanded or (a.cohort and re.fullmatch("[0-9a-f]{64}",a.approval)),"calibration and approval")
    need(not a.frustum_only or a.operation=="readout","partition scope")
    return a


def keys(a):
    return [(n,N,v) for n in a.scans for v in (("primary","aux") if a.aux else ("primary",))
            for N in a.views if v=="primary" or N>3]


def select(j,a,P):
    old = None
    if a.inputs:
        old = P.read(safe(j/"out/R178/dispatch",a.inputs),a.sha256)
        need(old["schema"]=="r178.selection.1" and old["approval"]==a.approval
             and len(old["models"])==len(keys(a)), "selection")
    models, incomplete = [], []
    for i,(n,N,v) in enumerate(keys(a)):
        run = "R177" if n in DEV else "R178"
        d = safe(j/"out",j/f"out/{run}/scan{n}-n{N}/{v}")
        if old is None:
            files = []
            for x in sorted(d.glob("attempt-*")):
                need(safe(d,x).is_dir() and re.fullmatch(r"attempt-\d+",x.name),"attempt name")
                f = safe(x,x/"complete.json")
                if f.is_file():
                    files.append(f)
                else:
                    incomplete.append(x.relative_to(j).as_posix())
            need(len(files)==1,("require exactly one sealed attempt",n,N,v,len(files)))
            item = ref(j,files[0])
        else:
            item = old["models"][i]["model"]
            f,_ = P.fetch(j,item)
            need(f.parent.parent==d and f.name=="complete.json" and item==ref(j,f),"selected model")
        row = dict(scan=n,N=N,variant=v,model=item)
        need(old is None or row==old["models"][i], "different selection order or role")
        models.append(row)
    return dict(schema="r178.selection.1",approval=a.approval,models=models,
                incomplete=incomplete if old is None else old["incomplete"])


def command(c, name, args, gpu=False):
    path, pin = c.code[name]
    checked(c.j,path,pin)
    argv = [sys.executable,"-Bu",str(path),*map(str,args)]
    env = os.environ.copy()
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    log = c.folder/f"exec-{time.time_ns()}.log"
    c.event("start",dict(argv=argv,program=pin,log=log.name))
    with log.open("xb") as dst:
        rc = subprocess.run(argv,env=env,cwd=c.j,stdout=dst,stderr=subprocess.STDOUT,check=False).returncode
    text = log.read_text(encoding="utf-8",errors="replace")
    c.event("exit",dict(log=log.name,sha256=sha(log),rc=rc))
    if rc:
        print(text[-1200:],file=sys.stderr,flush=True)
        raise RuntimeError(f"{name} failed, see {log}")
    checked(c.j,path,pin)
    return text


def calibration(c):
    if not c.a.cohort:
        return None, {}
    j,P = c.j,c.P
    folder = safe(j,j/"out/R176"/c.a.cohort/"rescore/Pile")
    scores = folder/"scores.json"
    complete = ref(j,folder/"complete.json")
    spec = dict(benchmark=P.BENCH,summary=ref(j,folder/"bench-summary.json"),scores=ref(j,scores))
    command(c,"r176_rescore",["summary","--method","Pile","--strict","--cohort",c.a.cohort,
                              "--cd-json",scores])
    _,q = P.fetch(j,complete)
    _,b = P.fetch(j,spec["summary"])
    need(q["primary"] is True and q["method"]=="Pile" and q["plan"]["cohort"]==c.a.cohort and
         q["scores_sha"]==spec["scores"]["sha256"] and q["benchmark_report_sha"]==spec["summary"]["sha256"]
         and q["geometry"]==b["geometry"],"R176 published tables")
    c.scoring_versions = q["versions"]
    cold = P.cold(j,spec)
    c.event("cold",dict(proof=complete,delta=cold["delta_mm"],issues=cold["issues"],
                        interrupted=cold["interrupted"]))
    print("COLD178",c.a.cohort,cold["delta_mm"],flush=True)
    return spec,{r["job"]:r for r in b["records"]}

def approved(c,selection,spec):
    if not c.a.expanded:
        return {}
    root = safe(c.j,c.j/"out/R178/expand")
    def document(name,pin):
        return c.P.read(safe(root,root/f"{name}-{c.P.pin(pin)}.json"),pin)
    sign = document("approval",c.a.approval)
    audit = document("audit",sign["audit"])
    _,original = c.P.fetch(c.j,audit["index"])
    need(audit["index"]["sha256"]==sign["index"] and sign["driver"]==c.drivers["R178"]
         and sign["schema"]=="r178.approval.1" and original["r176"]==spec and spec,
         "wrong approved calibration")
    expected = {(r["scan"],r["N"]):r for r in original["runs"]}
    need(len(original["runs"])==12 and set(expected)=={(n,N) for n in DEV for N in (3,5,10)},
         "approved development set")
    for r in selection["models"]:
        if r["scan"] in DEV:
            need(expected[r["scan"],r["N"]]["model"]==r["model"],"changed development model")
    return expected


def validate(c, row, cold, objects):
    p,j,r,h = c.P,c.j,c.R,c.H
    n,N,v = row["scan"],row["N"],row["variant"]
    path,x = p.fetch(j,row["model"])
    d = path.parent
    pin = row["model"]["sha256"]
    if n not in DEV:
        output = command(c,"r178_expand",["verify","--attempt",d,"--complete-sha",pin,"--approval",c.a.approval])
        need(f"VERIFIED178 {d} {pin}" in output.splitlines(),"missing approval verification")
    else:
        need(x["config"]==c.T.policy(n,N,v),"DEV configuration")
    driver = c.drivers["R177" if n in DEV else "R178"]
    need(x["release"]==dict(driver=driver,modules=c.T.PINS,port=r.PORT,worker=c.T.WORKER),
         "driver or model code mismatch")
    q = r.model(j,d,pin,h)
    need(q.q==x and q.cfg["fresh"]==(v=="primary"),"model changed")
    r.pair(q,objects.get((n,3,"primary")))
    _,cam = r.sources(j,h,q)
    need(cam==c.cameras.setdefault(n,cam),"camera mismatch")
    if N==3:
        reg = r.read(d/"regression.json",x["files"]["regression.json"])
        need(all(reg[k] and all(v is True for v in reg[k].values())
                 for k in ("identical_targets","same_input")), "three-source baseline")
        receipt = safe(j/"out/R176",Path(reg["cold"])/"receipt.json")
        data = r.read(receipt,reg["cold_receipt"])
        need(data["method"]=="Pile" and data["mode"]=="cold" and data["scan"]==n
             and data["repeat"]==1 and data["initialization"]["worker"]==c.T.WORKER,
             "independent cold reference")
        if cold:
            rec = cold[f"scan{n}-r1"]
            need(str(receipt)==rec["receipt"] and data["mesh_sha"]==rec["mesh_sha"]
                 and data["field_sha"]==rec["field_sha"],"cold cohort mismatch")
    elif v=="aux":
        parent = objects[n,N,"primary"]
        need(x["parents"]["primary"]==parent.stamp["complete"] and q.obs==parent.g,
             "unmatched N-source observer")
    objects[n,N,v] = q
    c.event("model",dict(row=row,stamp=q.stamp))
    return q


def single_match(text, pattern):
    result = re.findall(pattern,text,re.M)
    need(len(result)==1,("expected one verified receipt",pattern,len(result)))
    return result[0]


def geometry(c,q,key):
    m = q.mesh[key]
    args = ["multi",q.n,"--mesh",m["path"],"--sha256",m["sha"],"--views",q.s]
    if c.a.verify_only or c.a.operation=="readout":
        args.append("--verify")
    message = command(c,"r175_unified",args)
    file = single_match(message,rf"^(?:EXISTING175|SCORED175) multi {q.n} CD_mm .* receipt (.+)$")
    item = ref(c.j,Path(file))
    scores,_ = c.P.unified(c.j,item,q.q,q.stamp,key)
    if c.a.cohort:
        need(c.P.fetch(c.j,item)[1]["request"]["versions"]==c.scoring_versions,
             "measurement versions differ from calibration")
    c.event("geometry",dict(receipt=item,key=key,CD=scores["CD"]))
    print("CD178",q.n,q.cfg["N"],q.cfg["variant"],key,f'{scores["CD"]:.6f}',flush=True)
    return item


def structure(c,q):
    args = ["--attempt",q.d,"--sha256",q.stamp["complete"],"--which","both"]
    if c.a.verify_only:
        args.append("--verify")
    output = command(c,"r178_mesh",args)
    name = single_match(output,r"^(?:EXISTING178|DONE178) (.+/complete\.json)(?: [0-9a-f]{64})?$")
    item = ref(c.j,Path(name))
    path,data = c.P.fetch(c.j,item)
    req = data["request"]
    need(path.parent.parent==c.j/f"out/R178/mesh/scan{q.n}" and
         req["program"]==PINS["r178_mesh"][1] and req["receipt_sha256"]==q.stamp["complete"]
         and req["receipt"]==str(q.d/"complete.json"),"wrong structure receipt")
    c.event("mesh",item)
    print("MESH178",q.n,q.cfg["N"],q.cfg["variant"],item["sha256"],flush=True)
    return item


def readout(c,q,base):
    visible = not c.a.frustum_only
    reader = "r178_visible_readout" if visible else "r178_readout"
    tag = "visible-v1" if visible else "frustum-v1"
    args = ["--attempt",q.d,"--sha",q.stamp["complete"],"--tag",tag]
    if base is not None:
        args.extend(["--reference",base.d,"--reference-sha",base.stamp["complete"]])
    op = "audit" if c.a.verify_only else "run"
    text = command(c,reader,[op,*args],gpu=not c.a.verify_only)
    d = safe(c.j/f"out/readout178/{tag}",Path(single_match(text,r"^READOUT178 (.+)$")))
    item = ref(c.j,d/"complete.json")
    if c.a.verify_only:
        text = command(c,reader,["verify",*args,"--result-sha",item["sha256"]])
    name,pin = single_match(text,r"^VERIFIED178 (.+) ([a-f0-9]{64})$")
    need(Path(name)==d and pin==item["sha256"],"wrong readout verification")
    _,done = c.P.fetch(c.j,item)
    man = c.P.read(safe(d,d/"manifest.json"),done["files"]["manifest.json"])
    need(man["lpips"]["available"] is True and man["lpips"]["manifest"]==c.P.LPIPS,
         "official LPIPS files must be present before readout")
    need((man["visibility"] is not None)==visible,"visibility protocol")
    if visible:
        need(man["identity"]["data"]["visibility"]["code"]==dict(
            wrapper=PINS[reader][1],source_classifier=c.code["r178_visibility"][1],base=c.P.READOUT),
            "visibility code")
    scores,_ = c.P.readout(c.j,item,q.stamp,base.stamp if base is not None else None)
    c.event("readout",item)
    print("RGB178",q.n,q.cfg["N"],q.cfg["variant"],scores["gaussian"].get("gaussian.fg.psnr"),
          item["sha256"],flush=True)
    return item


def results(c,selection,spec,cold):
    approved_dev = approved(c,selection,spec)
    models, rows = {}, []
    for data in selection["models"]:
        validate(c,data,cold,models)
        rows.append(dict(data,three=None,all=None,readout=None))
    index = dict(schema="r178.pairs.1",verified=True,drivers=c.drivers,r176=spec,runs=rows)
    need(not c.P.collect(c.j,index)[1],"model pairing")
    if c.a.operation=="plan":
        return
    if c.a.operation=="mesh":
        data = [dict(r,structure=structure(c,q)) for r,q in zip(rows,models.values())]
        h = publish(c.folder/"mesh.json",data)
        print("STRUCTURE178",c.folder/"mesh.json",h,flush=True)
        return
    for row,q in zip(rows,models.values()):
        row["three"] = geometry(c,q,"three")
        row["all"] = geometry(c,q,"all") if q.s>3 else row["three"]
        if approved_dev and q.n in DEV:
            old = approved_dev[q.n,q.cfg["N"]]
            need(all(old[k]==row[k] for k in ("three","all")),"changed approved geometry")
    if c.a.operation=="readout":
        for row,q in zip(rows,models.values()):
            base = models[q.n,3,"primary"] if q.cfg["N"]>3 else None
            row["readout"] = readout(c,q,base)
    # Publication requires a final independent join using the original pair reader.
    combined, blocked = c.P.collect(c.j,index)
    need(not blocked and len(combined)==2*len(rows) and
         all(set(c.P.GEOMETRY)<=v.keys() for v in combined.values()),"incomplete geometry")
    if spec:
        c.P.cold(c.j,spec)
    for path,pin in c.code.values():
        checked(c.j,path,pin)
    target = c.folder/"index.json"
    stamp = publish(target,index)
    need(c.P.read(target,stamp)==index,"index readback")
    print("INDEX178",target,stamp,len(rows),"models",sum(1+int(q.s>3) for q in models.values()),
          "meshes",sum(r["readout"] is not None for r in rows),"readouts",flush=True)

def install(c):
    j,a,code = c.j,c.a,c.code
    def use(name):
        env,h = PINS[name]
        folder = Path(os.environ.get("R177_ROOT",HERE.parent)) if name=="r177_run" else HERE.parent
        path = Path(os.environ.get(env,folder/(name+".py")))
        code[name] = (checked(j,path,h),h)
        return path
    c.P = p = module(use("r178_pairs"))
    c.R = r = module(use("r178_readout"))
    c.T = module(use("r177_run"))
    need(p.DEV==c.T.DEV==DEV and p.REST==REST and p.DRIVER177==r.DRIVER==RUN
         and p.READOUT==code["r178_readout"][1] and p.HELD==r.HELD,"release")
    h = r.HERE.with_name("r178_held.py")
    code["r178_held"] = checked(j,h,r.HELD),r.HELD
    c.H = module(h)
    c.H.cv2.setNumThreads(1)
    c.H.cv2.ocl.setUseOpenCL(False)
    need(tuple(c.H.SCANS)==DEV+REST and tuple(c.H.SOURCES)==tuple(p.SOURCES)
         and tuple(c.H.TEST)==tuple(p.VIEWS) and c.H.MANIFEST==p.MANIFEST,"DTU partition")
    c.drivers = {"R177":RUN}
    os.environ.update(RUN177_SHA=RUN,R177_ROOT=str(c.T.ROOT))
    if a.expanded:
        pin = p.pin(os.environ["RUN178_SHA"])
        path = Path(os.environ.get("EXPAND178",HERE.with_name("r178_expand.py")))
        code["r178_expand"] = checked(j,path,pin),pin
        c.drivers["R178"] = pin
    if a.cohort:
        use("r176_rescore")
    if a.operation=="mesh":
        use("r178_mesh")
    if a.operation in ("geometry","readout") or a.cohort:
        path = use("r175_unified")
        need(code["r175_unified"][1]==p.UNIFIED,"unified driver")
        os.environ["UNIFIED175"] = str(path)
        o = Path(os.environ.get("OFFICIAL175",os.environ.get("OREAD",path.with_name("r175_official_read.py"))))
        os.environ.update(OFFICIAL175=str(o),OREAD=str(o))
    if a.operation=="readout":
        os.environ.update(READOUT178_SHA=p.READOUT,R178_LPIPS_SHA256=p.LPIPS)
        metric = r.HERE.with_name("r178_metrics.py")
        code["r178_metrics"] = checked(j,metric,p.METRICS),p.METRICS
        need(r.METRICS==p.METRICS,"metrics")
        if not a.frustum_only:
            vis = use("r178_visible_readout")
            need(vis.parent==r.HERE.parent,"visibility entry and reader must share a folder")
            os.environ["VISIBLE178_SHA"] = code["r178_visible_readout"][1]
            dep = vis.with_name("r178_visibility.py")
            hp = "4774b171937c62b1427e95fc1f6ac9965f53b46a7185693c7299ab8d4487d327"
            code["r178_visibility"] = checked(j,dep,hp),hp
        # A silent LPIPS fallback would make this result ineligible for the complete table.
        m = j/"data/lpips178/lpips178.json"
        base = j if m.is_file() else j.parent
        if base==j.parent:
            m = base/"lpips178.json"
        weights = p.read(safe(base,m),p.LPIPS)
        for name in ("lpips-0.1.4-py3-none-any.whl","squeezenet1_1-b8a52dc0.pth"):
            checked(base,m.parent/name,weights[name])


def main(argv=None):
    from types import SimpleNamespace
    a = parse(argv)
    v,j = (Path(os.environ[k]) for k in ("V","J"))
    need(__debug__ and sys.platform=="linux" and v.is_absolute() and v.name=="VRLab"
         and v==v.resolve(strict=True) and j.parent==v and safe(v,j).is_dir(),"Linux V/J")
    pin = os.environ["DISPATCH178_SHA"]
    checked(j,HERE,pin)
    for k in ("HOME","TMPDIR","CUDA_CACHE_PATH","XDG_CACHE_HOME","TORCH_EXTENSIONS_DIR"):
        safe(j,Path(os.environ[k]))
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OPENCV_OPENCL_RUNTIME="disabled")
    if a.operation!="readout" or a.verify_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    folder = safe(j,j/f"out/R178/dispatch/{time.time_ns()}")
    folder.mkdir(parents=True,exist_ok=False)
    print("DISPATCH178",folder,flush=True)
    with (folder/"events.jsonl").open("x") as f:
        def event(stage,detail):
            print(json.dumps(dict(utc_ns=time.time_ns(),stage=stage,detail=detail),
                             sort_keys=True,allow_nan=False),file=f,flush=True)
        c = SimpleNamespace(a=a,j=j,folder=folder,event=event,code={"dispatch":(HERE,pin)},cameras={})
        try:
            event("start",dict(argv=sys.argv,driver=pin))
            install(c)
            event("programs",{k:[str(x),h] for k,(x,h) in c.code.items()})
            selection = select(j,a,c.P)
            path = folder/"selection.json"
            s = publish(path,selection)
            print("SELECT178",path,s,"incomplete",len(selection["incomplete"]),flush=True)
            spec,cold = calibration(c)
            results(c,selection,spec,cold)
            event("done",dict(selection=s))
            print("DONE178DISPATCH",a.operation,len(keys(a)),flush=True)
        except BaseException:
            event("failed",traceback.format_exc())
            raise


if __name__=="__main__":
    main()

