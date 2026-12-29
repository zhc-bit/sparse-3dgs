"""R179 scoring dispatch. No training or score implementations.

geometry|readout --scans 24 --arms none Original [--include-primary] [--archived]
geometry|readout --all --aux --views 3 5 10 --approval SHA --cohort NAME
plan validates the chosen frozen models. --verify-only forbids new scores.
Use --inputs /absolute/selection.json --sha256 SHA to pin the same models.
Controls use independent tables. Only --aux produces an r178.pairs.1 index.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
DISPATCH = "c7669449e20ee5c59bcd9c6b1b0c447309893903fd018b1b4e25f2c95380c160"
EXTEND = "c5bc3dbdfc64bbf86d6178dba46596ed95a170814150cd706e803b25e3468bfd"
ARCHIVED = "16809a19b2835b166850d7050d7ca3b071e750dad8a0677667a961ea4da981e4"
DEV = (24,37,40,106)
REST = (55,63,65,69,83,97,105,110,114,118,122)
CONTROLS = ("none","Original")


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def load(j,p,h):
    raw = safe(j,p).read_bytes()
    need(hashlib.sha256(raw).hexdigest()==h,("changed code",p))
    mod = ModuleType(p.stem)
    mod.__file__ = str(p)
    exec(compile(raw,str(p),"exec"),vars(mod))
    return mod


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("operation",choices=("plan","geometry","readout"))
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--scans",type=int,nargs="+",choices=DEV+REST)
    subset.add_argument("--all",action="store_true")
    family = p.add_mutually_exclusive_group()
    family.add_argument("--arms",choices=CONTROLS,nargs="+")
    family.add_argument("--aux",action="store_true",help="A/B/C/D including all primary scores")
    p.add_argument("--views",type=int,nargs="+",choices=(3,5,10),help="--aux only, include 3")
    p.add_argument("--include-primary",action="store_true",help="score 10-source primary beside controls")
    p.add_argument("--cohort")
    p.add_argument("--approval")
    p.add_argument("--inputs",type=Path)
    p.add_argument("--sha256")
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--archived",action="store_true",help="route cold and unified through r176_archived")
    a = p.parse_args(argv)
    scans = a.scans or (DEV+REST if a.all else DEV)
    need(len(scans)==len(set(scans)),"duplicate scan")
    a.scans = [n for n in DEV+REST if n in scans]
    a.expanded = bool(set(a.scans).intersection(REST))
    need((a.approval is not None)==a.expanded and
         (not a.expanded or a.cohort and re.fullmatch("[a-f0-9]{64}",a.approval)),"cohort and approval")
    need(a.cohort is None or re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,39}",a.cohort),"cohort")
    need((a.inputs is None)==(a.sha256 is None),"selection and SHA256")
    if a.aux:
        a.arms = ["aux"]
        a.views = sorted(a.views or [3,5,10])
        need(not a.include_primary and len(set(a.views))==len(a.views)>1 and 3 in a.views,"aux with its parents")
    else:
        need(a.views is None,"ten-source control comparison only")
        arms = a.arms or CONTROLS
        need(len(set(arms))==len(arms),"duplicate control")
        a.arms = [v for v in CONTROLS if v in arms]
        a.views = [3,10]
    a.frustum_only = False
    return a


def keys(a):
    return [(n,N,v) for n in a.scans for v in ["primary",*a.arms]
            for N in a.views if N>3 or v=="primary"]


def score(a,key):
    _,N,v = key
    return a.aux or N==10 and (a.include_primary or v!="primary")


def install(c):
    j,a = c.j,c.a
    need(__debug__ and j.resolve(strict=True)==j and Path(os.environ["J"])==j and
         Path(os.environ["V"])==j.parent and j.parent.name=="VRLab","workspace")
    own = os.environ["DISPATCH179_SHA"]
    need(hashlib.sha256(safe(j,HERE).read_bytes()).hexdigest()==own,"dispatch identity")
    dp = Path(os.environ.get("DISPATCH178",HERE.with_name("r178_dispatch.py")))
    zp = Path(os.environ.get("EXTEND179",HERE.with_name("r179_extend.py")))
    z = c.z = load(j,zp,EXTEND)
    for k,h in (("DISPATCH178_SHA",DISPATCH),("RUN178_SHA",z.EXPAND),("RUN179_SHA",EXTEND)):
        need(os.environ.setdefault(k,h)==h,k)
    os.environ["DISPATCH178"] = str(dp)
    c.code = dict(dispatch179=(HERE,own),dispatch=(dp,DISPATCH),r179_extend=(zp,EXTEND))
    c.archive = None
    if a.archived:
        path = Path(os.environ.get("ARCHIVED176",HERE.with_name("r176_archived.py")))
        w = load(j,path,ARCHIVED)
        need(os.environ["ARCHIVED176_SHA"]==ARCHIVED and w.PINS["dispatch"][2]==DISPATCH,
             "archived dispatch release")
        cfg = w.setup(j,"dispatch")
        w.adapt_dispatch(cfg)
        d = cfg.target
        c.archive = (w,cfg)
        c.code.update(r176_archived=(path,ARCHIVED),r176_pack=(cfg.pack_path,w.PACK))
    else:
        d = load(j,dp,DISPATCH)
    c.d = d
    need(d.HERE==dp and d.DEV==DEV and d.REST==REST and os.environ.setdefault("RUN177_SHA",d.RUN)==d.RUN,
         "R178 deployment")
    d.install(c)
    for k,name in (("RUN177","r177_run"),("PAIRS178","r178_pairs"),("READOUT178","r178_readout")):
        os.environ[k] = str(c.code[name][0])
    path = Path(os.environ.get("EXPAND178",dp.with_name("r178_expand.py")))
    c.code["r178_expand"] = (d.checked(j,path,z.EXPAND),z.EXPAND)
    os.environ["EXPAND178"] = str(path)
    c.ctx = z.context(j)
    need(c.ctx.old["driver"]==d.RUN and c.ctx.tag["driver"]==EXTEND,"extension release")
    if a.expanded:
        need(c.drivers["R178"]==z.EXPAND,"expansion driver")
        c.drivers["R179"] = EXTEND
    c.event("programs",{k:[str(p),h] for k,(p,h) in c.code.items()})


def select(c):
    j,a,d = c.j,c.a,c.d
    rows,failed = [],[]
    for n,N,v in keys(a):
        run = "R177" if n in DEV else "R178" if v=="primary" else "R179"
        root = safe(j/"out",j/f"out/{run}/scan{n}-n{N}/{v}")
        chosen = c.z.sealed(c.ctx,root)
        for p in sorted(root.glob("attempt-*")):
            if p!=chosen:
                failed.append(safe(root,p).relative_to(j).as_posix())
        rows.append(dict(scan=n,N=N,variant=v,model=d.ref(j,chosen/"complete.json")))
    sel = dict(schema="r179.selection.1",drivers=c.drivers,approval=a.approval,cohort=a.cohort,
               models=rows,incomplete=failed)
    if a.inputs:
        src = safe(j/"out/R179/dispatch",a.inputs)
        need(src.name=="selection.json" and src.parent.parent==j/"out/R179/dispatch" and
             c.P.read(src,a.sha256)==sel,"changed selection, cohort or approval")
    return sel


def control(c,row,objects,dev_links):
    """Validate the R179-only lineage in addition to native reader/parent checks."""
    j,d,n,N,v = c.j,c.d,row["scan"],row["N"],row["variant"]
    k = (n,N,v)
    if n in DEV:
        m = objects[k]
    else:
        cp,q = c.P.fetch(j,row["model"])
        h = row["model"]["sha256"]
        out = d.command(c,"r179_extend",["verify","--attempt",cp.parent,"--complete-sha",h,
                                         "--approval",c.a.approval])
        need(out.splitlines().count(f"VERIFIED179 {cp.parent} {h}")==1,"extension verification")
        m = c.R.model(j,cp.parent,h,c.H)
        need(m.q==q and m.cfg==c.z.policy(c.ctx,n,N,v) and q["release"]==c.ctx.tag,"R179 identity")
        c.R.pair(m,objects[n,3,"primary"])
        _,cam = c.R.sources(j,c.H,m)
        need(c.cameras[n]==cam,"camera mismatch")
        man = c.z.record(c.ctx,m,"manifest.json")
        need(man["gate"]["approval"]==c.a.approval and man["review"]["gate"]==man["gate"] and
             all(man["review"]["development"][str(t)]==dev_links[t,N,v]
                 for t in c.a.scans if t in DEV),"changed development branch")
        objects[k] = m
        c.event("model",dict(row=row,stamp=m.stamp))
    def source(count):
        q = objects[n,count,"primary"]
        return NS(g=q.g,q=q.q,d=q.d,h=q.stamp["complete"])
    parents = dict(primary=source(N))
    if v=="aux":
        parents["trio"] = source(3)
    c.z.intervention(c.ctx,m,parents)


def validate(c,selection,spec,cold):
    rows = selection["models"]
    primary = [r for r in rows if r["variant"]=="primary"]
    approved = c.d.approved(c,dict(models=primary),spec)
    links = {(r["scan"],r["N"],r["variant"]):r["model"] for r in rows if r["scan"] in DEV}
    objects = {}
    for row in rows:
        n,N,v = row["scan"],row["N"],row["variant"]
        if n in DEV or v=="primary":
            c.d.validate(c,row,cold,objects)
        if v!="primary":
            control(c,row,objects,links)
        else:
            m = objects[n,N,v]
            need(m.q["parents"]=={} and m.cfg==c.ctx.x.policy(n,N),"primary configuration")
    need(list(objects)==keys(c.a) and len({m.q["engine"] for m in objects.values()})==1 and
         len({m.stamp["complete"] for m in objects.values()})==len(objects),"mixed engine or duplicate model")
    return objects,approved


def controls(c,rows,models):
    """Join one independent table using the original protocol readers and family checks."""
    need(not c.a.aux and c.a.operation in ("geometry","readout"),"control table")
    keys_seen = [(r["scan"],r["N"],r["variant"]) for r in rows]
    need(keys_seen==[k for k in keys(c.a) if score(c.a,k)],"control row order or scope")
    per_scene,common,flat = {},None,[]
    for k,row in zip(keys_seen,rows):
        n,N,v = k
        m = models[k]
        ref = models[n,3,"primary"]
        full = models[n,10,"primary"]
        need(row["model"]==c.d.ref(c.j,m.d/"complete.json",m.stamp["complete"]) and m.cfg["N"]==10 and
             m.s==10 and m.cfg["variant"]==v and m.n==n and (v=="primary" or
             m.q["parents"]=={"primary":full.stamp["complete"]}),"different cached field")
        def append(rep,metric,family):
            nonlocal common
            shared = family[2:] if c.a.operation=="geometry" else family[1:]
            if common is None:
                common = shared
            need(family==per_scene.setdefault(n,family) and shared==common,"mixed scoring protocols")
            flat.append(dict(scan=n,N=N,variant=v,representation=rep,model=m.stamp["complete"],
                             primary=full.stamp["complete"],trio=ref.stamp["complete"],**metric))
        if c.a.operation=="geometry":
            need(row["readout"] is None and row["three"] and row["all"],"geometry only")
            for key in ("three","all"):
                scores,family = c.P.unified(c.j,row[key],m.q,m.stamp,key)
                need(set(scores)==set(c.P.GEOMETRY) and
                     (not c.a.cohort or c.P.fetch(c.j,row[key])[1]["request"]["versions"]==c.scoring_versions),
                     "geometry release")
                append("mesh_"+key,scores,family)
        else:
            need(row["three"] is None and row["all"] is None and row["readout"],"readout only")
            scores,family = c.P.readout(c.j,row["readout"],m.stamp,ref.stamp)
            for rep in ("gaussian","mesh_three","mesh_all"):
                fields = {}
                src = "gaussian" if rep=="gaussian" else "mesh"
                for region in ("whole","fg"):
                    for k2 in (*c.P.DEPTH,*(c.P.COLOR if src=="gaussian" else ())):
                        name = f"{src}.{region}.{k2}"
                        # The original reader intentionally omits +inf PSNR.
                        value = scores[rep].get(name,"+inf" if k2=="psnr" else None)
                        need(value is not None,"missing score "+name)
                        fields[region+"."+k2] = value
                append(rep,fields,family)
    return flat


def publish_controls(c,rows,models,spec,sel):
    flat = controls(c,rows,models)
    operation = c.a.operation
    csv_file = c.folder/(operation+".csv")
    columns = list(dict.fromkeys(key for r in flat for key in r))
    with csv_file.open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(flat)
    tab = c.d.ref(c.j,csv_file)
    print("TABLE179",csv_file,tab["sha256"],len(flat),flush=True)
    return dict(schema="r179.controls.1",verified=True,operation=operation,selection=sel,
                protocol="multi-fixed23" if operation=="geometry" else "visible-v1",
                drivers=c.drivers,r176=spec,runs=rows,table=tab)


def run(c):
    a,d = c.a,c.d
    selection = select(c)
    path = c.folder/"selection.json"
    h = d.publish(path,selection)
    print("SELECT179",path,h,"incomplete",len(selection["incomplete"]),flush=True)
    selected = d.ref(c.j,path,h)
    spec,cold = d.calibration(c)
    models,approved = validate(c,selection,spec,cold)
    rows = [dict(r,three=None,all=None,readout=None) for k,r in zip(keys(a),selection["models"]) if score(a,k)]
    if a.aux:
        index = dict(schema="r178.pairs.1",verified=True,drivers=c.drivers,r176=spec,runs=rows)
        need(not c.P.collect(c.j,index)[1],"missing auxiliary parent")
    if a.operation=="plan":
        print("PLAN179",len(models),"models",len(rows),"score targets",flush=True)
        return
    if a.operation=="geometry" or a.aux:
        for row in rows:
            n,N,v = row["scan"],row["N"],row["variant"]
            m = models[n,N,v]
            row["three"] = d.geometry(c,m,"three")
            row["all"] = d.geometry(c,m,"all") if m.s>3 else row["three"]
            if approved and n in DEV and v=="primary":
                need(all(approved[n,N][k]==row[k] for k in ("three","all")),"approved geometry changed")
            c.event("row_geometry",row)
    if a.operation=="readout":
        for row in rows:
            n,N,v = row["scan"],row["N"],row["variant"]
            m = models[n,N,v]
            row["readout"] = d.readout(c,m,models[n,3,"primary"] if N>3 else None)
            c.event("row_readout",row)
    if spec:
        c.P.cold(c.j,spec)
    need(select(c)==selection and c.P.fetch(c.j,selected)[1]==selection,"model selection changed")
    if a.expanded:
        c.ctx.x.gate(c.ctx,a.approval)
        primary = [r for r in selection["models"] if r["variant"]=="primary"]
        need(d.approved(c,dict(models=primary),spec)==approved,"approval changed")
    c.z.check_code(c.ctx)
    for p,h in c.code.values():
        d.checked(c.j,p,h)
    if c.archive:
        c.archive[0].verify_release(c.archive[1])
    if a.aux:
        combined,blocked = c.P.collect(c.j,index)
        need(not blocked and len(combined)==2*len(rows) and all(set(c.P.GEOMETRY)<=v.keys()
             for v in combined.values()) and (a.operation!="readout" or all(r["readout"] for r in rows)),
             "incomplete A/B/C/D comparison")
    else:
        index = publish_controls(c,rows,models,spec,selected)
    target = c.folder/"index.json"
    h = d.publish(target,index)
    need(c.P.read(target,h)==index,"index readback")
    print("INDEX179",target,h,index["schema"],len(rows),"models",flush=True)


def main(argv=None):
    a = parse(argv)
    v,j = (Path(os.environ[k]) for k in ("V","J"))
    need(__debug__ and sys.platform=="linux" and v.name=="VRLab" and v.is_absolute()
         and v==v.resolve(strict=True) and j.parent==v and safe(v,j).is_dir(),"Linux V/J")
    if a.archived:
        need(v.parts[:3]==("/","XYAIFS00","HOME"),"archive allocation")
    for k in ("HOME","TMPDIR","CUDA_CACHE_PATH","XDG_CACHE_HOME","TORCH_EXTENSIONS_DIR"):
        safe(j,Path(os.environ[k]))
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OPENCV_OPENCL_RUNTIME="disabled")
    if a.operation!="readout" or a.verify_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    folder = safe(j,j/f"out/R179/dispatch/{time.time_ns()}")
    folder.mkdir(parents=True,exist_ok=False)
    print("DISPATCH179",folder,flush=True)
    with (folder/"events.jsonl").open("x") as f:
        def event(stage,detail):
            print(json.dumps(dict(utc_ns=time.time_ns(),stage=stage,detail=detail),
                             sort_keys=True,allow_nan=False),file=f,flush=True)
        c = NS(j=j,a=a,cameras={},event=event,folder=folder)
        try:
            event("start",dict(args=list(sys.argv if argv is None else argv),driver=os.environ["DISPATCH179_SHA"]))
            install(c)
            run(c)
            event("done",dict(operation=a.operation))
        except BaseException:
            event("failed",traceback.format_exc())
            raise


if __name__=="__main__":
    main()
