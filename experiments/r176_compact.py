"""Sealed batch management of already scored derived PLY files only.

prepare (--progress PATH | --index PATH | --receipt PATH) --sha256 INPUT_SHA
        [--first 1 --count N] [--reserve-gib 4 --limit-mib 1024]
verify  --manifest ABSOLUTE_PREPARED_JSON --sha256 MANIFEST_SHA
release --manifest ABSOLUTE_PREPARED_JSON --sha256 MANIFEST_SHA --archive-only

All operations use the score lock. Release is Linux-only, no glob or directory
removal, no raw jobs, no new archive. Set COMPACT176_SHA, PACK2_176, PACK2_176_SHA,
the original pack2 variables and PAIRS178 for an R178 index. Run with -Bu.
"""
import argparse
from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import sys
import time
from types import ModuleType, SimpleNamespace as NS


HERE = Path(__file__).absolute()
PACK2 = "b592d3e58e2e2c034ed720ae9b6b1bbdae199db679c9656f80871a9b488f15d5"
PAIRS = "a450d31eef4f2e0e00baa43da036c925cf9d5f6fd68620775ac9c93e0c0405f1"
BENCH = "04a358ff3d604de0cf9099b92d0db935fc11a6c9dfb0f80c386cf161469ca957"
WORKER = "fed9013973f64d7ce5847b0e0c88fbf047a200140058c0c1611e41a856e0207a"
DRIVERS = dict(R177="470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537",
               R178="20f0efd3735bf0c243fa0248ecc46cdde0df48f4f93f880dd5c0385aba452560",
               R179="c5bc3dbdfc64bbf86d6178dba46596ed95a170814150cd706e803b25e3468bfd")
FORMAT = "r176.compact.1"
KEYS = ("mesh","s2d","d2s")


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root,path):
    p = Path(path)
    need(p.is_absolute() and root in p.parents and ".." not in p.parts and
         p.resolve()==p and not p.is_symlink(),("path",p))
    return p


def context():
    j,v = (Path(os.environ[k]) for k in ("J","V"))
    need(__debug__ and j.parent==v and v.name=="VRLab" and j.resolve(strict=True)==j and
         j.is_absolute() and (sys.platform=="linux" and v.parts[:3]==("/","XYAIFS00","HOME") or
         os.name=="nt" and j.drive.upper()=="D:" and "pointorder" in j.parts),"allocation")
    path = safe(j,os.environ["PACK2_176"])
    code = path.read_bytes()
    need(hashlib.sha256(code).hexdigest()==os.environ["PACK2_176_SHA"]==PACK2,"pack2")
    r = ModuleType("r176_pack2")
    r.__file__ = str(path)
    exec(compile(code,str(path),"exec"),vars(r))
    r.check(j,HERE,os.environ["COMPACT176_SHA"])
    api = r.reader(j)
    p,u = api.p,api.p.module(j)
    need(p.KEYS==KEYS and p.UNIFIED==p.sha(u.THIS),"pack layout")
    files = r.release(j)
    files.update({HERE:p.sha(HERE),u.THIS:p.UNIFIED})
    return NS(j=j,r=r,p=p,u=u,api=api,files=files,base=safe(j,j/"out/archives/r176/compact"))


def software(c):
    for path,pin in c.files.items():
        c.r.check(c.j,path,pin)
    return {str(path):h for path,h in c.files.items()}


def identity(s):
    need(stat.S_ISREG(s.st_mode) and s.st_nlink==1,"expected regular single-link PLY")
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def directory(p):
    s = p.lstat()
    need(stat.S_ISDIR(s.st_mode),"directory type")
    return [s.st_dev,s.st_ino]


@contextmanager
def exclusive(c,wait):
    path = safe(c.j,c.j/"logs/dtu-score.lock")
    if os.name=="nt":
        # The original pack accepts Windows only in the synthetic fixture tree.
        with c.p.lock(c.j,"pack",wait):
            c.guard = lambda: None
            try:
                yield
            finally:
                c.guard = None
        return
    import fcntl
    with path.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
        def check():
            s = os.fstat(f.fileno())
            need(stat.S_ISREG(s.st_mode) and os.path.samestat(s,safe(c.j,path).lstat()),"score lock replaced")
        check()
        c.guard = check
        try:
            yield
        finally:
            check()
            c.guard = None


def syncdir(folder):
    if os.name!="nt":
        fd = os.open(folder,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def seal(c,path,doc):
    """No replacement; interrupted writes cannot become trusted journal markers."""
    safe(c.base,path)
    b = c.p.canonical(doc)+b"\n"
    h = c.p.digest(b)
    if not path.exists():
        tmp = safe(path.parent,path.parent/f"write-{time.time_ns()}.tmp")
        with tmp.open("xb") as f:
            need(f.write(b)==len(b),"short journal write")
            c.p.flush(f)
        os.link(tmp,path)
        syncdir(path.parent)
    need(c.p.sha(path)==h,"conflicting journal or manifest")
    return h


def progress(c,path,q):
    p = c.p
    method,plan = q["method"],q["plan"]
    cohort = plan["cohort"]
    root = c.j/"out/R176"/cohort/"rescore"/method
    need(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,39}",cohort) and method in ("Pile","K5")
         and path.name=="progress.json" and path.parent.parent==root/"sessions" and
         re.fullmatch("[0-9]+",path.parent.name) and plan["driver"]==p.RESCORE
         and plan["benchmark"]==BENCH and plan["worker"]==WORKER and plan["unified"]==p.UNIFIED,
         "R176 progress path or plan")
    ids = p.SCANS if method=="Pile" else p.SIX
    seq = [f"scan{n}-r{r+1}" for r in range(3)
           for n in ids[r*(len(ids)//3):]+ids[:r*(len(ids)//3)]]
    done = [s["job"] for s in q["sources"]]
    num = q["cold_jobs"]
    need(type(num) is int and 0<len(done)==q["scored"]==len(q["scores"])<=num<=len(seq)==q["expected"]
         and done==[k for k in seq[:num] if k in done] and q["missing_cold"]==seq[num:]
         and q["unscored_cold"]==[k for k in seq[:num] if k not in done]
         and q["complete"] is (len(done)==len(seq)) and not (path.parent/"failure.json").exists(),
         "R176 job coverage")
    result = []
    for score,s in zip(q["scores"],q["sources"]):
        cp = safe(root,Path(s["score_receipt"]))
        need(cp==root/"jobs"/s["job"]/"complete.json","job receipt path")
        rec = p.read(cp,s["score_sha"])
        req = rec["request"]
        job = f"scan{req['scan']}-r{req['repeat']}"
        need(req["mode"]==method and req["rescore"]==plan and req["versions"]==q["versions"] and
             s==dict(job=job,**req["source"],score_receipt=str(cp),score_sha=s["score_sha"],
                     metrics_sha=rec["files"]["output/metrics.json"],
                     trace_sha=rec["files"]["output/dtueval-trace.json"]) and
             score==dict(scan=req["scan"],repeat=req["repeat"],mesh_sha=req["mesh_sha"],
                         cd_mm=rec["result"]["score"]["chamfer_mm"]),"R176 progress binding")
        result.append((cp,s["score_sha"]))
    return result


def geometry(c,path,q):
    need(path.name=="index.json" and path.parent.parent==c.j/"out/R178/dispatch"
         and re.fullmatch("[0-9]+",path.parent.name) and q["runs"] and
         all(r["readout"] is None and r["three"] and r["all"] for r in q["runs"]) and
         all(k in ("R177","R178") and DRIVERS[k]==v for k,v in q["drivers"].items()),
         "R178 final geometry index")
    script = safe(c.j,os.environ["PAIRS178"])
    P = c.r.load(c.j,script,PAIRS)
    c.files[script] = PAIRS
    rows,blocked = P.collect(c.j,q)
    need(not blocked and len(rows)==2*len(q["runs"]) and all(set(P.GEOMETRY)<=v.keys()
         for v in rows.values()),"incomplete geometry index")
    if q["r176"] is not None:
        P.cold(c.j,q["r176"])
    out = []
    for row in q["runs"]:
        alias = row["N"]==3 or row["variant"]=="aux"
        need((row["three"]==row["all"])==alias,"unexpected three/all alias")
        for name in (("three",) if alias else ("three","all")):
            ref = row[name]
            out.append((safe(c.j/"out",c.j/ref["file"]),ref["sha256"]))
    return out


def select(c,src):
    path = safe(c.j/"out",src["path"])
    h = c.p.pin(src["sha256"])
    q = c.p.read(path,h)
    kind = src["kind"]
    if kind=="progress":
        refs = progress(c,path,q)
    elif kind=="index":
        refs = geometry(c,path,q)
    else:
        need(kind=="receipt" and path.name=="complete.json","single receipt")
        refs = [(path,h)]
    total = len(refs)
    start,count = src["first"]-1,src["count"]
    end = total if count is None else start+count
    need(len(set(r for r,_ in refs))==len(set(t for _,t in refs))==total and
         0<=start<end<=total and c.p.sha(path)==h,"duplicate or out-of-range selection")
    return refs[start:end]


def upstream(c,x):
    """Rehash the immutable model lineage in addition to pack.layout's GT checks."""
    p,req = c.p,x.req
    source,method = req["source"],req["mode"]
    mesh = x.sources["mesh"]
    d = mesh.parent
    need(p.sha(mesh)==req["mesh_sha"],"source surface")
    if method=="multi":
        root = d.parent
        run,scene,arm,attempt = root.relative_to(c.j/"out").parts
        meta = safe(root,root/"complete.json")
        pin = p.sha(meta)
        model = p.read(meta,pin)
        cfg = model["config"]
        field_h = source["field"]
        verify = p.read(safe(d,d/"verification.json"),source["verification"])
        need(DRIVERS[run]==model["release"]["driver"] and cfg["scan"]==x.n and
             scene==f"scan{x.n}-n{cfg['N']}" and arm==cfg["variant"] and
             re.fullmatch(r"attempt-[0-9]+",attempt) and cfg["sources"]==req["views"]
             and model["proof"]==verify and verify["field_sha"]==verify["mesh"]["field"]==field_h,
             "multi model")
        for k,h in (("verification.json",source["verification"]),("field.json",field_h),
                    (mesh.name,req["mesh_sha"])):
            need(model["files"]["Pile/"+k]==h,"model file identity")
        item = verify["mesh"]["all" if mesh.name=="surface_all.ply" else "three"]
        need(item["path"]==str(mesh) and item["sha"]==req["mesh_sha"] and
             source["camera_ids"]==[t["camera"] for t in verify["mesh"]["sources"]],
             "multi mesh sources")
        lineage = dict(model=str(meta),sha256=pin)
    else:
        plan = req["rescore"]
        root = c.j/"out/R176"/plan["cohort"]
        key = f"scan{x.n}-r{req['repeat']}"
        attempt = mesh.parents[3]
        rec = attempt/"products"/key
        record = root/method/"cold/records"/(key+".json")
        need(plan["worker"]==WORKER and plan["benchmark"]==BENCH and
             plan["official"]==req["official"] and plan["evaluator"]==req["evaluator"]
             and (plan["seed"],plan["workers"])==(23,2) and
             p.sha(safe(root,root/"identity.json"))==plan["identity_sha"] and
             source["cold_attempt"]==str(attempt) and source["cold_record"]==str(record) and
             source["receipt"]==str(rec/"receipt.json"),"cold source paths")
        row = p.read(safe(root,record),source["record_sha"])
        cold = p.read(safe(rec,rec/"receipt.json"),source["receipt_sha"])
        status = p.read(safe(attempt,attempt/"status.json"),source["status_sha"])
        proof = p.read(safe(d,d/("verified.json" if method=="Pile" else "identity.json")),source["proof_sha"])
        field_h = source["field_sha"]
        need(row["data"]==cold and row["status_sha"]==source["status_sha"] and
             row["receipt_sha"]==source["receipt_sha"] and status["rc"]==row["rc"]==0 and
             status["jobs"]==[dict(scan=x.n,repeat=req["repeat"])] and
             cold["method"]==method and cold["scan"]==x.n and cold["repeat"]==req["repeat"] and
             cold["mode"]=="cold" and cold["mesh_sha"]==proof["mesh"]["sha"]==req["mesh_sha"]
             and cold["field_sha"]==proof["field"]["sha"]==field_h and
             p.sha(safe(rec,rec/"front.json"))==source["front_sha"] and
             p.sha(safe(d,d/"median.npz"))==cold["median_sha"]==source["median_sha"]
             and p.read(safe(x.wd,x.wd/"source.json"),x.r["files"]["source.json"])["cold"]==source,
             "cold model changed")
        lineage = dict(model=str(rec/"receipt.json"),sha256=source["receipt_sha"])
    field = p.read(safe(d,d/"field.json"),field_h)
    if method=="multi":
        need(field["format"]=="R177-SH3-v2" and field["camera_ids"]==source["camera_ids"]
             and len(set(source["camera_ids"]))==len(source["camera_ids"])==req["views"]
             and source["camera_ids"][:3]==[22,25,28] and
             field["request"].get("scan",x.n)==x.n,"field camera identity")
    else:
        need(proof["mesh"]["path"]==str(mesh) and proof["field"]["files"]==field["files"]
             and row["receipt"]==source["receipt"] and row["asset"]==str(d)
             and cold["on_disk"]==str(rec) and status["mode"]=="cold" and
             status["method"]==method and not status["errors"],"cold identity")
    need(field["files"]=={k:p.sha(safe(d,d/k)) for k in ("geometry.npz","angles.bin")}
         and field["count"]==req["views"]*504*672 and field["degree"]==3,"source field")
    return dict(lineage,field=field_h,sources=p.source_refs(x),truth=req["truth"])


def targets(c,x):
    out = safe(x.wd,x.wd/"output")
    expected = dict(mesh="mesh-in-dtu-mm.ply",s2d=f"vis_{x.n:03d}_s2d.ply",
                    d2s=f"vis_{x.n:03d}_d2s.ply")
    need(x.wd.parent==x.root and set(x.paths)==set(KEYS) and
         all(safe(out,x.paths[k])==out/name and x.names[k]=="output/"+name
             for k,name in expected.items()),"derived-only guard")
    return out


def present(path):
    try:
        return identity(path.lstat())
    except FileNotFoundError:
        return None


def restore_args(c,x,h,members):
    base = ["python","-Bu",os.environ["PACK2_176"],"restore","--receipt",str(x.receipt),
            "--sha256",x.stamp,"--archive-sha256",h]
    return {k:shlex.join(base+["--part",k,"--limit-mib",
                               str(max(1024,(members[k]["size"]+c.p.MIB-1)//c.p.MIB))]) for k in KEYS}


def audit(c,ref,prior=None,prepare=None):
    """Recompute every binding. No release target ever comes from a manifest path."""
    p = c.p
    cp,h = ref
    c.guard()
    x = p.layout(c.j,c.u,cp,h)
    out = targets(c,x)
    model = upstream(c,x)
    before = {k:present(f) for k,f in x.paths.items()}
    if all(before.values()):
        need(c.u.verify_folder(x.root,x.r,x.req)==x.r["result"],"native whole-file verifier")
    if prepare is not None:
        need(all(before.values()) or not any(before.values()),"partial originals; finish earlier batch first")
        if not x.cp.exists():
            need(all(before.values()),"cannot prepare missing originals")
            room = min(prepare.limit_mib*p.MIB,shutil.disk_usage(c.j).free-int(prepare.reserve_gib*(1<<30)))
            need(room>=p.MIB,"disk budget")
            a,q = c.api.pack(x,prepare.level,room)
        else:
            a = p.sha(x.cp)
            _,q = c.api.inspect(x,x.cp,a)
    else:
        a = p.pin(prior["archive_sha256"])
        need(prior["archive"]==str(x.cp) and prior["receipt"]==str(cp) and prior["receipt_sha256"]==h,
             "changed selection")
        _,q = c.api.inspect(x,x.cp,a)
    members = {}
    for k in KEYS:
        e = q["entries"][k]
        cur = before[k]
        original = cur if prior is None else prior["members"][k]["stat"]
        need(e["original_sha256"]==x.hashes[k] and (original is None or
             e["original_bytes"]==original[2]) and cur==present(x.paths[k]) and
             (cur is None or cur==original),"changed live PLY")
        members[k] = dict(name=x.names[k],sha256=x.hashes[k],size=e["original_bytes"],
                          stat=original,compressed=e["bytes"],blob_sha=e["sha256"])
    restored = restore_args(c,x,a,members)
    item = dict(receipt=str(cp),receipt_sha256=h,archive=str(x.cp),archive_sha256=a,
                schema=q["schema"],scan=x.n,source=model,output=directory(out),members=members,
                restore=restored)
    need(prior is None or prior==item,"prepared evidence differs")
    need(all(t["stat"] is None for t in members.values()) or all(t["stat"] for t in members.values()),
         "partial original selection")
    p.twin(x)
    return x,item


def distinct(c,items):
    paths,ids,dirs = set(),set(),set()
    for row in items:
        key = tuple(row["output"])
        need(key not in dirs,"shared output directory")
        dirs.add(key)
        for t in row["members"].values():
            path = (row["receipt"],t["name"])
            need(path not in paths,"duplicate PLY path")
            paths.add(path)
            if t["stat"] is not None:
                ino = tuple(t["stat"][:2])
                need(ino not in ids,"duplicate PLY identity")
                ids.add(ino)


def prepare(c,a):
    kind = next(k for k in ("progress","index","receipt") if getattr(a,k) is not None)
    src = dict(kind=kind,path=str(getattr(a,kind)),sha256=a.sha256,first=a.first,count=a.count)
    refs = select(c,src)
    files = software(c)
    folder = safe(c.base,c.base/f"batch-{time.time_ns()}")
    folder.mkdir(parents=True,exist_ok=False)
    syncdir(folder.parent)
    print("PREPARING176",folder,len(refs),flush=True)
    items = []
    for i,ref in enumerate(refs,1):
        x,item = audit(c,ref,prepare=a)
        items.append(item)
        seal(c,folder/f"item-{i}.json",item)
        print("PREPARED_ITEM176",i,x.stamp,item["archive_sha256"],item["schema"],flush=True)
    distinct(c,items)
    need(refs==select(c,src) and software(c)==files,"source or deployment changed")
    total = sum(t["size"] for row in items for t in row["members"].values() if t["stat"])
    doc = dict(schema=FORMAT,folder=str(folder),source=src,programs=files,items=items,
               eligible_original_bytes=total)
    target = folder/"prepared.json"
    h = seal(c,target,doc)
    need(c.p.read(target,h)==doc,"prepared manifest readback")
    print("PREPARED176",target,h,len(items),total,flush=True)
    return target,h


def intent(batch,i,item,k):
    return dict(schema=FORMAT,batch=batch.h,index=i,part=k,receipt_sha256=item["receipt_sha256"],
                archive_sha256=item["archive_sha256"],member=item["members"][k],
                restore=item["restore"][k])


def check_state(c,batch,i,x,item,k):
    path = x.paths[k]
    now = present(path)
    old = item["members"][k]["stat"]
    start = safe(batch.d,batch.d/f"intent-{i}-{k}.json")
    finish = safe(batch.d,batch.d/f"done-{i}-{k}.json")
    event = intent(batch,i,item,k)
    for f in (start,finish):
        if f.exists():
            need(old is not None and c.p.read(f)==event and start.exists(),"unexpected journal entry")
    if now is None:
        need(old is None or start.exists(),"missing without a sealed release intent")
    else:
        need(now==old and not finish.exists(),"restored or replaced member")
    return now,start,finish,event


def receipt_proof(batch,i,item,x):
    return dict(batch=batch.h,index=i,receipt_sha256=x.stamp,
                archive_sha256=item["archive_sha256"],hashes=x.hashes,data_down=x.down)


def batch_proof(batch):
    return dict(batch=batch.h,receipts=[t["receipt_sha256"] for t in batch.items],
                verified_archive_only=True,eligible_original_bytes=batch.doc["eligible_original_bytes"])


def load_batch(c,path,h):
    d = safe(c.base,path).parent
    need(path.name=="prepared.json" and d.parent==c.base and re.fullmatch("batch-[0-9]+",d.name),
         "prepared manifest path")
    q = c.p.read(path,c.p.pin(h))
    refs = select(c,q["source"])
    items = q["items"]
    need(q["schema"]==FORMAT and q["folder"]==str(d) and q["programs"]==software(c)
         and len(refs)==len(items)>0 and q["eligible_original_bytes"]==
         sum(t["size"] for row in items for t in row["members"].values() if t["stat"]),"batch identity")
    distinct(c,items)
    batch = NS(path=path,d=d,h=h,doc=q,refs=refs,items=items)
    released = safe(d,d/"released.json")
    if released.exists():
        need(c.p.read(released)==batch_proof(batch),"release log differs")
    for i,(ref,item) in enumerate(zip(refs,items),1):
        need(c.p.read(safe(d,d/f"item-{i}.json"))==item,"batch item seal")
        x,_ = audit(c,ref,prior=item)
        proof = safe(d,d/f"verified-{i}.json")
        need(not released.exists() or proof.exists(),"release without receipt proof")
        if proof.exists():
            need(c.p.read(proof)==receipt_proof(batch,i,item,x),"post-check log differs")
        for key in KEYS:
            now,_,finish,event = check_state(c,batch,i,x,item,key)
            need(not proof.exists() or now is None and
                 (event["member"]["stat"] is None or finish.exists()),"incomplete release journal")
        print("CHECKED176",i,len(items),x.stamp,item["archive_sha256"],flush=True)
    need(c.p.sha(path)==h and refs==select(c,q["source"]) and q["programs"]==software(c),
         "batch changed during audit")
    return batch


def unlink_member(c,batch,x,item,k):
    """One pre-authorized, exact derived name, held directory and regular file."""
    need(sys.platform=="linux" and k in KEYS and c.guard is not None,"Linux release required")
    p = c.p
    out = targets(c,x)
    file = x.paths[k]
    meta = item["members"][k]
    expected = meta["stat"]
    flags = os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC
    dfd = os.open(out,flags|os.O_DIRECTORY)
    try:
        ds = os.fstat(dfd)
        need(stat.S_ISDIR(ds.st_mode) and item["output"]==[ds.st_dev,ds.st_ino],"output replaced")
        fd = os.open(file.name,flags|os.O_NONBLOCK,dir_fd=dfd)
        with os.fdopen(fd,"rb") as f:
            need(identity(os.fstat(fd))==expected and meta["sha256"]==x.hashes[k] and
                 hashlib.file_digest(f,"sha256").hexdigest()==x.hashes[k],"native bytes changed")
            c.guard()
            p.twin(x)
            need(p.sha(batch.path)==batch.h and p.sha(x.cp)==item["archive_sha256"]
                 and targets(c,x)==out and directory(out)==item["output"] and
                 identity(os.fstat(fd))==expected==identity(os.stat(file.name,dir_fd=dfd,follow_symlinks=False)),
                 "last-moment name or content change")
            os.unlink(file.name,dir_fd=dfd)
        os.fsync(dfd)
    finally:
        os.close(dfd)
    need(present(file) is None and directory(out)==item["output"],"removal or directory changed")


def release(c,path,pin,archive_only):
    """Resume from existing per-file commit intents only; re-decode every receipt."""
    need(sys.platform=="linux" and archive_only is True and c.guard is not None,
         "explicit Linux release only")
    p = c.p
    batch = load_batch(c,path,p.pin(pin))
    total = 0
    for i,(ref,item) in enumerate(zip(batch.refs,batch.items),1):
        c.guard()
        need(software(c)==batch.doc["programs"] and p.sha(batch.path)==batch.h and
             p.sha(Path(batch.doc["source"]["path"]))==batch.doc["source"]["sha256"],"batch drift")
        x = p.layout(c.j,c.u,*ref)
        need(str(x.cp)==item["archive"] and item["source"]==upstream(c,x) and
             directory(targets(c,x))==item["output"],"upstream changed")
        q = p.read(x.cp,item["archive_sha256"])
        folder = safe(x.cp.parent,q["attempt"])
        need(p.sha(safe(folder,folder/"complete.json"))==item["archive_sha256"],"archive twin")
        for k in KEYS:
            blob = safe(folder,folder/(k+".bin"))
            need(p.sha(blob)==q["entries"][k]["sha256"]==item["members"][k]["blob_sha"],"blob changed")
        syncdir(folder)
        syncdir(x.cp.parent)
        for k in KEYS:
            now,start,finish,event = check_state(c,batch,i,x,item,k)
            if event["member"]["stat"] is None:
                continue
            if now is not None:
                seal(c,start,event)
                print("INTENT176",start,event["restore"],flush=True)
                unlink_member(c,batch,x,item,k)
                total += now[2]
            need(present(x.paths[k]) is None,"still live")
            seal(c,finish,event)
        post,_ = audit(c,ref,prior=item)
        need(all(present(f) is None for f in post.paths.values()),"unexpected live derivative")
        seal(c,batch.d/f"verified-{i}.json",receipt_proof(batch,i,item,x))
        print("ARCHIVE_ONLY176",i,len(batch.items),x.stamp,flush=True)
    need(p.sha(batch.path)==batch.h and batch.refs==select(c,batch.doc["source"]) and
         software(c)==batch.doc["programs"],"final source check")
    out = batch.d/"released.json"
    h = seal(c,out,batch_proof(batch))
    print("RELEASED176",out,h,"new_logical_bytes_this_run",total,flush=True)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    commands = p.add_subparsers(dest="action",required=True)
    for op in ("prepare","verify","release"):
        q = commands.add_parser(op,allow_abbrev=False)
        q.add_argument("--sha256",required=True)
        q.add_argument("--wait",action="store_true")
        if op=="prepare":
            src = q.add_mutually_exclusive_group(required=True)
            for k in ("index","receipt","progress"):
                src.add_argument("--"+k,type=Path)
            q.add_argument("--first",type=int,default=1,help="one-based in unique receipt order")
            q.add_argument("--count",type=int)
            q.add_argument("--level",type=int,choices=range(1,10),default=1)
            q.add_argument("--reserve-gib",type=float,default=4.)
            q.add_argument("--limit-mib",type=int,default=1024,help="per new archive")
        else:
            q.add_argument("--manifest",type=Path,required=True)
        if op=="release":
            q.add_argument("--archive-only",action="store_true",required=True)
    a = p.parse_args(argv)
    if a.action=="prepare":
        need(math.isfinite(a.reserve_gib) and a.reserve_gib>=0 and a.limit_mib>0,"space budget")
    return a


def main(argv=None):
    a = parse(argv)
    c = context()
    with exclusive(c,a.wait):
        if a.action=="prepare":
            prepare(c,a)
        elif a.action=="release":
            release(c,a.manifest,a.sha256,a.archive_only)
        else:
            batch = load_batch(c,a.manifest,c.p.pin(a.sha256))
            print("VERIFIEDCOMPACT176",batch.path,batch.h,len(batch.items),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("COMPACT176 REJECT",type(exc).__name__,str(exc),file=sys.stderr,flush=True)
        sys.exit(2)
