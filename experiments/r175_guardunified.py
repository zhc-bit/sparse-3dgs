"""R175 guarded D2. Independent CPU evaluation of the original normalised fuse_post.

audit | run [--scans 24 37] | verify [--report PATH --report-sha H]
restore --scans 24 --receipt-sha H

Run under the original A800 J with the guardviews audit environment. Also set
GUARDUNIFIED175_SHA, UNIFIED175, EVAL175, COMPARE175, REF175, PACK176 and
POINTORDER176. No GPU builds, held images, author scoring or training.
"""
import argparse
from contextlib import contextmanager
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
GUARD = "df3c8e8d755c80fd5ac75185a0ce0c58b135fe79e39e6240516fe12ea639ff78"
AUDIT = "fb150842fbd4f44e3020f1a53ad097999b33b9fbd2a6b955a0f3949568bcf3c8"
SOURCE = "r174-2918555-g1/out/R175/guardreport/1798558556868497571/manifest.json"
COMPARE = "63a0c44d064a8096c0c7f5bca122ffaa61a4028afc7035d38b4b390a82fe15f1"
PACK = "e80eb9b61739c33b69170b091ddc29fef47a32120978c72ad578d92b558af70b"
ORDER = "9e2136101d747ccca15b2f9e37f4d6f566a459a52ed7beb6159093c1e0166ae1"
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
SCHEMA = "r175.guardunified.1"
PARTS = ("d2s","s2d")
GIB = 1 << 30


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def setup():
    v,j = (Path(os.environ[k]) for k in ("V","J"))
    path = Path(os.environ["GUARDVIEWS175"])
    need(__debug__ and j.parent==v and v.name=="VRLab" and j.name=="r173-2915348" and
         j.is_absolute() and j.resolve(strict=True)==j and j in path.parents and path.resolve()==path and
         j in HERE.parents and HERE.resolve()==HERE and sys.byteorder=="little" and
         ((sys.platform=="linux" and v.parts[:3]==("/","XYAIFS00","HOME")) or
          (os.name=="nt" and v.drive.upper()=="D:" and "guardunified" in v.parts)),"A800 allocation")
    for p,h in ((path,GUARD),(HERE,os.environ["GUARDUNIFIED175_SHA"])):
        need(hashlib.sha256(p.read_bytes()).hexdigest()==h,("script",p))
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==GUARD==os.environ["GUARDVIEWS175_SHA"],"guardviews")
    t = ModuleType(path.stem)
    t.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),vars(t))
    c = t.setup()
    c.t = t
    c.dest = t.safe(j,j/"out/R175/guardunified")
    c.codes[HERE] = os.environ["GUARDUNIFIED175_SHA"]
    def dep(key,h):
        file = Path(os.environ[key])
        c.codes[file] = h
        return t.load(j,file,h)
    c.u = dep("UNIFIED175",UNIFIED)
    c.comp = dep("COMPARE175",COMPARE)
    c.o = dep("OREAD",c.u.OFFICIAL)
    c.p = dep("PACK176",PACK)
    c.order = dep("POINTORDER176",ORDER)
    c.eval = t.safe(j,Path(os.environ["EVAL175"]))
    c.codes[c.eval] = c.u.EVALUATOR
    c.ref = t.safe(j,Path(os.environ.get("REF175") or os.environ["REFERENCE175"]))
    c.codes[c.ref] = c.comp.REF
    c.reference = c.comp.read(c.ref,c.comp.REF)
    need(c.comp.UNIFIED==c.p.UNIFIED==UNIFIED and c.comp.OREAD==c.B.OREAD==c.u.OFFICIAL
         and c.u.EVALUATOR==c.order.EVAL and c.u.SEED==23 and c.u.WORKERS==2 and
         c.u.VIEWS==[22,25,28] and c.order.PACK==PACK and c.t.ORDER==list(c.o.ORDER) and
         c.reference["format"]=="r175-reference-v1" and
         [r["n"] for r in c.reference["rows"]]==t.ORDER,"method pins")
    # Extend just the old evidence file inventory and verifier's DP branch.
    # Historical camera(), units(), scaled(), measure() and evaluate() stay untouched.
    modes = (*c.u.DP,"D2")
    c.files = t.bind(c.u.files,DP=modes)
    c.verify = t.bind(c.u.verify_folder,DP=modes,files=c.files)
    integrity(c)
    return c


def integrity(c):
    for p,h in c.codes.items():
        c.t.raw(c.j,p,h)
    need(c.B.file_sha(c.t.safe(c.v,c.v/SOURCE))==AUDIT,"D2 snapshot")


def validate(c,a):
    t = c.t
    need(a.audit==c.v/SOURCE and a.audit_sha==AUDIT,"only the reviewed D2 cohort")
    c.review = t.reviewed(c,a)
    c.anchor = t.device_anchor(c)
    c.data = t.safe(c.j,c.j/"data/dtu_mesh_eval")
    c.expected = {}
    for n in t.ORDER:
        c.expected[n] = evidence(c,n)
    print("ELIGIBLE_GU175",AUDIT,len(c.expected),"finite D2 native meshes",flush=True)


def evidence(c,n):
    t,u,o = c.t,c.u,c.o
    r = c.review.rows[n]
    ctx = c.review.groups[r["job"]]
    item = t.field(c,c.review,NS(o=o,anchor=c.anchor),r)
    mesh = t.safe(ctx.root,Path(r["attempt"])/"model/train/ours_10000/fuse_post.ply")
    need(str(mesh)==r["mesh"]["path"] and ctx.a.MESH=="train/ours_10000/fuse_post.ply",
         ("postprocessed mesh",n))
    info = o.ply(mesh,"mesh")
    need(not info["bad"] and info["faces"]>0 and
         all(info[k]==r["mesh"][k] for k in ("path","sha256","vertices","faces","bad","columns")),
         ("native mesh",n))
    cam = f"data/small_overlap/scan{n}/cameras.npz"
    pin = u.sha(t.safe(c.j,c.j/cam))
    release = item["source"]
    truth = o.gt_signature(c.j,n)
    need(u.sha(t.safe(ctx.j,ctx.j/cam))==pin and (release,truth)==o.DATA[n] and
         o.data_signature(r["truth"])==truth and item["receipt"]==r["receipt"],
         ("A800 and V100 calibration, source or truth",n))
    return dict(model=item,post=info,camera_file=pin,release=release,truth=truth)


def original(c,n):
    """Read, never manufacture, the same source identities as the completed group."""
    t,u = c.t,c.u
    integrity(c)
    e = evidence(c,n)
    need(e==c.expected[n],"changed scene")
    versions = u.versions(True)
    mat = u.camera(c.j,n)
    mesh = e["post"]
    path = Path(mesh["path"])
    check = u.units(path,c.data,n,mat)
    need(check["vertices"]==mesh["vertices"] and check["faces"]==mesh["faces"],"scale readback")
    req = dict(mode="D2",scan=n,views=3,source=e["model"],mesh=str(path),mesh_sha=mesh["sha256"],
               release=e["release"],truth=e["truth"],official=u.OFFICIAL,evaluator=u.EVALUATOR,
               seed=u.SEED,workers=u.WORKERS,versions=versions,program=UNIFIED,scale_mat=mat.tolist(),
               controller=c.codes[HERE],camera_file=e["camera_file"],guardreport=AUDIT)
    source = dict(mesh=mesh,unit_check=check,provenance=c.review.rows[n])
    return NS(n=n,req=req,src=path,mat=mat,source=source,root=t.safe(c.dest,c.dest/f"scan{n}"))


def space(c,a,extra=0):
    need(shutil.disk_usage(c.j).free>=math.ceil(a.reserve_gib*GIB)+extra,"insufficient free bytes")


def used(c):
    total = 0
    if c.dest.exists():
        for f in c.dest.rglob("*"):
            c.t.safe(c.dest,f)
            if f.is_file():
                total += f.stat().st_size
    return total


def forecast(c,mesh,n):
    """Conservative preflight for this score's PLY payload, not a scheduler quota query."""
    import numpy as np
    import open3d as o
    a = o.io.read_triangle_mesh(str(mesh))
    x = np.asarray(a.vertices)*1000.
    faces = np.asarray(a.triangles)
    upper = len(x)
    for i in range(0,len(faces),65536):
        v = x[faces[i:i+65536]]
        b,d = v[:,1]-v[:,0],v[:,2]-v[:,0]
        area = np.linalg.norm(np.cross(b,d),axis=1)
        take = area>0
        l,m = np.linalg.norm(b[take],axis=1),np.linalg.norm(d[take],axis=1)
        step = .2*np.sqrt(l*m/area[take])
        upper += math.ceil(float(((l/step+2)*(m/step+2)).sum()))
    truth = c.data/f"Points/stl/stl{n:03d}_total.ply"
    return int(34*upper+3*truth.stat().st_size+2*mesh.stat().st_size+(128<<20))


def point_replay(c,x,count):
    """The original DP mesh may contain normals/RGB. Read XYZ and faces as eval.py did."""
    import numpy as np
    import open3d as o
    path = x.mm
    need(c.u.sha(path)==x.r["files"]["output/mesh-in-dtu-mm.ply"],"metric mesh")
    mesh = o.io.read_triangle_mesh(str(path))
    v,f = np.asarray(mesh.vertices),np.asarray(mesh.triangles)
    need(v.dtype==np.dtype("<f8") and np.isfinite(v).all() and 0<len(v)<=count and
         f.shape[1:]==(3,) and f.min()>=0 and f.max()<len(v),"metric vertices")
    raw = np.empty((count,3),"<f8")
    raw[:len(v)] = v
    offset = len(v)
    for start in range(0,len(f),c.p.BLOCK):
        offset = c.order.sample_block(raw,offset,v,f[start:start+c.p.BLOCK])
    need(offset==count and c.u.sha(path)==x.r["files"]["output/mesh-in-dtu-mm.ply"],"raw point count")
    order = np.arange(count,dtype="<u4")
    np.random.default_rng(23).shuffle(order,axis=0)
    return raw,order


def archive_context(c,s,wd,native_sha):
    p = c.p
    cp = c.t.safe(wd,wd/"complete.json")
    r = p.read(cp,native_sha)
    need(r["attempt"]==str(wd) and r["request"]==s.req and set(r["files"])==set(c.files(s.req)),
         "native receipt or request")
    names = {k:f"output/vis_{s.n:03d}_{k}.ply" for k in PARTS}
    for name in r["files"]:
        c.t.safe(wd,wd/name)
    trace = p.read(wd/"output/dtueval-trace.json",r["files"]["output/dtueval-trace.json"])
    # The score input SHA is the converted world mesh, while the published
    # request keeps the unmodified native input SHA. Bind and check both.
    world = wd/"world.ply"
    need(str(world)==r["result"]["world"] and c.u.sha(world)==r["result"]["world_sha"]
         ==r["files"]["world.ply"]==trace["inputs"]["mesh"] and
         c.u.sha(s.src)==s.req["mesh_sha"],"native and world")
    score_req = dict(s.req,mesh=str(world),mesh_sha=r["files"]["world.ply"])
    x = NS(j=c.j,wd=wd,n=s.n,req=score_req,r=r,receipt=c.t.safe(wd,wd/"native.json"),stamp=native_sha,
           names=names,paths={k:wd/name for k,name in names.items()},
           hashes={k:r["files"][name] for k,name in names.items()},down=trace["data_down"],
           mm=wd/"output/mesh-in-dtu-mm.ply",sources={"s2d":c.data/f"Points/stl/stl{s.n:03d}_total.ply"},
           d=c.t.safe(wd,wd/"lossless"))
    p.twin(x)
    # Same frozen point-order codec. Only the input mesh reader differs for
    # original DP-GS PLYs that carry optional normals and vertex colours.
    def replay(pack,case,count,folder,mesh_entry):
        need(pack is p and case is x and folder==x.d and mesh_entry is None,"replay scope")
        return point_replay(c,x,count)
    x.encode = c.t.bind(c.order.encode,replay=replay)
    x.decode = c.t.bind(c.order.decode,replay=replay)
    x.limits = c.order.protocol(p,x,8192)
    return x


def compress(c,x,budget):
    p = c.p
    x.d.mkdir()
    path = x.d/"d2s.bin"
    with path.open("xb") as stream:
        a = x.encode(p,x,x.d,stream,1,budget,None,x.limits)
        p.flush(stream)
    b = p.write_blob(x,"s2d",x.d/"s2d.bin",1,budget-a["bytes"])
    return dict(d2s=a,s2d=b)


def decode(c,x,k,entry,writer=None):
    p = c.p
    path = c.t.safe(x.d,x.d/(k+".bin"))
    need(path.stat().st_size==entry["bytes"] and entry["original_sha256"]==x.hashes[k],"archive bytes")
    if k=="s2d":
        return p.recover(x,k,x.d,entry,writer)
    need(k=="d2s","unexpected part")
    with p.stable(path) as f:
        return x.decode(p,x,x.d,f,entry,writer,None,x.limits)


def verify_one(c,s,wd,seal,restore=None):
    need(c.t.safe(s.root,wd).parent==s.root and re.fullmatch(r"attempt-\d+",wd.name)
         and seal["schema"]==SCHEMA and seal["scan"]==s.n and seal["attempt"]==str(wd)
         and seal["controller"]==c.codes[HERE] and seal["audit"]==AUDIT
         and seal["codecs"]==[ORDER,PACK] and set(seal["archive"])==set(PARTS),"score identity")
    x = archive_context(c,s,wd,seal["native"])
    u,p = c.u,c.p
    need(p.read(wd/"source.json",x.r["files"]["source.json"])==s.source,"model evidence")
    coord = p.read(wd/"coordinates.json",x.r["files"]["coordinates.json"])
    need(coord["sha"]==x.r["files"]["world.ply"] and coord["intermediate"]==x.r["files"]["author-mm.ply"]
         and coord["conversion"]=="R170 normalized -> float32 mm -> world metres"
         and coord["world_check"]==u.units(wd/"world.ply",c.data,s.n)
         and coord["max_error_mm"]<1e-8 and coord["trimesh"]==s.req["versions"]["trimesh"],
         "coordinate evidence")
    paths = {path:k for k,path in x.paths.items()}
    used = set()
    need({q.name for q in x.d.iterdir()}=={"s2d.bin","d2s.bin"},"archive contents")
    def read_sha(path):
        if path not in paths:
            return u.sha(path)
        k = paths[path]
        need(k not in used,"duplicate part")
        entry = seal["archive"][k]
        if restore is None:
            h = decode(c,x,k,entry)
        else:
            dest = c.t.safe(restore,restore/path.name)
            with dest.open("xb") as writer:
                h = decode(c,x,k,entry,writer)
                p.flush(writer)
            need(p.sha(dest)==h,"restored SHA")
        need(h==x.hashes[k] and (not path.exists() or p.sha(path)==h),"archive or live point cloud")
        used.add(k)
        return h
    result = c.t.bind(c.verify,sha=read_sha)(s.root,x.r,s.req)
    need(used==set(PARTS),"partial verification")
    values = c.comp.verify_metrics(c.o,u,s.n,s.req,wd,result)
    p.twin(x)
    return x,values


def identity(st):
    need(stat.S_ISREG(st.st_mode) and st.st_nlink==1,"expected regular, single-link new file")
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]


def sync(folder):
    if sys.platform=="linux":
        d = os.open(folder,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            os.fsync(d)
        finally:
            os.close(d)


def omit_fresh(c,x,seal,initial):
    """Only called on the same process's new output after full decoding. No old-file cleanup."""
    need(sys.platform=="linux" and c.guard is not None and not (x.wd.parent/"complete.json").exists(),
         "Linux private attempt only")
    root = c.t.safe(c.dest,x.wd/"output")
    fd = os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        for k in PARTS:
            path = c.t.safe(root,x.paths[k])
            need(path==root/f"vis_{x.n:03d}_{k}.ply" and
                 c.u.sha(c.t.safe(x.d,x.d/(k+".bin")))==seal["archive"][k]["sha256"] and
                 c.p.read(c.t.safe(x.wd,x.wd/"ready.json"))==seal,"private output evidence")
            with os.fdopen(os.open(path.name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd),"rb") as f:
                need(identity(os.fstat(f.fileno()))==initial[k] and
                     hashlib.file_digest(f,"sha256").hexdigest()==x.hashes[k],"live file changed")
                c.guard()
                c.p.twin(x)
                need(os.path.samestat(root.lstat(),os.fstat(fd)) and
                     identity(os.stat(path.name,dir_fd=fd,follow_symlinks=False))==initial[k]
                     ==identity(os.fstat(f.fileno())),"last-moment output change")
                os.unlink(path.name,dir_fd=fd)
            os.fsync(fd)
    finally:
        os.close(fd)
    need(not any(q.exists() or q.is_symlink() for q in x.paths.values()),"unexpected live cloud")


def fresh(c,a,s):
    u,t = c.u,c.t
    start = time.monotonic()
    occupied = used(c)
    available = math.floor(a.limit_gib*GIB)-occupied
    hint = 3*s.src.stat().st_size+(16<<20)
    need(available>hint,("retained data budget",occupied,available,hint))
    space(c,a,2*GIB)
    wd = t.safe(s.root,s.root/f"attempt-{time.time_ns()}")
    wd.mkdir(parents=True,exist_ok=False)
    print("ATTEMPT_GU175",s.n,wd,"retained_before",occupied,flush=True)
    u.write_json(wd/"request.json",s.req)
    u.write_json(wd/"source.json",s.source)
    world,coords = u.scaled(s.src,wd,s.mat)
    coords.update(conversion="R170 normalized -> float32 mm -> world metres",
                  world_check=u.units(world,c.data,s.n))
    u.write_json(wd/"coordinates.json",coords)
    forecast_bytes = forecast(c,world,s.n)
    print("FORECAST_GU175",s.n,forecast_bytes,flush=True)
    space(c,a,forecast_bytes)
    begin = time.monotonic()
    score,risk = u.measure(world,c.data,c.eval,s.n,wd/"output",s.req["versions"])
    elapsed = time.monotonic()-begin
    result = dict(reference=str(wd/"output"),world=str(world),world_sha=coords["sha"],
                  score=score,row=risk,evaluation_seconds=elapsed,seconds_before_publish=time.monotonic()-start)
    u.write_json(wd/"result.json",result)
    files = {name:u.sha(t.safe(wd,wd/name)) for name in c.files(s.req)}
    native = dict(attempt=str(wd),request=s.req,result=result,files=files)
    need(c.verify(s.root,native,s.req)==result,"whole raw native evaluation")
    c.comp.verify_metrics(c.o,u,s.n,s.req,wd,result)
    h = c.B.save(wd/"complete.json",native)
    os.link(wd/"complete.json",wd/"native.json")
    x = archive_context(c,s,wd,h)
    initial = {k:identity(f.lstat()) for k,f in x.paths.items()}
    raw_bytes = sum(m[2] for m in initial.values())
    print("MEASURED_GU175",s.n,"seconds",elapsed,"native",h,"vis_bytes",raw_bytes,flush=True)
    space(c,a,raw_bytes//2+(16<<20))
    # Do not abandon an expensive completed score just because the final
    # footprint will cross a soft stop. Finish its archive, then stop the batch.
    entries = compress(c,x,raw_bytes+(16<<20))
    seal = dict(schema=SCHEMA,controller=c.codes[HERE],codecs=[ORDER,PACK],attempt=str(wd),
                audit=AUDIT,scan=s.n,native=h,archive=entries,original_vis_bytes=raw_bytes)
    verify_one(c,s,wd,seal)
    need(original(c,s.n).req==s.req,"source changed during scoring")
    c.B.save(wd/"ready.json",seal)
    sync(x.d)
    sync(wd)
    sync(s.root)
    print("LOSSLESS_GU175",s.n,raw_bytes,sum(z["bytes"] for z in entries.values()),flush=True)
    omit_fresh(c,x,seal,initial)
    return wd,seal


def job(c,a,n):
    """Use each score once. A previous staged archive is verified, never cleaned up."""
    s = original(c,n)
    root = s.root
    cp = c.t.safe(root,root/"complete.json")
    sealed = cp.exists()
    if sealed:
        doc = c.p.read(cp,a.receipt_sha)
        wd = c.t.safe(root,Path(doc["attempt"]))
    else:
        need(a.operation=="run",("not scored",n))
        pending = [c.t.safe(root,p) for p in root.glob("attempt-*/ready.json")]
        need(len(pending)<=1,"multiple archived attempts")
        if pending:
            wd,doc = pending[0].parent,c.p.read(pending[0])
        else:
            wd,doc = fresh(c,a,s)
    staged = c.t.safe(wd,wd/"ready.json")
    stamp = c.p.sha(staged)
    need(c.p.read(staged,stamp)==doc,"attempt seal")
    dest = None
    if a.operation=="restore":
        need(sealed and stamp==a.receipt_sha,"exact restore receipt")
        space(c,a,sum(z["original_bytes"] for z in doc["archive"].values()))
        dest = c.t.safe(c.dest,c.dest/f"restore/scan{n}-{time.time_ns()}")
        dest.mkdir(parents=True)
    x,values = verify_one(c,s,wd,doc,dest)
    need(doc["original_vis_bytes"]==sum(e["original_bytes"] for e in doc["archive"].values()),
         "point cloud accounting")
    c.guard()
    if not sealed:
        os.link(staged,cp)
        sync(root)
    need(c.p.sha(cp)==stamp==c.p.sha(staged),"published receipt")
    if dest:
        c.B.save(dest/"restored.json",dict(source=stamp,hashes=x.hashes))
        print("RESTORED_GU175",n,dest,flush=True)
    old = [k for k,p in x.paths.items() if p.exists()]
    print("VERIFIED_GU175",n,values,cp,stamp,"live",old,flush=True)
    return dict(n=n,D2=values,receipt=str(cp),sha256=stamp,native=doc["native"],versions=s.req["versions"],
                mesh=s.req["mesh_sha"],world=x.r["result"]["world_sha"],camera=s.req["camera_file"],
                audit_receipt=s.req["source"]["receipt"],field=s.req["source"]["field"],
                job=s.req["source"]["training_job"],metrics=x.r["files"]["output/metrics.json"],
                trace=x.r["files"]["output/dtueval-trace.json"],risk=x.r["files"]["output/risk.json"],
                seconds=x.r["result"]["evaluation_seconds"],down=x.down,keep=old)


@contextmanager
def locked(c,wait):
    import fcntl
    p = c.t.safe(c.j,c.j/"logs/dtu-score.lock")
    with p.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
        def guard():
            need(stat.S_ISREG(os.fstat(f.fileno()).st_mode) and
                 os.path.samestat(os.fstat(f.fileno()),c.t.safe(c.j,p).lstat()),"score lock changed")
        guard()
        c.guard = guard
        try:
            yield
        finally:
            guard()
            c.guard = None


def isolated(c,a,n,folder):
    path = c.t.safe(folder,folder/f"scan{n}.json")
    print("QUEUE_GU175",n,flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid==0:
        try:
            with locked(c,a.wait):
                print("LOCK_GU175",n,flush=True)
                item = job(c,a,n)
                c.B.save(path,item)
                footprint = used(c)
                print("FOOTPRINT_GU175",n,footprint,flush=True)
                if a.operation=="run":
                    need(footprint<=a.limit_gib*GIB,"retained limit reached after this scene, batch stopped")
                    space(c,a)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)
    status = os.waitstatus_to_exitcode(os.waitpid(pid,0)[1])
    need(status==0,("scene stopped",n,status,path))
    return c.p.read(path)


def comparison(c,items):
    order = [q["n"] for q in items]
    need(order==sorted(set(order)) and all(n in c.t.ORDER for n in order) and
         len({c.B.sig(r["versions"]) for r in items})==1,"ordered scenes and identical libraries")
    ref = {x["n"]:x for x in c.reference["rows"]}
    rows,flat = [],[]
    for q in items:
        n = q["n"]
        row = dict(q,PileCenter=ref[n]["PileCenter"],K5Center=ref[n]["K5Center"])
        rows.append(row)
        line = dict(scan=n,job=q["job"],receipt=q["sha256"],mesh=q["mesh"])
        for method in ("D2","PileCenter","K5Center"):
            line.update({method+"_"+k:row[method][k] for k in c.comp.METRICS})
        for method in ("PileCenter","K5Center"):
            line[method+"_minus_D2_mm"] = row[method]["CD"]-row["D2"]["CD"]
        flat.append(line)
    complete = order==c.t.ORDER
    summary = dict(complete15=complete,verified=order,paired=None,
        protocol="45b4fec CPU, seed 23. D2 native fuse_post, original normalised-to-world conversion.",
        historical="R170 PileCenter and K5Center, same effective field of view, eight-decimal table, no rescoring.",
        comparison="Left minus D2. Lower CD is better. D2 is a separate guarded V100 training cohort.",
        statistics="Equal scene weighting. Paired percentile bootstrap and exact two-sided sign flips, descriptive.",
        seed=c.comp.SEED,draws=c.comp.NBOOT,decision=None)
    if complete:
        summary["paired"] = {name:c.comp.group(rows,name,"D2") for name in ("PileCenter","K5Center")}
        summary["nondevelopment"] = {name:c.comp.group([r for r in rows if r["n"] not in c.comp.DEV],name,"D2")
                                     for name in ("PileCenter","K5Center")}
    return dict(rows=rows,summary=summary),c.R.csv_bytes(flat)


def execute(c,a):
    validate(c,a)
    if a.operation=="audit":
        print("AUDIT_GU175",AUDIT,c.review.stamp,flush=True)
        return
    folder = c.t.safe(c.dest,c.dest/f"reports/{time.time_ns()}")
    folder.mkdir(parents=True)
    items = [isolated(c,a,n,folder) for n in a.scans]
    integrity(c)
    need(c.t.reviewed(c,a).report==c.review.report and c.t.device_anchor(c)==c.anchor,
         "guarded originals changed during scoring")
    for row in items:
        cp = c.t.safe(c.dest,Path(row["receipt"]))
        need(c.p.sha(cp)==row["sha256"] and c.p.read(folder/f"scan{row['n']}.json")==row,
             "changed score or result row")
    report,table = comparison(c,items)
    report["identity"] = dict(schema=SCHEMA,guard=c.review.stamp,reference=c.comp.REF,
                              sources=c.reference["sources"],software={str(k):v for k,v in c.codes.items()})
    if a.report:
        p = c.t.safe(c.dest/"reports",a.report)
        need(p.name=="manifest.json" and p.parent.parent==c.dest/"reports" and p.parent.name.isdecimal(),
             "previous complete report")
        pins = c.p.read(p,a.report_sha)
        need(set(pins)=={"comparison.json","scenes.csv",*(f"scan{n}.json" for n in c.t.ORDER)},
             "prior inventory")
        for name,h in pins.items():
            path = c.t.safe(p.parent,p.parent/name)
            if name=="comparison.json":
                need(c.p.read(path,h)==report,"prior comparison")
            elif name=="scenes.csv":
                need(c.B.checked(path,h)==table,"prior table")
            else:
                need(c.p.sha(path)==c.p.sha(folder/name)==h,"prior row")
    files = {f"scan{n}.json":c.p.sha(folder/f"scan{n}.json") for n in a.scans}
    files["comparison.json"] = c.B.save(folder/"comparison.json",report)
    files["scenes.csv"] = c.B.publish(folder/"scenes.csv",table)
    stamp = c.B.save(folder/"manifest.json",files)
    if report["summary"]["complete15"]:
        for label,r in report["summary"]["paired"].items():
            print("PAIR_GU175",label,"minus_D2",r["left_mean"],r["right_mean"],
                  r["difference"],r["paired"]["ci95"],r["paired"]["exact_p"],flush=True)
    print("REPORT_GU175",folder/"manifest.json",stamp,len(items),"/15",flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("operation",choices=("audit","run","verify","restore"))
    p.add_argument("--audit",type=Path,default=Path(os.environ["V"])/SOURCE)
    p.add_argument("--audit-sha",default=AUDIT)
    p.add_argument("--reviewed-sha")
    p.add_argument("--scans",type=int,nargs="+")
    p.add_argument("--report",type=Path)
    p.add_argument("--report-sha")
    p.add_argument("--receipt-sha")
    p.add_argument("--wait",action="store_true")
    p.add_argument("--reserve-gib",type=float,default=8.)
    p.add_argument("--limit-gib",type=float,default=2.,help="stop after crossing this retained footprint")
    a = p.parse_args(argv)
    need(bool(a.report)==bool(a.report_sha) and (not a.report or a.operation=="verify" and not a.scans)
         and bool(a.receipt_sha)==(a.operation=="restore") and
         (not a.receipt_sha or len(a.scans or [])==1 and re.fullmatch("[a-f0-9]{64}",a.receipt_sha))
         and (not a.scans or len(set(a.scans))==len(a.scans) and a.operation!="audit")
         and 0<a.limit_gib<math.inf and 8<=a.reserve_gib<math.inf,"selection, receipt or space limit")
    return a


def main(argv=None):
    a = parse(argv)
    need(sys.platform=="linux" and os.name=="posix" and __debug__,"Linux without -O only")
    os.environ.update(CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
                      LOKY_MAX_CPU_COUNT="2",OPENCV_OPENCL_RUNTIME="disabled")
    c = setup()
    a.scans = sorted(a.scans or c.t.ORDER)
    need(set(a.scans)<=set(c.t.ORDER),"DTU selection")
    tmp = c.t.safe(c.j,c.j/"tmp/guardunified")
    tmp.mkdir(parents=True,exist_ok=True)
    for k in ("TMP","TEMP","TMPDIR","JOBLIB_TEMP_FOLDER","MPLCONFIGDIR","XDG_CACHE_HOME"):
        os.environ[k] = str(tmp)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-2:])
    multiprocessing.set_start_method("fork",force=True)
    execute(c,a)


if __name__=="__main__":
    main()
