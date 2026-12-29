"""R176/R178 lossless storage for three derived, already scored PLY files.

Use pack, verify or restore with --receipt /absolute/complete.json --sha256 HEX.
Export J, V, PACK176_SHA and UNIFIED175. Pack never moves or removes originals.
Restoration is explicit and exclusive. The read-only verify_folder API is for
an already locked caller and must receive the unmodified r175_unified module.
"""
import argparse
import base64
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
from types import FunctionType, SimpleNamespace
import zlib

import numpy as np

HERE = Path(__file__).absolute()
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
RESCORE = "1dc54605a6f30db08c073af24488924028a7afa2bf42a28a560a1de89cc3aed9"
SCANS = (24,37,40,106,55,63,65,69,83,97,105,110,114,118,122)
SIX = (55,63,65,69,83,97)
SCHEMA = "r176.pack.1"
KEYS = ("mesh","s2d","d2s")
BLOCK = 65536
FRAME = struct.Struct("<BI")
MIB = 1 << 20


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def safe(root, path):
    need(root in path.parents and path.is_absolute() and ".." not in path.parts and
         path.resolve()==path and not path.is_symlink(), path)
    return path


def pin(h):
    need(type(h) is str and re.fullmatch("[0-9a-f]{64}",h), "SHA256")
    return h


def digest(b):
    return hashlib.sha256(b).hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def signature(stat):
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns


@contextmanager
def stable(path):
    need(not path.is_symlink() and path.is_file(),path)
    with path.open("rb") as f:
        before = signature(os.fstat(f.fileno()))
        yield f
        need(before==signature(os.fstat(f.fileno()))==signature(path.stat()),("file changed",path))


def sha(path):
    with stable(path) as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path, expected=None):
    with stable(path) as f:
        need(os.fstat(f.fileno()).st_size<=16*MIB, "oversize JSON")
        raw = f.read()
    if expected is not None:
        need(digest(raw)==pin(expected), ("JSON SHA",path))
    def unique(items):
        result = dict(items)
        need(len(items)==len(result), "duplicate key")
        return result
    return json.loads(raw,object_pairs_hook=unique)


def index(j, receipt_sha):
    return safe(j,j/"out/archives/r176"/pin(receipt_sha)/"complete.json")


def layout(j, u, receipt, stamp):
    """Pin the original job, official input signatures, reference and score twins."""
    safe(j/"out",receipt)
    need(receipt.name=="complete.json" and sha(safe(j,u.THIS))==UNIFIED,"receipt or adapter")
    r = read(receipt,stamp)
    req = r["request"]
    n, mode = req["scan"],req["mode"]
    need(type(n) is int and n in SCANS and req["program"]==UNIFIED and
         req["scale_mat"] is None and req["evaluator"]==u.EVALUATOR and
         req["official"]==u.OFFICIAL and req["seed"]==23 and req["workers"]==2,"score protocol")
    root = receipt.parent
    wd = safe(root,Path(r["attempt"]))
    need(wd.parent==root and re.fullmatch("attempt-[0-9]+",wd.name)
         and sha(safe(wd,wd/"complete.json"))==stamp,"attempt twin")
    mesh = safe(j/"out",Path(req["mesh"]))
    src = req["source"]
    if mode=="multi":
        need(root==j/f"out/R175/unified/multi/scan{n}"/digest(canonical(req)),"multi receipt path")
        v = req["views"]
        need(v in (3,5,10) and v==src["declared_views"] and mesh.name in ("surface.ply","surface_all.ply")
             and mesh.parent.name=="Pile" and mesh.relative_to(j/"out").parts[0] in ("R177","R178","R179")
             and src["mesh_sources"]==(3 if mesh.name=="surface.ply" else v)
             and src["explicit_sha256"]==req["mesh_sha"],"multi mesh")
    else:
        need(mode in ("Pile","K5") and (mode!="K5" or n in SIX) and req["views"]==3,"cold method")
        rev = req["rescore"]
        cohort = rev["cohort"]
        need(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,39}",cohort) and
             rev["driver"]==RESCORE and rev["mode"]=="cold" and rev["unified"]==UNIFIED,"rescore")
        i = req["repeat"]
        job = f"scan{n}-r{i}"
        base = j/"out/R176"/cohort
        need(type(i) is int and i in (1,2,3) and root==base/"rescore"/mode/"jobs"/job
             and mesh==Path(src["mesh"]) and req["mesh_sha"]==src["mesh_sha"] and
             mesh.parents[3].parent==base/mode/"cold" and
             re.fullmatch("attempt-[0-9]+-[0-9]+",mesh.parents[3].name)
             and mesh==mesh.parents[3]/"products"/job/mode/"surface.ply","cold receipt or mesh")
    x = r["result"]["score"]["inputs"]
    need(x["mesh"]==req["mesh_sha"] and x["seed"]==23 and x["scan"]==n and
         x["evaluator"]==req["evaluator"] and (x["density_mm"],x["patch_mm"],x["truncation_mm"],
         x["metres_to_mm"])==(.2,60.,20.,1000.),"input domain")
    gt = j/"data/dtu_mesh_eval"
    trio = (f"ObsMask/ObsMask{n}_10.mat",f"ObsMask/Plane{n}.mat",f"Points/stl/stl{n:03d}_total.ply")
    truth = {k:sha(safe(j,gt/k)) for k in trio}
    need(x["truth"]=={Path(k).name:h for k,h in truth.items()} and
         digest(canonical(truth))==req["truth"],"retained truth files")
    names = dict(mesh="output/mesh-in-dtu-mm.ply",s2d=f"output/vis_{n:03d}_s2d.ply",
                 d2s=f"output/vis_{n:03d}_d2s.ply")
    paths = {k:safe(wd,wd/v) for k,v in names.items()}
    trace = read(safe(wd,wd/"output/dtueval-trace.json"),r["files"]["output/dtueval-trace.json"])
    need(set(r["files"])==set(u.files(req)) and trace["inputs"]==x,"proof")
    return SimpleNamespace(j=j,u=u,receipt=receipt,stamp=stamp,r=r,root=root,wd=wd,req=req,n=n,
        names=names,paths=paths,hashes={k:pin(r["files"][v]) for k,v in names.items()},
        sources=dict(mesh=mesh,s2d=gt/trio[-1],d2s=None),down=trace["data_down"],cp=index(j,stamp))


def head(f):
    data = bytearray()
    while len(data)<8192:
        line = f.readline(8192-len(data))
        need(line and line.endswith(b"\n"),"incomplete PLY header")
        data.extend(line)
        if line.strip()==b"end_header":
            return bytes(data)
    raise ValueError("PLY header limit")


def describe(h):
    """Strict predictor layouts. Never interpret a different record layout as XYZ."""
    lines = [s for s in h.decode("ascii").splitlines() if not s.startswith(("comment ","obj_info "))]
    need(lines[:2]==["ply","format binary_little_endian 1.0"] and lines[-1]=="end_header","PLY type")
    n = re.fullmatch("element vertex ([0-9]+)",lines[2])
    need(n and 0<int(n[1])<=100_000_000,"vertex count")
    n = int(n[1])
    tp = lines[3].split()[1]
    need(tp in ("float","double") and lines[3:6]==[f"property {tp} {k}" for k in "xyz"],"coordinates")
    width = 24 if tp=="double" else 12
    extra = lines[6:-1]
    colors = ["property uchar "+k for k in ("red","green","blue")]
    if extra and extra[0].startswith("element face "):
        faces = re.fullmatch("element face ([0-9]+)",extra[0])
        need(faces and 0<int(faces[1])<=200_000_000 and len(extra)==2 and
             extra[1] in ("property list uchar int vertex_indices",
                          "property list uchar uint vertex_indices"),"triangles")
        return n,width,width,int(faces[1])
    normals = ["property float n"+k for k in "xyz"]
    need(extra in ([],colors,normals+colors),"point layout")
    return n,width,width+(15 if extra==normals+colors else 3 if extra else 0),0


def source_bytes(f,n):
    b = f.read(n)
    need(len(b)==n,"truncated file")
    return b


def templates(key,h,src):
    """Yield record count, record width and predicted byte matrix, one bounded block."""
    n,w,stride,faces = describe(h)
    need(w==24 and stride==(24 if key=="mesh" else 27) and bool(faces)==(key=="mesh"),"output layout")
    if src is not None:
        ns,ws,ss,fs = describe(head(src))
        need(ns==n and fs==faces,"source count")
    for off in range(0,n,BLOCK):
        length = min(n-off,BLOCK)
        predict = None
        if src is not None:
            chunk = source_bytes(src,length*ss)
            raw = np.frombuffer(chunk,"u1").reshape(length,ss)
            xyz = raw[:,:ws].copy().view("<f4" if ws==12 else "<f8").astype("<f8")
            if key=="mesh":
                xyz *= 1000.
            need(np.isfinite(xyz).all(),"nonfinite XYZ")
            predict = xyz.view("u1")
        yield length,stride,predict
    for off in range(0,faces,BLOCK):
        count = min(faces-off,BLOCK)
        raw = np.frombuffer(source_bytes(src,count*13),"u1").reshape(count,13)
        need(np.all(raw[:,0]==3),"non-triangle")
        yield count,13,raw
    if src is not None:
        need(not src.read(1),"extra source bytes")


@contextmanager
def base(c,key):
    if key=="d2s":
        yield None
    else:
        with stable(c.sources[key]) as f:
            yield f


def encode(data,pred,level):
    kind = 1
    if pred is not None:
        same = np.array_equal(data[:,:pred.shape[1]],pred)
        if same:
            if pred.shape[1]==data.shape[1]:
                return 2,b""
            kind,data = 3,data[:,pred.shape[1]:]
        else:
            kind = 4
            data = data.copy()
            data[:,:pred.shape[1]] ^= pred
    return kind,zlib.compress(data.T.copy().tobytes(),level)


def decode(kind,buf,n,w,pred):
    expected = 1 if pred is None else 3 if pred.shape[1]!=w else 2
    need(kind==expected or (kind==4 and pred is not None),"block type")
    if kind==2:
        need(not buf,"unexpected payload")
        return pred.tobytes()
    stride = 3 if kind==3 else w
    limit = n*stride
    z = zlib.decompressobj()
    data = z.decompress(buf,limit+1)
    need(len(data)==limit and z.eof and not z.unused_data and not z.unconsumed_tail,"compressed size")
    a = np.frombuffer(data,"u1").reshape(stride,n).T.copy()
    if kind==3:
        return np.column_stack((pred,a)).tobytes()
    if kind==4:
        a[:,:pred.shape[1]] ^= pred
    return a.tobytes()


def flush(f):
    f.flush()
    os.fsync(f.fileno())


def write_blob(c,key,path,level,budget):
    size = count = 0
    stats = [0]*5
    raw,packed = hashlib.sha256(),hashlib.sha256()
    with stable(c.paths[key]) as reader, base(c,key) as original, path.open("xb") as writer:
        h = head(reader)
        size += len(h)
        raw.update(h)
        for n,w,pred in templates(key,h,original):
            b = source_bytes(reader,n*w)
            size += len(b)
            raw.update(b)
            kind,payload = encode(np.frombuffer(b,"u1").reshape(n,w),pred,level)
            stats[kind]+=1
            block = FRAME.pack(kind,len(payload))+payload
            count += len(block)
            need(count<=budget,"archive byte budget")
            writer.write(block)
            packed.update(block)
        need(not reader.read(1) and raw.hexdigest()==c.hashes[key],"original length or SHA")
        flush(writer)
    return dict(file=key+".bin",name=c.names[key],head=base64.b64encode(h).decode(),
                bytes=count,sha256=packed.hexdigest(),original_bytes=size,
                original_sha256=raw.hexdigest(),block_types=stats)


def recover(c,key,d,entry,writer=None):
    """Rebuild and hash every original byte, independent of any existing output PLY."""
    path = safe(d,d/(key+".bin"))
    need(entry["name"]==c.names[key] and entry["file"]==path.name and
         entry["original_sha256"]==c.hashes[key],"wrong member")
    h = base64.b64decode(entry["head"],validate=True)
    need(head(io.BytesIO(h))==h,"bad header")
    count = 0
    size = len(h)
    stats = [0]*5
    raw,packed,down = hashlib.sha256(h),hashlib.sha256(),hashlib.sha256()
    if writer is not None:
        writer.write(h)
    with stable(path) as archive, base(c,key) as original:
        for n,w,pred in templates(key,h,original):
            block = source_bytes(archive,FRAME.size)
            kind,length = FRAME.unpack(block)
            need(length<=n*w+65536,"block bound")
            payload = source_bytes(archive,length)
            packed.update(block)
            packed.update(payload)
            count += FRAME.size+length
            b = decode(kind,payload,n,w,pred)
            stats[kind]+=1
            need(len(b)==n*w,"decoded length")
            raw.update(b)
            size+=len(b)
            if key=="d2s":
                down.update(np.frombuffer(b,"u1").reshape(n,w)[:,:24].copy().tobytes())
            if writer is not None:
                writer.write(b)
        need(not archive.read(1),"unexpected trailing data")
    need(count==entry["bytes"] and stats==entry["block_types"] and
         packed.hexdigest()==entry["sha256"],"blob checksum")
    need(size==entry["original_bytes"] and raw.hexdigest()==c.hashes[key],("restored SHA mismatch",key))
    if key=="d2s":
        n = describe(h)[0]
        need(c.down==dict(shape=[n,3],dtype="<f8",sha256=down.hexdigest()) and
             c.r["result"]["score"]["surface_samples_down"]==n,"data_down fingerprint")
    return raw.hexdigest()


def source_refs(c):
    return dict(mesh=dict(path=str(c.sources["mesh"]),sha256=c.req["mesh_sha"]),
                s2d=dict(path=str(c.sources["s2d"]),
                         sha256=c.r["result"]["score"]["inputs"]["truth"][c.sources["s2d"].name]))


def twin(c):
    need(sha(c.receipt)==sha(c.wd/"complete.json")==c.stamp,"changed score receipts")


def inspect(c,manifest,archive_sha,*,published=True):
    """Use a private copy of the pinned verifier with only its read-byte source extended."""
    q = read(manifest,archive_sha)
    d = safe(c.cp.parent,Path(q["attempt"]))
    need(d.parent==c.cp.parent and re.fullmatch(r"pack-[0-9]+",d.name) and
         manifest==(c.cp if published else d/"complete.json"),"archive path")
    m = safe(d,d/"complete.json")
    need(sha(m)==archive_sha and q["schema"]==SCHEMA and q["block"]==BLOCK and
         q["receipt"]==str(c.receipt) and q["receipt_sha256"]==c.stamp and
         q["sources"]==source_refs(c) and q["program"]==sha(HERE) and
         q["unified"]==UNIFIED and set(q["entries"])==set(KEYS),"archive provenance")
    need({f.name for f in d.iterdir()}=={"complete.json",*(k+".bin" for k in KEYS)},"archive contents")
    pending = {p:k for k,p in c.paths.items()}
    used = set()
    original_sha = c.u.sha

    def checked_sha(path):
        k = pending.get(path)
        if k is None:
            return original_sha(path)
        need(k not in used and safe(c.wd,path)==path,"unexpected file lookup")
        used.add(k)
        value = recover(c,k,d,q["entries"][k])
        if path.exists():
            need(original_sha(path)==value,("damaged live file",path))
        return value

    # The old verifier still checks the unaltered receipt, source mesh, JSONs,
    # file set and protocol. No global assignment, spoofed digest or rescore.
    original = c.u.verify_folder
    verify = FunctionType(original.__code__,dict(original.__globals__,sha=checked_sha))
    result = verify(c.root,c.r,c.req)
    need(used==set(KEYS) and sha(m)==sha(manifest)==archive_sha,"archive changed")
    twin(c)
    return result,q


def verify_folder(j,u,root,record,req):
    """Drop-in read-only audit for an already locked caller using a pristine u."""
    receipt = safe(j/"out",root/"complete.json")
    if not receipt.is_file():
        return u.verify_folder(root,record,req)
    stamp = sha(receipt)
    cp = index(j,stamp)
    if not cp.exists():
        return u.verify_folder(root,record,req)
    c = layout(j,u,receipt,stamp)
    need(c.r==record and c.req==req,"receipt not from this request")
    return inspect(c,cp,sha(cp))[0]


def new_folder(parent,prefix):
    d = safe(parent,parent/f"{prefix}-{time.time_ns()}")
    d.mkdir(parents=True,exist_ok=False)
    return d


def pack(c,level,room):
    need(not c.cp.exists(),"archive exists")
    c.u.verify_folder(c.root,c.r,c.req)
    twin(c)
    d = new_folder(c.cp.parent,"pack")
    print("PACKING176",d,flush=True)
    entries = {}
    for k in KEYS:
        q = write_blob(c,k,safe(d,d/(k+".bin")),level,room)
        entries[k] = q
        room -= q["bytes"]
        print("BLOB176",k,q["original_bytes"],q["bytes"],q["block_types"],flush=True)
    doc = dict(schema=SCHEMA,program=sha(HERE),unified=UNIFIED,block=BLOCK,level=level,
               receipt=str(c.receipt),receipt_sha256=c.stamp,sources=source_refs(c),
               attempt=str(d),entries=entries)
    data = canonical(doc)+b"\n"
    need(2*len(data)<=room,"manifest space")
    path = safe(d,d/"complete.json")
    with path.open("xb") as f:
        f.write(data)
        flush(f)
    h = digest(data)
    inspect(c,path,h,published=False)
    os.link(path,c.cp)
    need(sha(c.cp)==h,"published manifest SHA")
    return h,doc


def restore(c,q,parts,room):
    """Preverified data only. Publish verified bytes with no-replace hard links."""
    need(len(parts)==len(set(parts)) and set(parts)<=set(KEYS) and parts,"restore selection")
    for k in parts:
        target = safe(c.wd,c.paths[k])
        need(target.parent.is_dir() and not target.exists(),("refuse overwrite",target))
    need(sum(q["entries"][k]["original_bytes"] for k in parts)<=room,"restore space")
    stage = new_folder(c.cp.parent,"restore")
    for k in parts:
        path = safe(stage,stage/c.paths[k].name)
        with path.open("xb") as f:
            recover(c,k,Path(q["attempt"]),q["entries"][k],writer=f)
            flush(f)
        need(sha(path)==c.hashes[k],"staged SHA")
    twin(c)
    for k in parts:
        target = safe(c.wd,c.paths[k])
        os.link(stage/target.name,target)
        print("RESTORED176",target,sha(target),flush=True)
    if all(p.is_file() for p in c.paths.values()):
        c.u.verify_folder(c.root,c.r,c.req)
        print("ORIGINAL176",c.stamp,flush=True)


def module(j):
    path = safe(j,Path(os.environ.get("UNIFIED175",HERE.with_name("r175_unified.py"))))
    b = path.read_bytes()
    need(digest(b)==UNIFIED,"unified code")
    spec = importlib.util.spec_from_file_location("r175_unified",path)
    u = importlib.util.module_from_spec(spec)
    exec(compile(b,str(path),"exec"),u.__dict__)
    return u


@contextmanager
def lock(j,operation,wait):
    # Windows is limited to the isolated project's synthetic D-drive test tree.
    if os.name=="nt":
        need(j.drive.upper()=="D:" and ("reports","round176","pack") in
             list(zip(j.parts,j.parts[1:],j.parts[2:])),"test sandbox")
        yield
        return
    import fcntl
    mode = fcntl.LOCK_SH if operation=="verify" else fcntl.LOCK_EX
    with safe(j,j/"logs/dtu-score.lock").open("rb") as f:
        fcntl.flock(f,mode|(0 if wait else fcntl.LOCK_NB))
        yield


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("pack","verify","restore"))
    p.add_argument("--receipt",type=Path,required=True,help="top-level score complete.json under J/out")
    p.add_argument("--sha256",required=True,help="trusted original score receipt SHA256")
    p.add_argument("--archive-sha256",help="optional trusted archive manifest SHA256")
    p.add_argument("--part",nargs="+",choices=KEYS,help="restore selected missing files only")
    p.add_argument("--level",type=int,choices=range(1,10),default=1)
    p.add_argument("--reserve-gib",type=float,default=4.)
    p.add_argument("--limit-mib",type=int,default=1024,help="maximum new logical MiB per operation")
    p.add_argument("--wait",action="store_true",help="wait for the score lock instead of failing immediately")
    a = p.parse_args(argv)
    need(__debug__ and (sys.platform=="linux" or os.name=="nt") and sys.byteorder=="little","platform")
    j,v = (Path(os.environ[k]) for k in ("J","V"))
    need(j.parent==v and v.name=="VRLab" and j.resolve(strict=True)==j and
         sha(safe(j,HERE))==pin(os.environ["PACK176_SHA"]),"deployment")
    need(a.part is None or a.operation=="restore","--part is for restore only")
    need(a.limit_mib>0 and math.isfinite(a.reserve_gib) and a.reserve_gib>=0,"space limits")
    with lock(j,a.operation,a.wait):
        c = layout(j,module(j),a.receipt,pin(a.sha256))
        room = min(a.limit_mib*MIB,shutil.disk_usage(j).free-int(a.reserve_gib*(1<<30)))
        if a.operation=="pack" and not c.cp.exists():
            need(not a.archive_sha256 and room>=MIB,"archive pin or free space")
            h,q = pack(c,a.level,room)
        else:
            h = sha(c.cp)
            need(a.archive_sha256 is None or h==pin(a.archive_sha256),"archive SHA")
            _,q = inspect(c,c.cp,h)
            if a.operation=="restore":
                restore(c,q,a.part or KEYS,room)
        start = sum(t["original_bytes"] for t in q["entries"].values())
        stored = sum(t["bytes"] for t in q["entries"].values())+c.cp.stat().st_size
        print("VERIFIEDPACK176",c.cp,h,"original",start,"archive",stored,"retained_sources",flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        print("PACK176 REJECT",type(error).__name__,str(error),file=sys.stderr)
        sys.exit(2)
