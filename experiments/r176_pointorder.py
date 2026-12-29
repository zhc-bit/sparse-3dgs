"""Read-only R176/R178 d2s codec probe for already scored Pile, K5 or multi.

Export V, J, PACK176, UNIFIED175 and POINTORDER176_SHA. Pass --receipt and
--sha256 for one score receipt. The CLI verifies and round-trips in memory.
Module callers must hold the score lock and use the unmodified pack.layout
context. No archive publication, scoring, radius or nearest-neighbor queries.
"""
import argparse
import base64
from functools import lru_cache
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
import zlib

import numpy as np

HERE = Path(__file__).absolute()
PACK = "e80eb9b61739c33b69170b091ddc29fef47a32120978c72ad578d92b558af70b"
EVAL = "927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
CODEC = "r176.pointorder.1"
BLOCK = 65536
FRAME = struct.Struct("<I")
MIB = 1 << 20


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def array_sha(a):
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def protocol(p, c, limit_mib, ram=False):
    """Check the immutable trace, not an inferred shuffle length."""
    need(__debug__ and sys.byteorder=="little" and p.BLOCK==BLOCK and p.sha(p.HERE)==PACK,
         "pack, platform or block")
    p.twin(c)
    rel = "output/dtueval-trace.json"
    trace = p.read(p.safe(c.wd,c.wd/rel), c.r["files"][rel])
    x = trace["inputs"]
    score = c.r["result"]["score"]
    need(trace["adapter_sha256"]==p.UNIFIED==c.req["program"] and
         trace["versions"]==c.req["versions"] and trace["mode"]=="official" and
         trace["worker_count"]==c.req["workers"]==2 and trace["chunk"] is None and
         trace["radius_query"]=={} and trace["metrics_sha256"]==c.r["files"]["output/metrics.json"]
         and x==score["inputs"] and x["mesh"]==c.req["mesh_sha"] and
         x["evaluator"]==c.req["evaluator"]==EVAL and x["seed"]==c.req["seed"]==23 and
         (x["density_mm"],x["metres_to_mm"])==(.2,1000.),"scoring identity")
    n, k = trace["raw_sample_count"],score["surface_samples_down"]
    need(type(n) is int and type(k) is int and 0<k<=min(n,100_000_000) and
         n<2**32 and trace["data_down"]==c.down==dict(shape=[k,3],dtype="<f8",
         sha256=p.pin(c.down["sha256"])),"raw/down shape")
    # Guard the main arrays, block workspace and an optional in-memory blob.
    # Allow additional space for the interpreter and the pre-existing caller.
    required = 28*n+128*MIB+(2*bound(n,k) if ram else 0)
    need(type(limit_mib) is int and 0<limit_mib<=14336 and required<=limit_mib*MIB,
         ("working estimate in bytes",required))
    return n,k,required


def bound(n,k):
    return (n+7)//8 + 3*k + ((n+BLOCK-1)//BLOCK)*1024


def grid(nx, ny):
    """Equivalent to sample_single_tri's C-order mgrid, including strict <1."""
    if not nx or not ny:
        return
    total = (nx+1)*(ny+1)
    for start in range(0,total,BLOCK):
        i = np.arange(start,min(start+BLOCK,total),dtype=np.int64)
        x = (i//(ny+1)+.5)/nx
        y = (i%(ny+1)+.5)/ny
        take = x+y<1
        if take.any():
            yield x[take],y[take]


@lru_cache(maxsize=128)
def small(nx,ny):
    return tuple(grid(nx,ny))


def pattern(nx,ny):
    if (nx+1)*(ny+1)<=4096:
        return small(nx,ny)
    return grid(nx,ny)


def sample_block(out, offset, vertices, faces):
    """Vectorize common grids without reordering output triangles or vertices."""
    tri = vertices[faces]
    a,b = tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    area = np.linalg.norm(np.cross(a,b),axis=1)
    take = area>0
    if not take.any():
        return offset
    origin,a,b = tri[take,0],a[take],b[take]
    la,lb = np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    step = .2*np.sqrt(la*lb/area[take])
    nx,ny = np.floor(la/step),np.floor(lb/step)
    need(np.all((nx>=0)&(ny>=0)&(nx<=2**31-1)&(ny<=2**31-1)),"face grid")
    valid = (nx>0)&(ny>0)
    if not valid.any():
        return offset
    # Any nonempty grid contains at least floor((nx*ny-1)/4) samples.
    need(np.all(nx[valid]*ny[valid]<=4*(len(out)-offset)+4),"impossible grid")
    origin,a,b = origin[valid],a[valid],b[valid]
    codes = (nx[valid].astype(np.int64)<<32) | ny[valid].astype(np.int64)
    keys,idx,counts = np.unique(codes,return_inverse=True,return_counts=True)
    idx = idx.reshape(-1)
    order = np.argsort(idx,kind="stable")
    pairs = [(int(k)>>32,int(k)&0xffffffff) for k in keys]
    lengths = np.array([sum(len(x) for x,y in pattern(i,j)) for i,j in pairs],np.int64)
    starts = np.empty(len(idx)+1,np.int64)
    starts[0] = offset
    np.cumsum(lengths[idx],out=starts[1:])
    starts[1:] += offset
    need(starts[-1]<=len(out),"more samples than trace")
    pos = 0
    for (nx,ny),count,L in zip(pairs,counts,lengths):
        ids = order[pos:pos+count]
        pos += count
        done = 0
        for x,y in pattern(nx,ny):
            size = len(x)
            batch = max(1,BLOCK//size)
            local = np.arange(size)+done
            for j in range(0,len(ids),batch):
                m = ids[j:j+batch]
                q = a[m,None,:]*x[None,:,None] + b[m,None,:]*y[None,:,None] + origin[m,None,:]
                out[starts[m,None]+local] = q
            done += size
        need(done==L,"changed grid")
    return int(starts[-1])


class Sampler:
    """Consume the original millimetre mesh, live or from pack.recover."""
    def __init__(self,p,n):
        self.p,self.n = p,n
        self.digest = hashlib.sha256()
        self.v = self.f = self.off = 0
        self.out = None

    def write(self,b):
        self.digest.update(b)
        if self.out is None:
            self.nv,w,stride,self.nf = self.p.describe(b)
            need(0<self.nv<=self.n and self.nf>0 and w==stride==24,"mm mesh")
            self.out = np.empty((self.n,3),"<f8")
            self.off = self.nv
        elif self.v<self.nv:
            count = min(BLOCK,self.nv-self.v)
            need(len(b)==24*count,"vertex block")
            x = np.frombuffer(b,"<f8").reshape(-1,3)
            need(np.isfinite(x).all(),"invalid vertices")
            self.out[self.v:self.v+count] = x
            self.v += count
        else:
            count = min(BLOCK,self.nf-self.f)
            need(count>0 and len(b)==13*count,"face block")
            records = np.frombuffer(b,"u1").reshape(count,13)
            faces = records[:,1:].copy().view("<u4")
            need(np.all(records[:,0]==3) and faces.max()<self.nv,"invalid face")
            with np.errstate(invalid="raise",over="raise",divide="raise"):
                self.off = sample_block(self.out,self.off,self.out[:self.nv],faces)
            self.f += count
        return len(b)

    def finish(self,expected):
        need(self.v==self.nv and self.f==self.nf and self.off==self.n and
             self.digest.hexdigest()==expected,"mm mesh SHA or raw sample count")
        return self.out


def replay(p,c,n,d,mesh_entry):
    s = Sampler(p,n)
    if mesh_entry is not None:
        p.recover(c,"mesh",d,mesh_entry,writer=s)
    else:
        with p.stable(p.safe(c.wd,c.paths["mesh"])) as f:
            s.write(p.head(f))
            for count,stride in [(s.nv,24),(s.nf,13)]:
                for start in range(0,count,BLOCK):
                    s.write(p.source_bytes(f,min(count-start,BLOCK)*stride))
            need(not f.read(1),"mesh tail")
    raw = s.finish(c.hashes["mesh"])
    order = np.arange(n,dtype="<u4")
    np.random.default_rng(23).shuffle(order,axis=0)
    return raw,order


def identity(p,c,raw,order,h,k):
    need(p.head(io.BytesIO(h))==h and p.describe(h)==(k,24,27,0),"d2s layout")
    return dict(codec=CODEC,program=p.sha(HERE),pack=PACK,receipt_sha256=c.stamp,
                trace_sha256=c.r["files"]["output/dtueval-trace.json"],
                mesh_sha256=c.hashes["mesh"],raw_count=len(raw),raw_sha256=array_sha(raw),
                order_sha256=array_sha(order),data_down=c.down,file="d2s.bin",
                name=c.names["d2s"],head=base64.b64encode(h).decode(),block=BLOCK,
                original_bytes=len(h)+27*k,original_sha256=c.hashes["d2s"])


def records(p,reader,k,whole,down):
    for start in range(0,k,BLOCK):
        b = p.source_bytes(reader,27*min(k-start,BLOCK))
        whole.update(b)
        down.update(np.frombuffer(b,"u1").reshape(-1,27)[:,:24].copy())
        for i in range(0,len(b),27):
            yield b[i:i+24],b[i+24:i+27]


def align(xyz,rows,item):
    """Greedily match *all 24 bytes* of the next retained XYZ at a row boundary."""
    bits = np.zeros(len(xyz)//24,"u1")
    colors = bytearray()
    pos = 0
    while item is not None:
        q = xyz.find(item[0],pos)
        while q>=0 and q%24:
            q = xyz.find(item[0],q+1)
        if q<0:
            break
        bits[q//24] = 1
        colors.extend(item[1])
        pos = q+24
        item = next(rows,None)
    return np.packbits(bits,bitorder="little").tobytes(),colors,item


def encode(p,c,d,stream,level,budget,mesh_entry,limits):
    n,k,_ = limits
    need(1<=level<=9 and budget>0,"compression level or byte budget")
    raw,order = replay(p,c,n,d,mesh_entry)
    size = kept = 0
    packed,down = hashlib.sha256(),hashlib.sha256()
    with p.stable(p.safe(c.wd,c.paths["d2s"])) as reader:
        h = p.head(reader)
        entry = identity(p,c,raw,order,h,k)
        whole = hashlib.sha256(h)
        rows = records(p,reader,k,whole,down)
        item = next(rows)
        for start in range(0,n,BLOCK):
            xyz = raw[order[start:start+BLOCK]].tobytes()
            mask,rgb,item = align(xyz,rows,item)
            kept += len(rgb)//3
            planes = np.frombuffer(rgb,"u1").reshape(-1,3).T.tobytes()
            data = zlib.compress(mask+planes,level)
            need(len(data)<=len(mask)+len(rgb)+512,"frame overflow")
            b = FRAME.pack(len(data))+data
            size += len(b)
            need(size<=budget,"archive byte budget")
            need(stream.write(b)==len(b),"short write")
            packed.update(b)
        need(item is None and kept==k,("not an ordered subsequence",kept,k))
        need(not reader.read(1) and whole.hexdigest()==c.hashes["d2s"] and
             down.hexdigest()==c.down["sha256"],"original file or data_down SHA")
    p.twin(c)
    return dict(entry,bytes=size,sha256=packed.hexdigest(),numpy_encoder=np.__version__)


def decode(p,c,d,stream,entry,writer,mesh_entry,limits):
    n,k,_ = limits
    need(len(entry["head"])<=11000 and 0<entry["bytes"]<=bound(n,k),"entry bounds")
    h = base64.b64decode(entry["head"],validate=True)
    raw,order = replay(p,c,n,d,mesh_entry)
    expected = identity(p,c,raw,order,h,k)
    need(entry==dict(expected,bytes=entry["bytes"],sha256=p.pin(entry["sha256"]),
                     numpy_encoder=entry["numpy_encoder"]),"wrong replay or program")
    whole,down,packed = hashlib.sha256(h),hashlib.sha256(),hashlib.sha256()
    if writer is not None:
        need(writer.write(h)==len(h),"short header write")
    size = seen = 0
    for start in range(0,n,BLOCK):
        m = min(BLOCK,n-start)
        bitlen = (m+7)//8
        cap = bitlen+3*min(m,k-seen)
        frame = p.source_bytes(stream,FRAME.size)
        length, = FRAME.unpack(frame)
        need(0<length<=cap+512,"frame length")
        data = p.source_bytes(stream,length)
        packed.update(frame)
        packed.update(data)
        size += len(data)+FRAME.size
        z = zlib.decompressobj()
        b = z.decompress(data,cap+1)
        need(bitlen<=len(b)<=cap and z.eof and not z.unused_data and not z.unconsumed_tail,
             "zlib framing")
        mask = np.unpackbits(np.frombuffer(b,"u1",bitlen),bitorder="little")
        need(not mask[m:].any(),"bitmap padding")
        selected = order[start:start+m][mask[:m].view(np.bool_)]
        count = len(selected)
        need(len(b)==bitlen+3*count and seen+count<=k,"color payload")
        seen += count
        xyz = raw[selected]
        down.update(xyz)
        rgb = np.frombuffer(b,"u1",offset=bitlen).reshape(3,count).T
        records = np.column_stack((xyz.view("u1"),rgb)).tobytes()
        whole.update(records)
        if writer is not None:
            need(writer.write(records)==len(records),"short record write")
    need(not stream.read(1) and seen==k and size==entry["bytes"] and
         packed.hexdigest()==entry["sha256"],"archive integrity")
    need(whole.hexdigest()==c.hashes["d2s"] and down.hexdigest()==c.down["sha256"],
         "restored file or data_down SHA")
    p.twin(c)
    return whole.hexdigest()


def write_blob(p,c,path,level,budget,*,mesh_entry=None,limit_mib=4096):
    """Exclusive staging only. The caller must recover and reverify before publishing."""
    limits = protocol(p,c,limit_mib)
    need(p.safe(c.j/"out/archives",path).name=="d2s.bin","archive target")
    with path.open("xb") as stream:
        entry = encode(p,c,path.parent,stream,level,budget,mesh_entry,limits)
        p.flush(stream)
    return entry


def recover(p,c,d,entry,writer=None,*,mesh_entry=None,limit_mib=4096):
    """Pass the original pack mesh entry to recover without either live PLY."""
    limits = protocol(p,c,limit_mib)
    with p.stable(p.safe(c.j/"out/archives",d/"d2s.bin")) as stream:
        return decode(p,c,d,stream,entry,writer,mesh_entry,limits)


def probe(p,c,level=1,limit_mib=4096):
    """Read-only, including a second independent mesh replay. Never creates an archive."""
    start = time.perf_counter()
    c.u.verify_folder(c.root,c.r,c.req)
    limits = protocol(p,c,limit_mib,ram=True)
    n,k,required = limits
    t0 = time.perf_counter()
    print("POINTORDER176 INPUT",c.n,n,k,"estimated_work_bytes",required,flush=True)
    with io.BytesIO() as stream:
        entry = encode(p,c,None,stream,level,bound(n,k),None,limits)
        t1 = time.perf_counter()
        print("POINTORDER176 ENCODED",entry["original_bytes"],entry["bytes"],
              "seconds",round(t1-t0,3),flush=True)
        stream.seek(0)
        decode(p,c,None,stream,entry,None,None,limits)
    t2 = time.perf_counter()
    c.u.verify_folder(c.root,c.r,c.req)
    p.twin(c)
    return dict(probe_only=True,entry=entry,work_estimate_bytes=required,
                level=level,numpy_score=c.req["versions"]["numpy"],
                encode_s=t1-t0,decode_s=t2-t1,total_s=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--level",type=int,choices=range(1,10),default=1)
    parser.add_argument("--limit-mib",type=int,default=4096)
    parser.add_argument("--wait",action="store_true")
    a = parser.parse_args()
    j,v,path = (Path(os.environ[k]) for k in ("J","V","PACK176"))
    need(__debug__ and j.is_absolute() and j.parent==v and v.name=="VRLab" and
         j.resolve(strict=True)==j and all(j in f.parents and f.resolve(strict=True)==f
         for f in (HERE,path)),"deployment")
    src = path.read_bytes()
    need(hashlib.sha256(src).hexdigest()==PACK and
         hashlib.sha256(HERE.read_bytes()).hexdigest()==os.environ["POINTORDER176_SHA"],
         "program pin")
    spec = importlib.util.spec_from_file_location("r176_pack",path)
    p = importlib.util.module_from_spec(spec)
    exec(compile(src,str(path),"exec"),p.__dict__)
    with p.lock(j,"verify",a.wait):
        c = p.layout(j,p.module(j),a.receipt,p.pin(a.sha256))
        proof = probe(p,c,a.level,a.limit_mib)
        print("VERIFIEDPOINTORDER176",json.dumps(proof,sort_keys=True,allow_nan=False),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as e:
        print("POINTORDER176 REJECT",type(e).__name__,str(e),file=sys.stderr)
        sys.exit(2)
