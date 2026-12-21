"""Reversible point-cloud indexing for the author's unseeded DTU score visualizations.
Keep the observed permutation, RGB and exact raw bytes of any exception.
Retain world meshes, reference clouds and every non-visual artifact in place.
"""
from . import r46_fifteen_eval as E,dtu_fast_samples as sf
from .r46_fifteen_eval import safe,read,put,sha,OUT,ALL,Path,os
import numpy as np,open3d as o
import argparse,re,time,hashlib,tempfile
PIN="46de0c862010c48b75a5e7023f17ac98e6025688d814fe0d71365bb0ec4c9e49"
DT=np.dtype([("xyz","<f8",(3,)),("rgb","u1",(3,))])
assert DT.itemsize==27
def stamp(x):
    a=x.stat();assert x.is_file() and safe(x)==x and a.st_nlink==1 and not x.is_symlink()
    return [a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_mode&511]
def mapped(f):
    with f.open("rb") as fp:
        head=b""
        for j in range(20):
            t=fp.readline(512);head+=t
            if t==b"end_header\n":break
    assert len(head)<512 and head.endswith(b"end_header\n") and b"binary_little_endian" in head
    n=int(re.search(rb"element vertex (\d+)",head)[1])
    assert len(head)+n*DT.itemsize==f.stat().st_size
    return head,np.memmap(f,dtype=DT,mode="r",offset=len(head),shape=(n,))
def keys(q):
    # Index only. Every match receives exact, bitwise XYZ verification.
    x=np.ascontiguousarray(q,dtype="<f8").view("<u8")
    return (x[:,0]*np.uint64(11995408973635179863))^(x[:,1]*np.uint64(10150724397891781847))^(x[:,2]*np.uint64(13787848793156543929))
def index(q,x):
    assert len(q)<2**32
    h=keys(q);perm=np.argsort(h);h=h[perm]
    out=np.empty(len(x),dtype="<u4")
    for a in range(0,len(x),1<<19):
        s=slice(a,a+(1<<19));j=np.searchsorted(h,keys(x[s]))
        out[s]=perm[np.minimum(j,len(h)-1)]
    return out
def original(n,kind):
    assert n in ALL and kind in ("d2s","s2d")
    d=safe(OUT/f"author/scan{n}");v=read(d/"verified.json")
    req=read(d/"request.json");f=safe(d/f"vis_{n:03d}_{kind}.ply")
    assert v["scan"]==n and sha(d/"request.json")==v["source"] and req["seal"]==PIN
    assert v["results"]==sha(d/"results.json") and v["scores"]==read(d/"results.json")
    assert req["proof"]==sha(E.GEO/f"scan{n}/K5/proof.json")
    if kind=="d2s":
        src=E.GEO/f"scan{n}/K5/output/mesh-in-dtu-mm.ply";h=req["input"]
    else:
        key=f"Points/stl/stl{n:03d}_total.ply"
        src=E.dataset(n)/key;h=req["gt"][key]
    assert src.resolve()==src and sha(src)==h
    return f,src,dict(scan=n,kind=kind,source=h,raw=v["vis"][f.name],verified=sha(d/"verified.json"),
        sampler=sha(Path(sf.__file__)),code=sha(Path(__file__)),open3d=o.__version__,numpy=np.__version__)
def reference(src,kind):
    if kind=="s2d":return np.asarray(o.io.read_point_cloud(str(src)).points).copy()
    g=o.io.read_triangle_mesh(str(src))
    return sf.sample(np.asarray(g.vertices),np.asarray(g.triangles))
def restore(src,payload,tmp,r):
    q=reference(src,r["kind"])
    with np.load(payload,allow_pickle=False) as y:
        dst=np.empty(len(y["rgb"]),DT);assert len(dst)==r["n"]
        if r["kind"]=="s2d":dst["xyz"]=q
        else:dst["xyz"]=q[y["ids"]]
        dst["xyz"][y["fix"]]=y["values"];dst["rgb"]=y["rgb"]
        with tmp.open("xb") as w:w.write(y["header"].tobytes());dst.tofile(w)
    assert tmp.stat().st_size==r["signature"][2] and sha(tmp)==r["raw"]
def task(n,kind,action):
    f,src,base=original(n,kind);d=f.parent;name=kind+"-permutation"
    payload=safe(d/(name+".npz"));receipt=safe(d/(name+".json"));done=safe(d/(name+".done.json"))
    if not receipt.is_file():
        assert action=="pack" and not payload.exists() and not done.exists()
        s=stamp(f);assert sha(f)==base["raw"]
        head,a=mapped(f);x=a["xyz"];q=reference(src,kind)
        ids=index(q,x) if kind=="d2s" else np.empty(0,"<u4")
        test=q[ids] if kind=="d2s" else q
        assert x.shape==test.shape
        bad=np.flatnonzero(np.any(np.ascontiguousarray(x).view("<u8")!=test.view("<u8"),axis=1)).astype("<u4")
        del q,test
        assert len(bad)<.02*len(x),(n,kind,len(bad),len(x))
        with tempfile.TemporaryDirectory(dir=d,prefix="proof-") as tmp:
            z=Path(tmp)/payload.name
            np.savez_compressed(z,ids=ids,fix=bad,values=x[bad],rgb=a["rgb"],header=np.frombuffer(head,"u1"))
            r=dict(**base,payload=sha(z),n=len(a),signature=s,exceptions=len(bad),size=z.stat().st_size)
            del a,x,ids
            assert r["size"]<s[2]*.4
            restore(src,z,Path(tmp)/f.name,r)
            assert stamp(f)==s and sha(f)==r["raw"]
            os.link(z,payload)
        put(receipt,r)
    r=read(receipt)
    assert all(r[k]==v for k,v in base.items()) and r["payload"]==sha(payload)
    assert r["size"]==stamp(payload)[2]
    if action=="restore":
        with tempfile.TemporaryDirectory(dir=d,prefix="return-") as tmp:
            z=Path(tmp)/f.name;restore(src,payload,z,r)
            if f.exists():assert sha(f)==r["raw"]
            else:os.link(z,f)
        return
    if action=="release":
        assert f.name==f"vis_{n:03d}_{kind}.ply" and f.parent==OUT/f"author/scan{n}"
        assert stamp(f)==r["signature"] and sha(f)==r["raw"]
        with tempfile.TemporaryDirectory(dir=d,prefix="verify-") as tmp:
            restore(src,payload,Path(tmp)/f.name,r)
        assert stamp(f)==r["signature"] and sha(f)==r["raw"] and read(receipt)==r and sha(payload)==r["payload"]
        f.unlink()
        put(done,dict(verified=sha(receipt),recovered=r["signature"][2]-r["size"]))
    if action=="check":
        assert not f.exists() and read(done)==dict(verified=sha(receipt),recovered=r["signature"][2]-r["size"])
    print("UP_VIS",action,n,kind,r["n"],r["exceptions"],r["signature"][2],r["size"],sha(receipt),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("action",choices=["pack","check","release","restore"])
    a.add_argument("ns",type=int,nargs="+",choices=ALL);a.add_argument("--proof")
    q=a.parse_args();assert __debug__ and len(q.ns)==len(set(q.ns)) and E.lock(PIN)
    def group():
        stamps=[sha(OUT/f"author/scan{n}/{k}-permutation.json") for n in q.ns for k in ("s2d","d2s")]
        return hashlib.sha256("".join(stamps).encode()).hexdigest()
    if q.action!="pack":assert q.proof==group()
    for n in q.ns:
        for key in ("s2d","d2s"):
            if q.action=="release":assert q.proof==group()
            task(n,key,q.action)
    print("UP_VIS_SET",q.action,len(q.ns),group(),flush=True)
