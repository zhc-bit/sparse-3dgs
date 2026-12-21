"""47K. Compress only recomputable visualization scratch. Retain all models, world meshes, primary ledgers, logs and hashes."""
from pathlib import Path
import argparse,os,time,tempfile,sys
import numpy as np,torch,open3d as o
from . import r46_fifteen_eval as E,r42_cache as C
from .r46_fifteen_eval import GPU,GEO,ALL,SIX,safe,read,put,sha
SEAL="46de0c862010c48b75a5e7023f17ac98e6025688d814fe0d71365bb0ec4c9e49"
def one(n,key,undo=False):
    assert n in ALL and key in ("DP","K5") and (key=="K5" or n in SIX)
    d=safe(GEO/f"scan{n}"/key);out=d/"output"
    for i in range(360):
        if (d/"proof.json").is_file():break
        time.sleep(2)
    a=read(d/"proof.json");r=read(d/"request.json")
    assert a["request"]==sha(d/"request.json") and a["verified"]==sha(d/"verified.json")
    assert r["scan"]==n and r["arm"]==key and r["seal"]==SEAL
    m=E.OUT/f"fixed-{n}-c1/cold/products/surface.ply" if key=="K5" else d/"dp-world-m.ply"
    assert sha(safe(m))==r["mesh"]==read(d/"verified.json")["row"]["mesh"]
    trace=read(out/"dtueval-trace.json")
    assert trace["inputs"]["seed"]==23 and trace["inputs"]["mesh"]==r["mesh"]
    assert sha(out/"metrics.json")==trace["metrics_sha256"]==a["out"]["metrics.json"]
    assert sha(out/"dtueval-trace.json")==a["out"]["dtueval-trace.json"]
    stl=E.dataset(n)/f"Points/stl/stl{n:03d}_total.ply"
    assert sha(stl)==trace["inputs"]["truth"][stl.name]
    names=["mesh-in-dtu-mm.ply",f"vis_{n:03d}_d2s.ply",f"vis_{n:03d}_s2d.ply"]
    paths=[out/k for k in names];hashes={k:a["out"][k] for k in names}
    assert sha(C.regular(paths[0],GEO))==hashes[names[0]]
    receipt=d/"visual-pack.json";payload=d/"visual-pack.npz"
    if not receipt.exists():
        assert not undo
        for p in paths:assert sha(C.regular(p,GEO))==hashes[p.name]
        g=o.io.read_triangle_mesh(str(paths[0]));samples=C.ev.sf.sample(np.asarray(g.vertices),np.asarray(g.triangles))
        del g
        assert len(samples)==trace["raw_sample_count"]
        mask,_=C.ev.kernel(out/"native")
        sel=mask(C.ev.fast_shuffle(samples,np.random.default_rng(23)),.2)
        del samples
        colors=dict(bits=np.packbits(sel))
        for name,p in zip(("d2s","s2d"),paths[1:]):
            pc=o.io.read_point_cloud(str(p));assert pc.has_colors()
            colors[name]=np.rint(np.asarray(pc.colors)*255).astype("u1")
            del pc
        with tempfile.TemporaryDirectory(dir=d) as td:
            tmp=Path(td);f=tmp/payload.name;np.savez_compressed(f,**colors)
            C.materialize(tmp,n,m,stl,trace,f,names)
            for name in names:assert sha(tmp/name)==hashes[name]
            if payload.exists():assert sha(f)==sha(payload)
            else:os.link(f,payload)
        meta=dict(scan=n,arm=key,original=hashes,proof=sha(d/"proof.json"),payload=sha(payload),input=sha(m),stl=sha(stl),
            body=sha(Path(__file__)),restore=sha(Path(C.__file__)),bytes=sum(p.stat().st_size for p in paths[1:]),compressed=payload.stat().st_size)
        assert meta["bytes"]>meta["compressed"]
        put(receipt,meta)
    rec=read(receipt)
    assert rec["proof"]==sha(d/"proof.json") and rec["original"]==hashes and rec["payload"]==sha(payload)
    assert rec["restore"]==sha(Path(C.__file__)) and rec["input"]==sha(m)
    if undo:
        with tempfile.TemporaryDirectory(dir=d) as td:
            tmp=Path(td);C.materialize(tmp,n,m,stl,trace,payload,names)
            for p in paths:assert sha(tmp/p.name)==hashes[p.name]
            for p in paths[1:]:
                if p.exists():assert sha(C.regular(p,GEO))==hashes[p.name]
                else:os.link(tmp/p.name,p)
        return
    for p in paths[1:]:
        if p.exists():
            assert p.parent==out and safe(p)==p and sha(C.regular(p,GEO))==hashes[p.name]
            assert sha(payload)==rec["payload"] and sha(m)==rec["input"] and read(receipt)==rec
            p.unlink()
    print("VIS_PACKED",n,key,rec["bytes"],rec["compressed"],sha(receipt),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("key",choices=("K5","DP"));p.add_argument("scans",nargs="+",choices=ALL,type=int)
    p.add_argument("--undo",action="store_true");args=p.parse_args()
    assert __debug__ and E.lock(SEAL) and GPU in ("0","1")
    torch.set_num_threads(2)
    for n in args.scans:one(n,args.key,args.undo)
