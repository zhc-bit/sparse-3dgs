"""46S5C. Score exactly as frozen 47K, preserve world meshes and byte-checked visualization replay."""
from . import r46_support as T,r46_supportread as U,r46_fifteen_eval as E,r39_formal as F,r42_cache as C,r43_record as rec
from .r46_fifteen import GPU
read,sha=rec.read,rec.sha
def safe(f):
    assert S.ROOT in f.parents and f.resolve()==f
    return rec.checked(f)
def put(f,data):
    rec.put(safe(f),data)
from .r46_fifteen_eval import dataset,ground
from unittest.mock import patch
from pathlib import Path
import sys,os,time,tempfile,cv2,torch,gc
import open3d as o,numpy as np
HERE=Path(__file__)
class Adapter:
    ROOT=rec.checked(rec.base(46)/"results/46S5C-mesh/v1")
    ARMS=("Joint","Near")
    A=T.A
    @staticmethod
    def folder(n,kind="pred"):
        assert n in T.A.DEV and kind in ("pred","score")
        return rec.checked(Adapter.ROOT/kind/f"scan{n}")
S=Adapter
GEO=S.ROOT/"score"
def get(n,h):
    assert h==U.PIN
    d=T.folder(None,"lock");rec.match(d/"verified.json",h)
    info=rec.verify(d)["request"];assert info==dict(pins=info["pins"],**T.config()) and set(map(int,info["pins"]))==set(T.A.DEV)
    a=T.folder(n);rec.match(a/"verified.json",info["pins"][str(n)])
    v=rec.verify(a);assert v["request"]["old"]==E.lock(T.A.PIN)[str(n)]["mesh"]
    v["request"]["original"]=v["request"]["old"]
    return dict(request=v["request"],meshes={k:dict(sha=v["meshes"][k]) for k in S.ARMS})
def materialize(n,h,key):
    z=get(n,h);p=S.folder(n)/(key+".ply")
    if not p.exists():
        _,zz,k,e,arrays,_=U.get(n,GPU)
        blocks,ids,cams=T.S.build_indices(zz,k,e);steps=arrays[key]
        alt=[(T.S.M.points(cams[i],zz[i].astype(float)+steps[i]*.001)[ids[i]],v[1]) for i,v in enumerate(blocks)]
        T.S.M.write_mesh(p,alt)
    rec.match(p,z["meshes"][key]["sha"])
def score(n,arm,h):
    q=get(n,h)
    assert arm in S.ARMS and n in S.A.GP[GPU]
    materialize(n,h,arm)
    mesh=rec.match(S.folder(n)/(arm+".ply"),q["meshes"][arm]["sha"])
    out=S.folder(n,"score")/arm;out.mkdir(exist_ok=True,parents=True)
    g=ground(n)
    base=read(E.GEO/f"scan{n}/K5/request.json")
    assert base["truth"]==g and q["request"]["original"]==base["mesh"] and base["seed"]==23
    if (out/"proof.json").exists():return
    src=out/"output"
    torch.set_num_threads(2);cv2.setNumThreads(1)
    note=dict(scan=n,arm=arm,mesh=sha(mesh),seal=h,truth=g,seed=23,code=sha(HERE))
    put(out/"request.json",note)
    if not (src/"metrics.json").exists():
        with patch.object(F,"home",lambda:S.ROOT),patch.object(F,"dataset",dataset):
            F.score(n,mesh,src,23)
    q=read(src/"metrics.json");b=read(src/"dtueval-trace.json")
    assert sha(src/"metrics.json")==b["metrics_sha256"] and b["inputs"]==q["inputs"]
    assert b["inputs"]["seed"]==23 and b["inputs"]["mesh"]==note["mesh"]
    assert b["inputs"]["truth"]=={Path(k).name:v for k,v in g.items()}
    assert b["inputs"]["scan"]==n and b["inputs"]["metres_to_mm"]==1000.
    class Route:
        def __truediv__(self,key):
            assert key=="data/dtu_mesh_eval"
            return dataset(n)
    if not (out/"verified.json").exists():
        with patch.object(F.audit,"folder",lambda key:Route() if key=="R3" else F.folder(key)):
            F.audit.risk(n,arm,src,out,F.Engine("cuda",out))
    r=read(out/"verified.json")["row"]
    assert r["scan"]==n and r["mesh"]==note["mesh"] and r["trace_sha"]==sha(src/"dtueval-trace.json")
    assert abs(r["keep"]-q["chamfer_mm"])<1e-10 and abs(r["d2s_keep"]-q["accuracy_mm"])<1e-10
    assert abs(r["s2d_keep"]-q["completeness_mm"])<1e-10 and r["arm"]==arm
    files=["metrics.json","dtueval-trace.json","mesh-in-dtu-mm.ply",f"vis_{n:03d}_d2s.ply",f"vis_{n:03d}_s2d.ply"]
    stamp=dict(request=sha(out/"request.json"),verified=sha(out/"verified.json"),out={k:sha(src/k) for k in files})
    put(out/"proof.json",stamp)
    print("S5C_CD",n,arm,r["keep"],r["F1"],r["F5"],r["cap20"],sha(out/"proof.json"),flush=True)

def pack(n,key,h,undo=False):
    import fcntl
    with safe(GEO/'pack.lock').open('a') as fd:
        fcntl.flock(fd.fileno(),fcntl.LOCK_EX)
        packed(n,key,h,undo)
def packed(n,key,h,undo=False):
    assert key in S.ARMS
    v=get(n,h);m=rec.match(S.folder(n)/(key+".ply"),v["meshes"][key]["sha"])
    d=S.folder(n,"score")/key;out=d/"output"
    a=read(d/"proof.json");r=read(d/"request.json")
    assert a["request"]==sha(d/"request.json") and a["verified"]==sha(d/"verified.json")
    assert r["scan"]==n and r["arm"]==key and r["seal"]==h
    assert sha(safe(m))==r["mesh"]==read(d/"verified.json")["row"]["mesh"]
    trace=read(out/"dtueval-trace.json")
    assert trace["inputs"]["seed"]==23 and trace["inputs"]["mesh"]==r["mesh"]
    assert sha(out/"metrics.json")==trace["metrics_sha256"]==a["out"]["metrics.json"]
    assert sha(out/"dtueval-trace.json")==a["out"]["dtueval-trace.json"]
    stl=E.dataset(n)/f"Points/stl/stl{n:03d}_total.ply"
    assert sha(stl)==trace["inputs"]["truth"][stl.name]
    names=["mesh-in-dtu-mm.ply",f"vis_{n:03d}_d2s.ply",f"vis_{n:03d}_s2d.ply"]
    paths=[out/k for k in names];hashes={k:a["out"][k] for k in names}
    if paths[0].exists():assert sha(C.regular(paths[0],GEO))==hashes[names[0]]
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
            body=sha(Path(__file__)),restore=sha(Path(C.__file__)),bytes=sum(p.stat().st_size for p in paths),compressed=payload.stat().st_size)
        assert meta["bytes"]>meta["compressed"]
        put(receipt,meta)
    sealed=read(receipt)
    assert sealed["proof"]==sha(d/"proof.json") and sealed["original"]==hashes and sealed["payload"]==sha(payload)
    assert sealed["restore"]==sha(Path(C.__file__)) and sealed["input"]==sha(m)
    if undo:
        with tempfile.TemporaryDirectory(dir=d) as td:
            tmp=Path(td);C.materialize(tmp,n,m,stl,trace,payload,names)
            for p in paths:assert sha(tmp/p.name)==hashes[p.name]
            for p in paths:
                if p.exists():assert sha(C.regular(p,GEO))==hashes[p.name]
                else:os.link(tmp/p.name,p)
        return
    for p in paths:
        if p.exists():
            assert p.parent==out and safe(p)==p and sha(C.regular(p,GEO))==hashes[p.name]
            assert sha(payload)==sealed["payload"] and sha(m)==sealed["input"] and read(receipt)==sealed
            p.unlink()
    print("VIS_PACKED",n,key,sealed["bytes"],sealed["compressed"],sha(receipt),flush=True)

if __name__=="__main__":
    assert __debug__;h=sys.argv[1];torch.set_num_threads(2);cv2.setNumThreads(1)
    if len(sys.argv)>2 and sys.argv[2]=="run":
        key=sys.argv[3];n=int(sys.argv[4]);assert n in S.A.GP[GPU] and key in S.ARMS
        for n0 in S.A.DEV:get(n0,h)
        score(n,key,h);gc.collect();torch.cuda.empty_cache();pack(n,key,h)
    elif len(sys.argv)>2:
        assert sys.argv[2]=="restore"
        pack(int(sys.argv[3]),sys.argv[4],h,True)
    else:
        assert GPU in S.A.GP
        for n in S.A.DEV:get(n,h)
        for key in S.ARMS:
            for n in S.A.GP[GPU]:
                score(n,key,h);gc.collect();torch.cuda.empty_cache()
                pack(n,key,h);gc.collect()
        print("S5C_DONE",GPU,flush=True)
