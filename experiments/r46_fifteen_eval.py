"""47K. Independent, post-freeze measurements. No test assets are imported into prediction."""
import sys,os,time,argparse,csv,math,json,subprocess,shutil
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from . import r46_fifteen as L
from .r46_fifteen import PART,ROOT,ALL,DEV,SIX,NEW,TEST,IN,OUT,BASE,AUTH,PLAN,TAG,GPU,sha,read,safe,put
PIN="2bad1d48120f1b34c25db70c72872a632a5e3f8f81fbc96bde9522669c3e1b39"
TRUTH=BASE/"truth"
DATA=TRUTH/"dtu_mesh_eval"
GEO=OUT/"fixed23"
READ=OUT/"views"
HERE=Path(__file__)
def lock(pin):
    assert __debug__ and sha(PLAN)==PIN and sha(OUT/"sealed.json")==pin
    a=read(OUT/"sealed.json")
    assert a["plan"]==PIN and set(a["trials"])==set(map(str,ALL))
    assert sha(Path(L.__file__))==read(PLAN)["launch"]
    return a["trials"]
def prediction(n,h):
    a=lock(h)[str(n)]
    assert L.inspect(n)==a
    return a,safe(OUT/f"{TAG}-{n}-c1/cold/products")
def dataset(n):
    from .r34_formal import dataset as old
    assert n in ALL
    return DATA if n in NEW else old(n)
def gtlist(n):
    return [f"ObsMask/ObsMask{n}_10.mat",f"ObsMask/Plane{n}.mat",f"Points/stl/stl{n:03d}_total.ply"]
def ground(n):
    d=dataset(n)
    q={}
    for rel in gtlist(n):
        f=d/rel
        assert f.resolve(strict=True)==f and ROOT in f.parents and f.stat().st_size
        q[rel]=sha(f)
        if n in NEW:assert read(f.with_suffix(f.suffix+".json"))["sha256"]==q[rel]
    if n in SIX:assert q==read(AUTH/f"receipt/scan{n}/gt.json")
    return q
def getdata(label,h):
    lock(h);assert GPU==""
    from . import matcha_mesh as mm,r34_span as E
    safe(TRUTH).mkdir(exist_ok=True)
    if label=="geometry":
        mm.fetch(safe(DATA),NEW)
        put(TRUTH/"geometry.json",{str(n):ground(n) for n in ALL});print("GT_GEOMETRY",len(ALL),flush=True)
    elif label=="depth":
        with patch.object(E,"OTHER",tuple(TEST)):
            for n in NEW:
                doc=E.depths_ext(TRUTH,n)
                assert set(map(int,doc["members"]))==set(TEST)
                print("GT_DEPTH",n,sha(TRUTH/f"scan{n}/depth/index.json"),flush=True)
    elif label=="photo":
        for n in NEW:
            files=[f"image/{v:06d}.png" for v in TEST]+[f"mask/{v:03d}.png" for v in TEST]
            with ThreadPoolExecutor(6) as ex:
                rows=list(ex.map(lambda path:L.asset(n,path,TRUTH,False),files))
            put(TRUTH/f"scan{n}/images.json",dict(zip(files,rows)))
            print("GT_PHOTO",n,len(rows),flush=True)
    else:raise ValueError(label)
def query(n,h,arm):
    a,d=prediction(n,h)
    if arm=="K5":
        mesh=d/"surface.ply";assert sha(mesh)==a["mesh"]
    else:
        assert arm=="DP" and n in SIX
        import open3d as o
        import numpy as np
        q=read(AUTH/f"receipt/scan{n}/evaluated.json")
        src=AUTH/f"output/DTU/scan{n}_mast3r_sfm_small_overlap/train/ours_10000/culled_mesh.ply"
        assert q["plan"]==L.QHASH and sha(src)==q["world"]["sha"]
        mesh=safe(GEO/f"scan{n}/DP/dp-world-m.ply")
        mesh.parent.mkdir(parents=True,exist_ok=True)
        g=o.io.read_triangle_mesh(str(src));x=np.asarray(g.vertices).copy()
        assert len(x)==q["world"]["vertices"] and len(g.triangles)==q["world"]["faces"] and np.isfinite(x).all()
        g.scale(.001,center=(0.,0.,0.))
        if not mesh.exists():assert o.io.write_triangle_mesh(str(mesh),g)
        b=o.io.read_triangle_mesh(str(mesh));delta=float(abs(np.asarray(b.vertices)*1000.-x).max())
        assert delta<1.e-8 and np.array_equal(np.asarray(b.triangles),np.asarray(g.triangles))
        put(mesh.with_suffix(".json"),dict(input_sha=sha(src),output_sha=sha(mesh),unit="m",max_error_mm=delta))
    return mesh
def direct(n,arm,h):
    from . import r39_formal as F
    import torch,cv2,numpy as np
    assert n in PART[GPU] and arm in ("K5","DP")
    g=ground(n)
    out=safe(GEO/f"scan{n}"/arm);out.mkdir(exist_ok=True,parents=True)
    mesh=query(n,h,arm)
    src=out/"output"
    torch.set_num_threads(2);cv2.setNumThreads(1)
    note=dict(scan=n,arm=arm,mesh=sha(mesh),seal=h,truth=g,seed=23,code=sha(HERE))
    put(out/"request.json",note)
    if not (src/"metrics.json").exists():
        with patch.object(F,"home",lambda:OUT),patch.object(F,"dataset",dataset):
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
    print("K15_CD",n,arm,r["keep"],r["F1"],r["F5"],r["cap20"],sha(out/"proof.json"),flush=True)
def bank(n):
    from . import r34_fov as V
    if n not in NEW:
        ns=DEV if n in DEV else SIX
        assert V.ALL==TEST
        b,proof,_,_=V.bank34(n,ns,V.target(ns))
        assert set(x[0] for x in b)==set(TEST)
        return b,proof
    from .r32_motion import T
    from .r32_sources import _calibration,_read
    import torch,cv2,numpy as np
    cam=safe(IN/f"scan{n}/cameras.npz");assert sha(cam)==read(L.SRC/f"scan{n}.checks.json")["camera"]
    d=safe(TRUTH/f"scan{n}");ix=read(d/"images.json");dp=read(d/"depth/index.json")
    assert set(map(int,dp["members"]))==set(TEST) and len(ix)==50 and dp["scan"]==n
    def image(k):
        p=safe(d/k)
        assert sha(p)==ix[k]["sha256"] and p.stat().st_size==ix[k]["size"]
        assert ix[k]["source"]==f"{L.REV}/scan{n}/{k}"
        return p,ix[k]["sha256"]
    seq=[];proof={}
    with np.load(cam,allow_pickle=False) as a:
        for v in TEST:
            f,h=image(f"image/{v:06d}.png");m,g=image(f"mask/{v:03d}.png")
            im=_read(f,3);mask=cv2.imread(str(m),cv2.IMREAD_GRAYSCALE)>127
            assert im.dtype==np.uint8 and im.shape==(1200,1600,3) and .005<mask.mean()<.9999
            k,e,_,_=_calibration(dict(camera_id=v,size=[1600,1200]),a);e[:3,3]*=.001
            z=dp["members"][str(v)];assert z["file"]==f"depth_map_{v:04d}.pfm"
            pf=safe(d/"depth"/z["file"]);assert sha(pf)==z["sha256"]
            with pf.open("rb") as fp:
                assert fp.readline().strip()==b"Pf" and fp.readline().split()==[b"1600",b"1200"] and float(fp.readline().strip())==-1.
                y=np.fromfile(fp,"<f4").reshape(1200,1600)[::-1].copy()
            assert np.isfinite(y).all() and mask.shape==y.shape
            areas={}
            for field,b in [("whole",np.ones_like(mask)),("fg",mask)]:
                support=cv2.erode(b.astype("u1"),np.ones((11,11),"u1"))[5:-5,5:-5]
                areas[field]=(T(b,torch.bool),T(support,torch.bool))
            seq.append((v,k,e,T(im)/255.,T(y),areas))
            proof[str(v)]=dict(rgb=h,depth=z["sha256"],mask=g,K=k.tolist(),w2c=e.tolist())
    return seq,proof
def views(n,h):
    from .r46_kviews import M,R,Q,V,torch,rec,mean
    from . import r34_fov as F
    R.setup();assert n in PART[GPU] and F.measure is V.measure
    a,p=prediction(n,h)
    d=safe(READ/f"scan{n}");d.mkdir(parents=True,exist_ok=True)
    if (d/"verified.json").is_file():
        w=rec.verify(d);assert w["request"]["seal"]==h and w["request"]["trial"]==a;return
    torch.cuda.reset_peak_memory_stats()
    start=R.now()
    with torch.no_grad():
        model=M.fetched(p,a["model"])
        assert model.manifest["geometry"]==a["geometry"]
        data,proof=bank(n)
        req=dict(scan=n,seal=h,trial=a,source=sha(HERE),metric=sha(Path(F.measure.__code__.co_filename)),
                 bank=sha(Path(F.__file__)),engine=sha(Path(R.__file__)),test=list(TEST),truth=proof)
        put(d/"request.json",req)
        rows=[];digests=[]
        for v,k,e,im,y,s in data:
            assert set(s)=={"fg","whole"}
            view=R.P.View("score",k,e,1200,1600,"readout",-1);c=Q.center(view)
            with M.strict():r=R.render(Q.uniform(model.geo,model.run(c)),view)
            hashes={key:V.msha(r[key]) for key in ("z","id","alpha","rgb")}
            digests.append(dict(scan=n,camera=v,arm="K5",**hashes))
            parts=V.measure(n,"K5",v,0.,r["rgb"],r["z"],r["alpha"],im,y,s)
            assert len(parts)==2
            for z in parts:
                z.update(hit5=z["within5"]/z["n"],miss_rate=z["miss"]/z["n"])
                if z["part"]=="whole":assert z["pixels"]==1920000
                assert all(math.isfinite(z[x]) for x in ("psnr","ssim","L5","L200","hit5","miss_rate"))
            rows+=parts
    assert len(rows)==50 and len(digests)==25
    summary=dict(scan=n,arm="K5")
    for part in ("whole","fg"):
        x=[r for r in rows if r["part"]==part]
        assert len(x)==25 and sorted(r["camera"] for r in x)==list(TEST)
        for key in ("psnr","ssim","L5","L200","hit5","miss_rate"):summary[part+"_"+key]=mean(z[key] for z in x)
    files=[d/"request.json"]
    for tag,data in [("metrics",rows),("hash",digests),("summary",[summary])]:
        f=d/(tag+".csv");rec.table(f,data);files.append(f)
    rec.seal(d,req,files,elapsed=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print("K15_VIEWS",n,summary["whole_psnr"],summary["fg_psnr"],sha(d/"verified.json"),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["geometry","depth","photo","K5","DP","views"])
    p.add_argument("--seal",required=True);p.add_argument("--scan",nargs="+",choices=ALL,type=int)
    a=p.parse_args();h=a.seal;lock(h)
    if a.action in ("geometry","depth","photo"):return getdata(a.action,h)
    assert GPU in PART and a.scan and set(a.scan)<=set(PART[GPU])
    for n in a.scan:
        if a.action=="views":views(n,h)
        else:direct(n,a.action,h)
if __name__=="__main__":main()
