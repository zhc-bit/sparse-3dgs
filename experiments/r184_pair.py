"""Pair the untouched FatesGS DTU metric before and after the official input-mask cull.
Run in the same directory as the pinned r184_cull.py (or its SHA-named copy).
Only the intersection of validation checks across all fifteen scenes can be reported.
"""
import concurrent.futures as cf
import csv, functools, hashlib, json, math, multiprocessing as mp, os, runpy
import shutil, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
here=Path(__file__).resolve()
base=here.with_name("75a0f7de654a031d5c4dfea12a0aa2391707c0f2.py")
if not base.exists():
    base=here.with_name("r184_cull.py")
assert hashlib.sha256(base.read_bytes()).hexdigest()=="46a08e3d1c4d7c5b58c0a46b285b386f9c7d326cbc6805f0afe45bd5897d969c"
b=NS(**runpy.run_path(str(base)))
sha,put=b.sha,b.put
T=b.R/"pair184c"
assert T.resolve()==T and b.R in here.parents
T.mkdir(exist_ok=True)
old={q["scan"]:q["receipt_row"] for q in b.batch["rows"]}

def files(n):
    return T/f"scan{n}"
def read(p):
    return json.loads(p.read_bytes())
def prepare(n,mods):
    np,cv,d,e=mods
    src=b.J/f"data/small_overlap/scan{n}"
    root=files(n)
    root.mkdir(exist_ok=True)
    c=src/"cameras.npz"
    assert sha(c)==old[n]["camera"],(n,sha(c),old[n]["camera"])
    orig=b.mesh(n)
    a=np.load(c,allow_pickle=False)
    keys={q+str(i):a[q+str(v)] for i,v in enumerate(b.IDS) for q in ("world_mat_","scale_mat_")}
    prev=b.T/root.name
    path=prev if (prev/"cull.json").exists() else root
    masks=[]
    counts=[]
    for v in b.IDS:
        k=f"scan{n}/mask/{v:03d}.png"
        m=b.T/k
        assert sha(m)==b.HASHES[k]
        mask=cv.imread(str(m))[:,:,0]
        alpha=cv.imread(str(src/f"images/{v:04d}.png"),-1)[:,:,3]
        assert mask.shape==(1200,1600) and alpha.shape==(1162,1554)
        crop=mask[38:,46:]
        w=(crop>0)!=(alpha>0)
        assert np.all(crop[w].astype(int)+alpha[w].astype(int)==1),(n,v)
        counts.append(int(w.sum()))
        masks.append(sha(m))
        if path==root:
            (root/"mask").mkdir(exist_ok=True)
            p=root/"mask"/m.name
            if not p.exists(): os.link(m,p)
            assert sha(p)==sha(m)
    assert sorted(sha(p) for p in (path/"mask").glob("*.png"))==sorted(masks)
    cam=path/"cameras.npz"
    if path==root and not cam.exists():
        np.savez(cam,**keys)
    z=np.load(cam,allow_pickle=False)
    assert set(z.files)==set(keys) and all(np.array_equal(z[k],v) for k,v in keys.items())
    culled=path/"culled_mesh.ply"
    raw=root/"raw_mm.ply"
    if not (root/"verify.json").exists():
        if path==root:
            d.cull_scan(str(orig),str(culled),b.IDS,str(root))
        else:
            meta=read(prev/"cull.json")
            assert meta["source_K"]==sha(c) and meta["K"]==sha(cam) and meta["views"]==b.IDS
            assert meta["mask"]==masks and meta["original"]==sha(orig) and meta["culled"]==sha(culled)
            assert meta["code"]==sha(Path(d.__file__))
        m=d.trimesh.load(orig)
        mat=keys["scale_mat_0"].astype(np.float32)
        m.vertices=m.vertices*mat[0,0]+mat[:3,3][None]
        m.export(str(raw))
        a0,a1=len(m.faces),len(d.trimesh.load(culled).faces)
        assert 0<a1<=a0
        if n in (24,40):
            assert sha(culled)==sha(b.Q/root.name/"culled_mesh.ply")
        put(root/"verify.json",dict(n=n,driver=sha(here),original=sha(orig),raw=sha(raw),culled=sha(culled),path=str(culled),
           mask=masks,views=b.IDS,mask_diff01=counts,camera=sha(c),camera_mapped=sha(cam),faces=[a0,a1],upstream=sha(Path(d.__file__))))
    meta=read(root/"verify.json")
    assert meta["driver"]==sha(here) and meta["raw"]==sha(raw) and meta["culled"]==sha(culled)
    print("CHECK",n,counts,meta["faces"],flush=True)

def score(n,mode):
    np,cv,d,e=b.modules()
    root=files(n)
    meta=read(root/"verify.json")
    f=root/"raw_mm.ply" if mode=="raw" else Path(meta["path"])
    assert meta["driver"]==sha(here) and meta[mode]==sha(f)
    a=NS(data=str(f),scan=n,mode="mesh",dataset_dir=str(b.J/"data/dtu_mesh_eval"),vis_out_dir=str(root),
         downsample_density=.2,patch_size=60,max_dist=20,visualize_threshold=10)
    rng=np.random.default_rng
    counts=[]
    code=e.eval_scene.__code__
    def collect(frame,event,arg):
        if event=="return" and frame.f_code is code and arg is not None:
            for name in ("dist_d2s","dist_s2d"):
                z=frame.f_locals[name].reshape(-1)
                assert len(z) and np.isfinite(z).all() and (z>=0).all()
                counts.append([int(len(z)),int((z<=1).sum()),int((z<=5).sum()),float(z[z<20].mean()),int((z==1).sum()),int((z==5).sum())])
    with patch.object(mp,"Pool",functools.partial(mp.Pool,processes=2)),patch.object(np.random,"default_rng",lambda seed=None:rng(23 if seed is None else seed)),patch.object(e,"write_vis_pcd",lambda *args,**kwargs:None):
        sys.setprofile(collect)
        try: x,y,cd=map(float,e.eval_scene(a))
        finally: sys.setprofile(None)
    assert abs((x+y)/2-cd)<1e-9 and [r[3] for r in counts]==[x,y]
    def f1(i):
        p,r=[z[i]/z[0] for z in counts]
        return 200*p*r/(p+r) if p+r else 0.
    if n in (24,40) and mode=="culled":
        assert abs(cd-read(b.Q/root.name/"culled_mesh/metrics.json")["CD"])<.00001
    row=dict(n=n,mode=mode,CD=cd,A=x,C=y,F1=f1(1),F5=f1(2),counts=counts,seed=23,workers=2,
       verification=sha(root/"verify.json"),evaluation=sha(Path(e.__file__)),driver=sha(here),args=vars(a))
    put(root/(mode+".json"),row)
    print("SCORE",n,mode,cd,row["F1"],row["F5"],flush=True)

def report():
    rows=[]
    names=("CD","A","C","F1","F5")
    for n in b.N:
        r=files(n)
        m=read(r/"verify.json")
        assert sha(r/"raw_mm.ply")==m["raw"] and sha(Path(m["path"]))==m["culled"] and sha(b.mesh(n))==m["original"]
        pair=[]
        for v in ("raw","culled"):
            a=read(r/(v+".json"))
            assert a["n"]==n and a["mode"]==v and a["verification"]==sha(r/"verify.json") and a["driver"]==sha(here)
            pair.append(a)
        rows.append(dict(n=n,verify=m,raw=pair[0],culled=pair[1]))
    stats={}
    for v in ("raw","culled"):
        stats[v]={k:math.fsum(x[v][k] for x in rows)/len(rows) for k in names}
        with (T/(v+".csv")).open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["scan",*names])
            for x in rows: w.writerow([x["n"],*[x[v][k] for k in names]])
            w.writerow(["mean15",*[stats[v][k] for k in names]])
    checks=dict(masks=sum(sum(x["verify"]["mask_diff01"]) for x in rows),
        changed=sum(sum(i>0 for i in x["verify"]["mask_diff01"]) for x in rows),
        equal=[sum(y[i] for v in ("raw","culled") for x in rows for y in x[v]["counts"]) for i in (4,5)])
    put(T/"summary.json",dict(source=sha(b.s),driver=sha(here),checks=checks,results=rows,mean=stats))
    print("FINAL",stats,checks,sha(T/"summary.json"))

def main():
    assert shutil.disk_usage(T).free>900*10**6
    mods=b.modules()
    with cf.ThreadPoolExecutor(int(os.environ.get("PAIR_WORKERS",4))) as pool:
        jobs={}
        for n in sorted(b.N,key=lambda i:(b.T/f"scan{i}/cull.json").exists()):
            assert shutil.disk_usage(T).free>500*10**6
            prepare(n,mods)
            def one(i,v):
                p=files(i)/(v+"-"+str(time.time_ns())+".log")
                with p.open("xb") as log:
                    return subprocess.call([sys.executable,"-Bu",__file__,str(i),v],env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),stdout=log,stderr=log)
            for v in ("culled","raw"):
                if not (files(n)/(v+".json")).exists():
                    jobs[pool.submit(one,n,v)]=(n,v)
        for job in cf.as_completed(jobs):
            print("DONE",jobs[job],job.result(),flush=True)
    report()
if __name__=="__main__":
    if sys.argv[1]=="all":main()
    elif sys.argv[1]=="report":report()
    else:score(int(sys.argv[1]),sys.argv[2])
