"""47K. Original unseeded DP-GS eval.py on fixed world-mm K5 meshes, without extra mask culling."""
from pathlib import Path
import os,sys,re,json,hashlib,time,math,subprocess,datetime
R=Path("/UNICOMFS/sysu_xdliang_5/VRLab")
B=R/"sparse-round47/job-18193332"
K=B/"results/47K-k5"
Q=R/"sparse-round46/job-18193332/results/46Q-author/native1"
DP=R/"sparse-round46/job-18193332/external/dp-gs-dc1ce835"
GT=R/"sparse-round2/job-911430/eval-dtu"
OLD=(24,37,40,106)
SIX=(55,63,65,69,83,97)
NEW=(105,110,114,118,122)
PLAN="2bad1d48120f1b34c25db70c72872a632a5e3f8f81fbc96bde9522669c3e1b39"
READ=lambda f:json.loads(f.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as fp:
        for b in iter(lambda:fp.read(4194304),b""):h.update(b)
    return h.hexdigest()
def save(f,v):
    assert f.resolve()==f and K in f.parents and f.parent.is_dir()
    if f.exists():assert READ(f)==v
    else:
        tmp=f.with_suffix(".draft")
        with tmp.open("x") as w:json.dump(v,w,sort_keys=True,indent=2,allow_nan=False)
        tmp.replace(f)
def main(ns,h,root):
    assert Path.cwd()==DP and DP.resolve()==DP and __debug__
    assert sha(Q/"plan.json")=="85c11f253ddfb76188be948c3b0a970577161118b600ce8ed95ea960d9dcb6f7"
    assert sha(K/"plan.json")==PLAN and sha(K/"sealed.json")==h
    sealed=READ(K/"sealed.json");assert sealed["plan"]==PLAN
    script="scripts/dtu_eval/eval.py";q=READ(Q/"plan.json")
    assert sha(DP/script)==q["source"][script] and DP in (DP/script).resolve().parents
    assert len(ns)==len(set(ns)) and set(ns)<=set(SIX+OLD+NEW)
    for n in ns:
        trial=sealed["trials"][str(n)]
        d=K/f"fixed23/scan{n}/K5"
        a=d/"output";path=a/"mesh-in-dtu-mm.ply"
        proof=d/"proof.json"
        for _ in range(900):
            if proof.is_file():break
            time.sleep(3)
        v=READ(proof)
        assert sha(path)==v["out"][path.name] and path.resolve()==path and K in path.parents
        orig=READ(d/"request.json")
        assert sha(d/"request.json")==v["request"] and orig["seal"]==h and trial["mesh"]==orig["mesh"]
        assert sha(a/"metrics.json")==v["out"]["metrics.json"]
        meta=READ(a/"metrics.json")["inputs"]
        assert meta["metres_to_mm"]==1000 and meta["scan"]==n and meta["mesh"]==trial["mesh"]
        gt=GT if n in SIX else root/"data/dtu_mesh_eval" if n in OLD else B/"truth/dtu_mesh_eval"
        assert gt.resolve()==gt and R in gt.parents and len(orig["truth"])==3
        assert all(sha(gt/k)==meta["truth"][Path(k).name]==v for k,v in orig["truth"].items())
        dest=K/f"author/scan{n}"
        assert dest.resolve()==dest and K in dest.parents
        dest.mkdir(exist_ok=True,parents=True)
        cmd=["python",script,"--data",str(path),"--scan",str(n),"--mode","mesh","--dataset_dir",str(gt),"--vis_out_dir",str(dest)]
        req=dict(scan=n,proof=sha(proof),seal=h,gt=orig["truth"],input=sha(path),evaluator=sha(DP/script),cmd=cmd)
        save(dest/"request.json",req)
        if not (dest/"status.json").exists():
            print("K15_UPSTREAM_START",n,flush=True)
            start=time.monotonic()
            with (dest/"evaluate.log").open("xb") as fp:
                p=subprocess.run(cmd,cwd=DP,stdout=fp,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            save(dest/"status.json",dict(rc=p.returncode,elapsed=time.monotonic()-start,log=sha(dest/"evaluate.log")))
        st=READ(dest/"status.json");assert st["rc"]==0 and st["log"]==sha(dest/"evaluate.log")
        f=dest/"results.json";res=READ(f)
        assert all(math.isfinite(v) and 0<=v<20 for v in res.values())
        assert math.isclose(res["overall"],.5*(res["mean_d2s"]+res["mean_s2d"]))
        vis={k.name:sha(k) for k in dest.glob("vis_*.ply")};assert len(vis)==2 and sha(path)==req["input"]
        save(dest/"verified.json",dict(scan=n,source=sha(dest/"request.json"),scores=res,results=sha(f),status=sha(dest/"status.json"),vis=vis))
        print("K15_UPSTREAM_OK",n,res["overall"],sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    main(list(map(int,sys.argv[3:])),sys.argv[1],Path(sys.argv[2]))
