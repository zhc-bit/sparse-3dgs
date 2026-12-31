"""Isolated posed MAtCha TSDF diagnostic on the exact R182 7k checkpoint.

MAtCha env: python -Bu r183_multires.py Truck
R183 py37:  python -Bu r183_multires.py Truck --score
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

V = Path("/UNICOMFS/sysu_xdliang_5/VRLab")
PC = "model/point_cloud/iteration_7000/point_cloud.ply"
POST = "mesh/multires_tsdf_post.ply"
RAW = "mesh/multires_tsdf.ply"
WRAPPER = "scripts/extract_tsdf_mesh.py"
IMPL = "2d-gaussian-splatting/render_multires.py"
YAML = "configs/multiresolution_tsdf/default.yaml"
PINS = {WRAPPER:"f134674f7153e05a87a45dd69e312dae6b23a1e9",
        IMPL:"c646cff70ae672a67a2503614d7a3cd4a2ac9733",
        YAML:"4b01da54a8b552f8cf500839078f45d3cd37245c"}


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def sha(p, expected=None):
    need(p.resolve()==p and p.is_file(),p)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    val = h.hexdigest()
    need(expected is None or expected==val, "changed "+str(p))
    return val


def read(p, h=None):
    sha(p,h)
    return json.loads(p.read_bytes())


def save(p,data):
    with p.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def checkpoint(r,s):
    items = sorted((r/"out/R182-MAtCha"/s).glob("attempt-*/complete.json"))
    need(len(items)==1,"one sealed posed run required")
    old = items[0].parent
    c = read(items[0])
    cfg = c["config"]
    need(cfg["posed"] and cfg["scene"]==s and cfg["N"]==10 and cfg["refinement_steps"]==7000,
         "wrong checkpoint")
    keys = [PC,"model/cfg_args","sfm/cameras.json",
            *["sfm/sparse/0/"+n+".bin" for n in ("cameras","images","points3D")],
            *["sfm/images/%06d.png"%i for i in range(10)]]
    files = {k:sha(old/k,c["files"][k]) for k in keys}
    return old,dict(source=str(old),complete_sha256=sha(items[0]),files=files,scene=s,
                    input_sha256=cfg["input_sha256"],iteration=7000)


def extract(root,old,ref,d):
    import r182_matcha as M
    repo = Path(read(old/"upstream.json",read(old/"complete.json")["files"]["upstream.json"])["repo"])
    need(repo.resolve()==repo and V in repo.parents and root in M.HERE.parents,"repo")
    for k,h in PINS.items():
        buf = (repo/k).read_bytes()
        need(hashlib.sha1(b"blob %d\0"%len(buf)+buf).hexdigest()==h,k)
    env = dict(os.environ,GIT_OPTIONAL_LOCKS="0",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",
               PYTHONHASHSEED="601",WANDB_MODE="disabled",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               GRADIO_ANALYTICS_ENABLED="False",CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTHONPATH=os.pathsep.join([str(repo),str(repo/"2d-gaussian-splatting"),os.getenv("PYTHONPATH","")]))
    for k in ("HOME","TMPDIR","XDG_CACHE_HOME","MPLCONFIGDIR","TORCH_HOME","HF_HOME","CUDA_CACHE_PATH","TORCH_EXTENSIONS_DIR"):
        p = root/"utmp"/("m"+d.name[-10:]) if k=="TMPDIR" else d/"cache"/k
        need(p.resolve()==p,"cache path")
        p.mkdir(exist_ok=True,parents=True)
        env[k] = str(p)
    env.update(TMP=env["TMPDIR"],TEMP=env["TMPDIR"])
    upstream = M.upstream(repo,env)
    upstream["files"].update({k:sha(repo/k) for k in PINS})
    save(d/"upstream.json",upstream)
    # A local copy prevents the COLMAP loader writing points3D.ply into the old run.
    # The upstream default loads the last iteration, so expose only iteration_7000.
    for k,h in ref["files"].items():
        dst = d/k
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(old/k,dst)
        sha(dst,h)
    wd = d/"work"
    wd.mkdir()
    for k in ("scripts","configs","mast3r","Depth-Anything-V2","matcha","2d-gaussian-splatting"):
        need(V in (repo/k).resolve(strict=True).parents,k)
        (wd/k).symlink_to(repo/k,target_is_directory=True)
    cmd = [str(repo/WRAPPER),"--mast3r_scene",str(d/"sfm"),"--model_path",str(d/"model"),
           "--output_path",str(d/"mesh"),"--config","default"]
    save(d/"request.json",dict(command=cmd,reference=ref,driver=sha(Path(__file__).absolute()),
                               adapter=sha(M.HERE),device=env.get("CUDA_VISIBLE_DEVICES")))
    start = time.monotonic()
    with (wd/"stage.log").open("xb") as log:
        subprocess.run([sys.executable,"-Bu","-c",M.RUN,"multires",*cmd],env=env,cwd=str(wd),
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    seconds = time.monotonic()-start
    actual = read(wd/"actual.json")
    need(actual[1:]==[IMPL,"--source_path",str(d/"sfm"),"--model_path",str(d/"model"),
          "--output_dir",str(d/"mesh"),"--depth_ratio","1.0","--num_cluster","50","--mesh_res","1024",
          "--multires_factors","2","8","16","--skip_train","--skip_test"],"upstream arguments")
    need(b"Loading trained model at iteration 7000" in (wd/"stage.log").read_bytes(),"not iteration 7000")
    for k,h in ref["files"].items():
        sha(old/k,h)
        sha(d/k,h)
    files = {k:sha(d/k) for k in ("upstream.json","request.json","work/actual.json","work/stage.log",RAW,POST)}
    raw,post = M.mesh_stats(d/RAW),M.mesh_stats(d/POST)
    save(d/"complete.json",dict(method="MAtCha-TSDF",diagnostic=True,reference=ref,raw=raw,world=post,
                                files=files,argv=actual,seconds=seconds))
    print("R183_TSDF_MESH",ref["scene"],post["vertices"],post["faces"],d,sha(d/"complete.json"),flush=True)


def score(root,old,ref,d,out):
    import r183_dpgs as D
    x,s = root/"protocol183",ref["scene"]
    base = root/"eval/R182"/s
    tau = D.SCENES[s][1]
    done = read(d/"complete.json")
    need(done["reference"]==ref and done["method"]=="MAtCha-TSDF","training provenance")
    for k,h in done["files"].items():
        sha(d/k,h)
    need(done["files"][POST]==done["world"]["sha"],"postprocessed mesh")
    refs = sorted((x/"out/MAtCha"/s).glob("eval-*/receipt.json"))
    need(len(refs)==1,"one frozen R183 MAtCha score required")
    primary = read(refs[0])
    need(primary["scene"]==s and primary["method"]=="MAtCha" and
         primary["seal"]["complete_sha256"]==ref["complete_sha256"] and
         primary["seal"]["input_sha256"]==ref["input_sha256"] and primary["tau_m"]==tau,
         "wrong main score")
    sha(refs[0].parent/"result.csv",primary["result_sha256"])
    scripts = x/"tnt_eval"
    hashes = {p.name:sha(p) for p in sorted(scripts.glob("*.py"))}
    need(hashes==primary["upstream"] and primary["open3d"]==getattr(D.o,"__version__","binary") and
         primary["numpy"]==np.__version__,"evaluator drift")
    for k,h in primary["truth_sha256"].items():
        sha(base/k,h)
    src = Path(primary["source"])
    need(src.parent==base/"MAtCha"/old.name,"reference coordinates")
    alignment = read(src/"alignment.json",primary["alignment_sha256"])
    need(alignment["aligned"] and alignment["original_to_official_colmap"]==primary["original_to_official_colmap"],
         "coordinate drift")
    tr = np.array(alignment["original_to_official_colmap"])
    ply = out/"eval_input.ply"
    converted = D.convert(d/POST,ply,done["world"],tr)
    args = [sys.executable,"-B","-u",str(scripts/"run.py"),"--dataset-dir",str(base),
            "--traj-path",str(base/(s+"_COLMAP_SfM.log")),"--ply-path",str(ply),"--out-dir",str(out)]
    info = dict(method="MAtCha-TSDF",diagnostic=True,scene=s,reference=ref,argv=args,
                main_receipt=str(refs[0]),main_sha256=sha(refs[0]),main_f1=primary["f1"],
                complete_sha256=sha(d/"complete.json"),mesh_sha256=done["world"]["sha"],tau_m=tau,
                truth_sha256=primary["truth_sha256"],original_to_official_colmap=tr.tolist(),converted=converted,
                upstream=hashes,driver=sha(Path(__file__).absolute()),converter=sha(Path(D.__file__).absolute()),
                open3d=primary["open3d"],numpy=np.__version__,python=sys.version)
    save(out/"prepared.json",info)
    start = time.monotonic()
    with (out/"run.log").open("xb") as log:
        subprocess.run(args,cwd=str(out),stdout=log,stderr=subprocess.STDOUT,check=True)
    with (out/"result.csv").open(newline="") as f:
        row, = list(csv.DictReader(f))
    p, rc, f1 = [float(row[k]) for k in ("precision","recall","fscore")]
    raw = np.loadtxt(out/(s+".prf_tau_plotstr.txt"))
    need(all(0<=v<=1 for v in (p,rc,f1)) and p+rc>0 and abs(f1-2*p*rc/(p+rc))<1.e-12 and
         np.allclose(raw[:4],[p,rc,f1,tau],atol=1.e-12,rtol=0),"PRF or threshold")
    sha(d/POST,done["world"]["sha"])
    sha(ply,converted["sha256"])
    delta = (f1-primary["f1"])*100
    info.update(precision=p,recall=rc,f1=f1,tsdf_minus_tetra_pp=delta,result_sha256=sha(out/"result.csv"),
                log_sha256=sha(out/"run.log"),score_seconds=time.monotonic()-start)
    save(out/"receipt.json",info)
    ply.unlink()
    print("R183_TSDF_SCORE",s,p,rc,f1,delta,out/"receipt.json",sha(out/"receipt.json"),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",choices=["Truck","Caterpillar","Barn","Ignatius"])
    ap.add_argument("--score",action="store_true")
    a = ap.parse_args()
    r = Path(os.environ["R"])
    need(r==V/"final-31184330" and r.resolve()==r,"workspace")
    old,ref = checkpoint(r,a.scene)
    base = r/"protocol183/multires"/a.scene
    if a.score:
        options = sorted(base.glob("attempt-*/complete.json"))
        need(len(options)==1,"one sealed diagnostic required")
        d = options[0].parent
        out = d/("score-%d"%time.time_ns())
    else:
        d = out = base/("attempt-%d"%time.time_ns())
    need(out.resolve()==out,"output path")
    out.mkdir(parents=True)
    print("R183_TSDF_BEGIN",a.scene,out,flush=True)
    try:
        if a.score:
            score(r,old,ref,d,out)
        else:
            extract(r,old,ref,d)
    except BaseException:
        with (out/"failure.log").open("x") as log:
            traceback.print_exc(file=log)
        raise


if __name__=="__main__":
    main()
