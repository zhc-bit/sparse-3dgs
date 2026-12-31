"""Evaluate matched, calibrated five-input surfaces in the DP-GS T&T environment.
Use only five fixed camera centers for the coordinate transform, never R182's ten.
"""
import argparse, csv, hashlib, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import r183_dpgs as D
import r185_eval_unposed as U
from r183_dpgs import load, save, sha, need


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=("MAtCha","Pile"))
    parser.add_argument("scene",choices=D.SCENES)
    a=parser.parse_args()
    m,s=a.method,a.scene
    r=Path(os.environ["R"])
    need(r.resolve()==r and any(k in r.parents for k in D.ROOTS),"root")
    base,work=r/"eval/R182"/s,r/"protocol183"
    count,tau=D.SCENES[s]
    key="R185-"+m
    candidates=list((r/"out"/key/s).glob("attempt-*/complete.json"))
    need(len(candidates)==1,"one sealed model required")
    d=candidates[0].parent
    need(d.resolve()==d,"source path")
    complete=load(candidates[0])
    files,world,cfg=[complete[k] for k in ("files","world","config")]
    mesh=d/D.METHODS[m][1]
    need(cfg["scene"]==s and cfg["N"]==world["sources"]==5 and
         sha(mesh,files[D.METHODS[m][1]])==world["sha"],"mesh or count")
    rec=load(d/"inputs.json",files["inputs.json"])
    inp=r/"tnt5"/s/"input.json"
    data=load(inp,rec["input_sha256"])
    ids=[i*(count//4) for i in range(5)]
    photos=data["photos"]
    need(str(inp)==rec["input"] and data["n_all"]==count and rec["scene"]==data["scene"]==s
         and len(photos)==len(rec["cameras"])==5,"source count")
    for i,p,c in zip(ids,photos,rec["cameras"]):
        need(p["name"]==c["name"]=="%06d.jpg"%(i+1) and p["sha256"]==c["sha256"]
             and p["K"]==c["native_K" if m=="Pile" else "original_K"]
             and p["E"]==c["original_w2c"],"source calibration")
        sha(inp.parent/"images"/p["name"],p["sha256"])
    if m=="MAtCha":
        need(cfg["posed"] and rec["input_calibration"] and cfg["refinement_steps"]==7000 and
             cfg["interpolate_views"] and not rec["input_points"] and not rec["input_tracks"],"pose protocol")
        for k in ("config.json","sfm.json","sfm/cameras.json","align.json","refine.json","mesh.json","upstream.json"):
            sha(d/k,files[k])
        need(load(d/"upstream.json")["commit"]=="b119fd96e484fc81eb40623c1ea92ad3dbd3c21e","upstream")
    else:
        need(cfg["sources"]==5 and rec["frame_indices"]==ids,"pile frame numbers")
    path,truth=U.get_truth(base,s)
    for name,digest in truth.items():
        sha(base/name,digest)
    traj=base/(s+"_COLMAP_SfM.log")
    ref=U.track(traj,count,ids)
    metric=np.loadtxt(base/(s+"_trans.txt"))[:3,:3]
    known=U.validate(np.linalg.inv(np.array([p["E"] for p in photos],dtype=float)))
    diag=U.diagnostic(known,ref,metric)
    tr=np.asarray(diag["to_official_colmap"])
    need(np.isfinite(tr).all() and np.linalg.det(tr[:3,:3])>0,"similarity")
    run=work/"tnt_eval/run.py"
    need(run==run.resolve(),"upstream path")
    for k,pin in U.PINS.items():
        b=(run.parent/k).read_bytes()
        need(hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()==pin,k)
    out=work/"out"/key/s/("eval-%d"%time.time_ns())
    need(out.resolve()==out,"output")
    out.mkdir(parents=True)
    print("R185_BEGIN",m,s,out,diag,flush=True)
    save(out/"poses.json",dict(ids=ids,diagnostic=diag))
    ply=out/"eval_input.ply"
    converted=D.convert(mesh,ply,world,tr)
    args=[sys.executable,"-B","-u",str(run),"--dataset-dir",str(base),"--traj-path",str(traj),
          "--ply-path",str(ply),"--out-dir",str(out)]
    seal=dict(attempt=str(d),input_sha256=rec["input_sha256"],mesh_sha256=world["sha"],
              complete_sha256=sha(d/"complete.json"),method=key,scene=s)
    info=dict(method=key,scene=s,tau_m=tau,sources=5,posed=True,mesh=str(mesh),seal=seal,
              truth_sha256=truth,original_to_official_colmap=tr.tolist(),python=sys.version,
              open3d=getattr(D.o,"__version__","binary"),numpy=np.__version__,argv=args,
              upstream={p.name:sha(p) for p in sorted(run.parent.glob("*.py"))},
              converted=converted,alignment_sha256=sha(out/"poses.json"),
              driver_sha256=sha(Path(__file__).absolute()),helpers=[sha(Path(p.__file__)) for p in (D,U)])
    save(out/"prepared.json",info)
    t=time.monotonic()
    with (out/"run.log").open("xb") as log:
        subprocess.run(args,cwd=str(out),stdout=log,stderr=subprocess.STDOUT,check=True)
    with (out/"result.csv").open(newline="") as f:
        row,=list(csv.DictReader(f))
    p,rc,f1=[float(row[k]) for k in ("precision","recall","fscore")]
    prf=np.loadtxt(out/(s+".prf_tau_plotstr.txt"))
    need(all(0<=x<=1 for x in (p,rc,f1)) and p+rc>0 and abs(f1-2*p*rc/(p+rc))<1.e-12
         and np.allclose(prf[:4],[p,rc,f1,tau]),"invalid score")
    sha(mesh,world["sha"])
    sha(ply,converted["sha256"])
    info.update(precision=p,recall=rc,f1=f1,result_sha256=sha(out/"result.csv"),
                log_sha256=sha(out/"run.log"),score_seconds=time.monotonic()-t)
    save(out/"receipt.json",info)
    ply.unlink()
    print("R185_SCORE",m,s,p,rc,f1,out/"receipt.json",sha(out/"receipt.json"),flush=True)


if __name__=="__main__":
    main()
