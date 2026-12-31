"""Evaluate five-image MAtCha (unposed) with the original DP-GS scorer.
R=... python -Bu r185_eval_unposed.py Truck [--poses-only]

Only use the five predetermined pairs of camera centers to express the
unposed mesh in official COLMAP coordinates. No pose matching, rejection,
ICP or laser fit in the gauge conversion. DP-GS performs its original
trajectory registration, cropping, ICP and point scoring downstream.
Only the data checksums are reused from R182; no R182 alignment is loaded.
No posed reconstruction is needed.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import r183_dpgs as D
from r183_dpgs import load, need, save, sha


NAMES = ["%06d.png" % i for i in range(5)]
PINS = {
    "config.py": "7fa48e73ede42d3c8d0e86cbd0539e922e0cdb06",
    "evaluation.py": "31d77f4f0a1e485e12b11e914dd829a760e89d14",
    "plot.py": "e24205e0482a0bdbc224453ebad30ccab98ba99d",
    "registration.py": "f4d905e825bf11d95113d578e468ab099915ccff",
    "run.py": "e9a4a34973a0da09c6ccc5a40e2b4bc4613c6701",
    "trajectory_io.py": "fdff6c8b04b81ce4a999b4c44eeb72b37e4dbf30",
    "util.py": "1d83da74be257c9e009cc8b7ba782d2edf97d319",
}


def fit(x, y):
    """Least-squares positive Sim(3), source row points x -> target y."""
    a, b = x.mean(axis=0), y.mean(axis=0)
    u, sv, vt = np.linalg.svd((y-b).T @ (x-a))
    need(sv[0] > 0 and sv[1] > 1.e-12*sv[0], "degenerate center correspondence")
    sign = np.array([1., 1., np.sign(np.linalg.det(u @ vt))])
    rot = (u*sign) @ vt
    scale = np.dot(sign, sv) / np.square(x-a).sum()
    need(np.isfinite(scale) and scale > 0 and np.isclose(np.linalg.det(rot), 1.), "invalid scale")
    tr = np.eye(4)
    tr[:3,:3] = scale*rot
    tr[:3,3] = b - scale*rot @ a
    return tr, rot


def validate(poses, estimated=False):
    need(poses.shape == (5,4,4) and np.isfinite(poses).all() and
         np.allclose(poses[:,3], [0,0,0,1], atol=1.e-5), "invalid five c2w matrices")
    rot = poses[:,:3,:3]
    # Optimized MASt3R cameras may have small orthogonality residuals. No
    # estimated rotation enters the mesh transform, which uses centers only.
    tol = 2.e-3 if estimated else 1.e-4
    need(np.allclose(rot.transpose(0,2,1) @ rot, np.eye(3), atol=tol) and
         np.all(np.linalg.det(rot) > 0), "invalid rotation matrix")
    return poses


def pose_file(d, files, estimated=False):
    obj = load(d/"sfm/cameras.json", files["sfm/cameras.json"])
    need([Path(i).name for i in obj["filepaths"]] == NAMES, "frame order or identity changed")
    return validate(np.asarray(obj["cams2world"], dtype=float), estimated)


def track(path, count, ids):
    lines = path.read_text().splitlines()
    need(len(lines) == count*5 and all(list(map(int,lines[5*i].split()))[:2] == [i,i]
         for i in range(count)), "official log numbering")
    return validate(np.array([[list(map(float,lines[5*i+k].split()))
                               for k in range(1,5)] for i in ids]))


def stats(x):
    return dict(rmse=float(np.sqrt(np.mean(x*x))), median=float(np.median(x)),
                maximum=float(x.max()), by_frame=x.tolist())


def diagnostic(src, ref, metric):
    """Report residuals in the same gauge for estimated and given poses."""
    x, y = src[:,:3,3], ref[:,:3,3]
    tr, rot = fit(x,y)
    def residual(points):
        return np.linalg.norm((points-y) @ metric.T, axis=1)
    def angles(r):
        # Project the float32 pose estimates onto SO(3) for angle reporting only.
        mat = (r @ src[:,:3,:3]) @ ref[:,:3,:3].transpose(0,2,1)
        u, _, vt = np.linalg.svd(mat)
        return np.degrees(np.arccos(np.clip((np.trace(u @ vt, axis1=1,axis2=2)-1)/2, -1.,1.)))
    fitted = x @ tr[:3,:3].T + tr[:3,3]
    aligned = residual(fitted)
    angle = angles(rot)
    # Raw coordinates have unrelated units and origins; also give a centered,
    # scale-normalized pre-rotation diagnostic, in meters.
    xc, yc = x-x.mean(0), y-y.mean(0)
    normed = xc * (np.linalg.norm(yc)/np.linalg.norm(xc)) + y.mean(0)
    return dict(to_official_colmap=tr.tolist(), scale=float(np.linalg.norm(tr[:3,0])),
                raw_center_unscaled=stats(np.linalg.norm(x-y,axis=1)),
                centered_scale_normalized_before_rotation_m=stats(residual(normed)),
                raw_rotation_deg=stats(angles(np.eye(3))), center_m=stats(aligned),
                rotation_deg=stats(angle))


def get_truth(base, s):
    # R182 archived scene-level raw checksums with each evaluated attempt.
    # Different wrappers can add metadata. Only the data digests must agree.
    paths = sorted(base.glob("*/attempt-*/eval-*/truth.json")) + sorted(base.glob("attempt-*/eval-*/truth.json"))
    need(paths, "R182 scene truth unavailable")
    fields = [s+suffix for suffix in (".ply",".json","_trans.txt","_mapping_reference.txt","_COLMAP_SfM.log")]
    records = []
    for p in paths:
        witness = load(p.parent/"seal.json")
        need(witness.get("scene",s)==s, "wrong truth scene")
        raw = load(p)["sha256"]
        records.append({k:raw[k] for k in fields})
    need(all(v==records[0] for v in records), "conflicting raw truth digests")
    return paths[0], records[0]


def verify_source(r,d,s,count,names):
    rec, cfg = load(d/"inputs.json"), load(d/"config.json")
    inp = r/"tnt5"/s/"input.json"
    need(cfg["posed"] is False and cfg["mode"]=="unposed" and cfg["N"]==cfg["sources"]==5 and
         cfg["scene"]==rec["scene"]==s and cfg["method"]=="MAtCha" and
         rec["input_calibration"] is False and rec["input_tracks"]==rec["input_points"]==0 and
         cfg["refinement_steps"]==7000 and cfg["interpolate_views"] and str(inp)==rec["input"] and
         cfg["input_sha256"]==rec["input_sha256"], "wrong five-view run")
    manifest = load(inp,rec["input_sha256"])
    photos = manifest["photos"]
    need(manifest["scene"]==s and manifest["n_all"]==count and manifest["convention"]=="colmap"
         and manifest["extrinsic"]=="world_to_camera" and
         [p["name"] for p in photos]==names==rec["frame_names"]==cfg["frame_names"] and
         [q["name"] for q in rec["photos"]]==NAMES and
         sorted(p.name for p in (d/"source").iterdir())==NAMES==sorted(rec["source"]), "RGB mapping")
    for p,q in zip(photos,rec["photos"]):
        need(p["file"]=="images/"+p["name"],"image path")
        sha(inp.parent/p["file"],p["sha256"])
        need(sha(d/"source"/q["name"],q["sha256"])==rec["source"][q["name"]], "mismatched RGB")
    return rec, cfg, photos


def score(r, work, d, out, s, only):
    base = r/"eval/R182"/s
    count, tau = D.SCENES[s]
    ids = [i*(count//4) for i in range(5)]
    need(len(set(ids))==5 and ids[-1]<count, "scene selection")
    names = ["%06d.jpg"%(i+1) for i in ids]
    rec, cfg, photos = verify_source(r,d,s,count,names)
    path, truth = get_truth(base,s)
    traj = base/(s+"_COLMAP_SfM.log")
    raw = base/(s+"_trans.txt")
    for p in (traj,raw):
        sha(p, truth[p.name])
    ref = track(traj,count,ids)
    raw_tr = np.loadtxt(raw)
    need(raw_tr.shape==(4,4) and np.isfinite(raw_tr).all() and
         np.allclose(raw_tr[3],[0,0,0,1]),"invalid metric mapping")
    metric = raw_tr[:3,:3]
    need(np.linalg.det(metric)>0, "invalid reference scale")
    sfm = load(d/"sfm.json")
    unposed = pose_file(d,sfm["files"],estimated=True)
    estimated = diagnostic(unposed,ref,metric)
    # Original camera matrices are checked and reported only after training.
    # They do not enter the unposed mesh conversion.
    known = validate(np.linalg.inv(np.array([p["E"] for p in photos],dtype=float)))
    given = diagnostic(known,ref,metric)
    details = dict(scene=s, files=NAMES, original_files=names, log_indices=ids,
                   rule="positive Sim(3), all 5 fixed center pairs to official log, no reassignment or rejection",
                   units="raw pre-fit origins, scales, axes arbitrary; compare only post-fit errors",
                   unposed=estimated, manifest_calibration_only=given, truth_manifest=str(path),
                   truth_manifest_sha256=sha(path), truth_sha256=truth, sfm_sha256=sha(d/"sfm.json"),
                   input_sha256=rec["input_sha256"], cameras_sha256=sha(d/"sfm/cameras.json"))
    save(out/"poses.json",details)
    for k in ("manifest_calibration_only","unposed"):
        v = details[k]
        print("R185_CAM", s, k, "rmse_m", v["center_m"]["rmse"], "max_m", v["center_m"]["maximum"],
              "median_deg", v["rotation_deg"]["median"], "max_deg", v["rotation_deg"]["maximum"], flush=True)
    if only:
        return
    complete = load(d/"complete.json")
    files, world = complete["files"], complete["world"]
    need(complete["config"]==cfg and world["sources"]==5, "unposed completion")
    for k in ("inputs.json","config.json","upstream.json","sfm.json","sfm/cameras.json",
              "align.json","refine.json","mesh.json"):
        sha(d/k,files[k])
    upstream = load(d/"upstream.json")
    need(upstream["commit"]=="b119fd96e484fc81eb40623c1ea92ad3dbd3c21e", "MAtCha release")
    rel = D.METHODS["MAtCha"][1]
    mesh = d/rel
    need(sha(mesh,files[rel])==world["sha"] and world["path"]==str(mesh), "unposed mesh seal")
    run = work/"tnt_eval/run.py"
    hashes = {p.name:sha(p) for p in sorted(run.parent.glob("*.py"))}
    for k, pin in PINS.items():
        b = (run.parent/k).read_bytes()
        need(hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()==pin, k)
    for suffix in (".json",".ply","_mapping_reference.txt"):
        sha(base/(s+suffix),truth[s+suffix])
    ply = out/"eval_input.ply"
    tr = np.array(estimated["to_official_colmap"])
    converted = D.convert(mesh,ply,world,tr)
    args = [sys.executable,"-B","-u",str(run),"--dataset-dir",str(base),
            "--traj-path",str(traj),"--ply-path",str(ply),"--out-dir",str(out)]
    seal = dict(attempt=str(d),input_sha256=rec["input_sha256"],mesh_sha256=world["sha"],
                complete_sha256=sha(d/"complete.json"),method="R185-Unposed",scene=s)
    info = dict(method="R185-Unposed", scene=s, tau_m=tau, sources=5, posed=False,
                mesh=str(mesh),seal=seal,truth_sha256=truth, original_to_official_colmap=tr.tolist(),
                alignment_sha256=sha(out/"poses.json"), reconstruction_commit=upstream["commit"],
                zero_compat=complete.get("zero_compat",False),
                python=sys.version, open3d=getattr(D.o,"__version__","binary"), numpy=np.__version__,
                argv=args, source=str(d), complete_sha256=sha(d/"complete.json"), mesh_sha256=world["sha"],
                converted=converted, poses_sha256=sha(out/"poses.json"), poses=details,
                upstream=hashes, driver_sha256=sha(Path(__file__).absolute()),
                converter_sha256=sha(Path(D.__file__).absolute()))
    save(out/"prepared.json",info)
    start = time.monotonic()
    with (out/"run.log").open("xb") as log:
        subprocess.run(args,cwd=str(out),stdout=log,stderr=subprocess.STDOUT,check=True)
    with (out/"result.csv").open(newline="") as f:
        row, = list(csv.DictReader(f))
    p, rc, f1 = [float(row[k]) for k in ("precision","recall","fscore")]
    raw_score = np.loadtxt(out/(s+".prf_tau_plotstr.txt"))
    need(all(0<=x<=1 for x in (p,rc,f1)) and p+rc>0 and abs(f1-2*p*rc/(p+rc))<1.e-12 and
         np.allclose(raw_score[:4],[p,rc,f1,tau],atol=1e-12,rtol=0),"PRF or threshold")
    sha(mesh,world["sha"])
    sha(ply,converted["sha256"])
    sha(d/"complete.json",info["complete_sha256"])
    info.update(precision=p,recall=rc,f1=f1,result_sha256=sha(out/"result.csv"),
                log_sha256=sha(out/"run.log"),score_seconds=time.monotonic()-start)
    save(out/"receipt.json",info)
    ply.unlink()
    print("R185_UNPOSED_SCORE",s,p,rc,f1,out/"receipt.json",sha(out/"receipt.json"),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",choices=D.SCENES)
    ap.add_argument("--poses-only",action="store_true",help="only diagnose completed SfM cameras")
    a = ap.parse_args()
    r = Path(os.environ["R"])
    need(r.resolve()==r and r==D.ROOTS[0]/"final-31184330","workspace")
    work = r/"protocol183"
    file = "sfm.json" if a.poses_only else "complete.json"
    paths = sorted((r/"out/R185-Unposed"/a.scene).glob("attempt-*/"+file))
    need(len(paths)==1,"require one sealed unposed "+file)
    d = paths[0].parent
    out = work/"out/R185-Unposed"/a.scene/("%s-%d"%("poses" if a.poses_only else "eval",time.time_ns()))
    need(out.resolve()==out and d.is_dir(),"destination")
    out.mkdir(parents=True)
    print("R185_UNPOSED_BEGIN",a.scene,out,flush=True)
    try:
        score(r,work,d,out,a.scene,a.poses_only)
    except BaseException:
        with (out/"failure.log").open("x") as log:
            traceback.print_exc(file=log)
        raise


if __name__=="__main__":
    main()
