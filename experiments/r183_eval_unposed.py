"""Evaluate a separate RGB-only MAtCha run using R183's original DP-GS scorer.

R=... python -Bu r183_eval_unposed.py Truck [--poses-only]
The ten index pairs are fixed by the sealed RGB manifest. Use camera centers
only for the gauge transform, never the laser or a pose-dependent rematching.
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


NAMES = ["%06d.png" % i for i in range(10)]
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
    need(poses.shape == (10,4,4) and np.isfinite(poses).all() and
         np.allclose(poses[:,3], [0,0,0,1], atol=1.e-5), "invalid ten c2w matrices")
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


def scored_reference(work, s, old, truth, hashes):
    """Use a single compatible reference if already present. Never select by score."""
    receipts = sorted((work/"out/MAtCha"/s).glob("eval-*/receipt.json"))
    if len(receipts) != 1:
        return dict(available=False, count=len(receipts))
    p = receipts[0]
    obj = load(p)
    need(obj["method"]=="MAtCha" and obj["scene"]==s and obj["truth_sha256"]==truth and
         obj["seal"]["complete_sha256"]==sha(old/"complete.json") and
         obj["upstream"]==hashes, "posed reference is not comparable")
    sha(p.parent/"result.csv", obj["result_sha256"])
    return dict(available=True, receipt=str(p), sha256=sha(p),
                precision=obj["precision"], recall=obj["recall"], f1=obj["f1"])


def score(r, work, d, out, s, only):
    base, count_tau = r/"eval/R182"/s, D.SCENES[s]
    count, tau = count_tau
    ids = list(range(0,count,count//9))
    need(len(ids)==10, "scene selection")
    names = ["%06d.jpg"%(i+1) for i in ids]
    rec = load(d/"inputs.json")
    cfg = load(d/"config.json")
    need(cfg["posed"] is False and cfg["N"]==10 and cfg["scene"]==rec["scene"]==s and
         cfg["method"]=="MAtCha" and rec["input_calibration"] is False and
         rec["input_tracks"]==0 and cfg["refinement_steps"]==7000 and cfg["interpolate_views"],
         "wrong diagnostic")
    old = Path(rec["posed_attempt"])
    need(old.parent==r/"out/R182-MAtCha"/s and old.resolve()==old, "wrong posed path")
    original = load(old/"complete.json", rec["posed_complete_sha256"])
    need(original["config"]["posed"] and original["config"]["scene"]==s, "posed reference")
    prior = load(old/"inputs.json", original["files"]["inputs.json"])
    need(prior["input_sha256"]==rec["input_sha256"] and
         [q["name"] for q in prior["cameras"]]==names and
         [q["converted"] for q in prior["cameras"]]==NAMES and
         [q["name"] for q in rec["photos"]]==NAMES and
         sorted(p.name for p in (d/"source").iterdir())==NAMES, "RGB mapping")
    for q in rec["photos"]:
        name = q["name"]
        need(sha(d/"source"/name,q["sha256"])==prior["source"]["images/"+name], "mismatched RGB")
    seals = sorted((base/"MAtCha"/old.name).glob("eval-*/truth.json"))
    need(seals and len({sha(p) for p in seals})==1, "missing or ambiguous truth")
    path = seals[0]
    witness = load(path.parent/"seal.json")
    need(witness["complete_sha256"]==rec["posed_complete_sha256"] and
         witness["input_sha256"]==rec["input_sha256"] and witness["scene"]==s, "wrong truth witness")
    truth = load(path)["sha256"]
    traj = base/(s+"_COLMAP_SfM.log")
    raw = base/(s+"_trans.txt")
    for p in (traj,raw):
        sha(p, truth[p.name])
    ref = track(traj,count,ids)
    metric = np.loadtxt(raw)[:3,:3]
    sfm = load(d/"sfm.json")
    unposed = pose_file(d,sfm["files"], estimated=True)
    posed = pose_file(old,original["files"])
    # Both diagnostics use the frozen ten poses from their respective cameras.json.
    estimated = diagnostic(unposed,ref,metric)
    given = diagnostic(posed,ref,metric)
    details = dict(scene=s, files=NAMES, original_files=names, log_indices=ids,
                   rule="positive Sim(3), all 10 fixed center pairs, no reassignment or rejection",
                   units="raw pre-fit origin, scale, axes are arbitrary; only post-fit errors are comparable",
                   unposed=estimated, posed=given, truth_manifest=str(path), truth_sha256=truth,
                   sfm_sha256=sha(d/"sfm.json"), posed_complete_sha256=rec["posed_complete_sha256"],
                   input_sha256=rec["input_sha256"], cameras_sha256=sha(d/"sfm/cameras.json"))
    save(out/"poses.json",details)
    for k in ("posed","unposed"):
        v = details[k]
        print("R183_CAM", s, k, "rmse_m", v["center_m"]["rmse"], "max_m", v["center_m"]["maximum"],
              "median_deg", v["rotation_deg"]["median"], "max_deg", v["rotation_deg"]["maximum"], flush=True)
    if only:
        return
    complete = load(d/"complete.json")
    files, world = complete["files"], complete["world"]
    need(complete["config"]==cfg and world["sources"]==10, "unposed completion")
    for k in ("inputs.json","config.json","sfm.json","sfm/cameras.json"):
        sha(d/k,files[k])
    rel = D.METHODS["MAtCha"][1]
    mesh = d/rel
    need(sha(mesh,files[rel])==world["sha"], "unposed mesh seal")
    run = work/"tnt_eval/run.py"
    hashes = {p.name:sha(p) for p in sorted(run.parent.glob("*.py"))}
    for k, pin in PINS.items():
        b = (run.parent/k).read_bytes()
        need(hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()==pin, k)
    for suffix in (".json",".ply","_mapping_reference.txt"):
        sha(base/(s+suffix),truth[s+suffix])
    posed_score = scored_reference(work,s,old,truth,hashes)
    ply = out/"eval_input.ply"
    tr = np.array(estimated["to_official_colmap"])
    converted = D.convert(mesh,ply,world,tr)
    args = [sys.executable,"-B","-u",str(run),"--dataset-dir",str(base),
            "--traj-path",str(traj),"--ply-path",str(ply),"--out-dir",str(out)]
    info = dict(method="MAtCha-unposed", diagnostic=True, scene=s, tau_m=tau,
                python=sys.version, open3d=getattr(D.o,"__version__","binary"), numpy=np.__version__,
                argv=args, source=str(d), complete_sha256=sha(d/"complete.json"), mesh_sha256=world["sha"],
                converted=converted, poses_sha256=sha(out/"poses.json"), poses=details, posed=posed_score,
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
    if posed_score["available"]:
        info["unposed_minus_posed_pp"] = 100*(f1-posed_score["f1"])
    save(out/"receipt.json",info)
    ply.unlink()
    print("R183_UNPOSED_SCORE",s,p,rc,f1,out/"receipt.json",sha(out/"receipt.json"),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",choices=D.SCENES)
    ap.add_argument("--poses-only",action="store_true",help="only diagnose completed SfM cameras")
    a = ap.parse_args()
    r = Path(os.environ["R"])
    need(r.resolve()==r and any(k in r.parents for k in D.ROOTS),"workspace")
    work = r/"protocol183"
    file = "sfm.json" if a.poses_only else "complete.json"
    paths = sorted((work/"unposed"/a.scene).glob("attempt-*/"+file))
    need(len(paths)==1,"require one sealed unposed "+file)
    d = paths[0].parent
    out = d/("%s-%d"%("poses" if a.poses_only else "score",time.time_ns()))
    need(out.resolve()==out and d.is_dir(),"destination")
    out.mkdir()
    print("R183_UNPOSED_BEGIN",a.scene,out,flush=True)
    try:
        score(r,work,d,out,a.scene,a.poses_only)
    except BaseException:
        with (out/"failure.log").open("x") as log:
            traceback.print_exc(file=log)
        raise


if __name__=="__main__":
    main()
