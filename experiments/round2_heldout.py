"""Triangulate reference-visible DTU targets from four diagnostic held-out cameras."""
import argparse
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from urllib.request import urlopen

import cv2
import numpy as np

from e1 import prepare, readout
from e1.initialize import _anchors
from e1.io import load_npz, read_json, sha, write_json
from . import audit, dtu, pose_probe, pose_refine, real, stability

SIDES = (23, 24, 26, 27)
# LFS SHA256 at dtu.REVISION, camera index in SIDES order.
SIDE_HASH = {
    24: ("3080e43a9dfb4aa529ee5abdb1408659c4ee482045097d76875f44d32c0e5951",
         "24843ac2015fda7da68279a9caa0549ae72612ca900d25e38be02be3a8b6bc0c",
         "7802405cac5e63e41eb1cfbea541411e959cdb825b20f2d261069498177f506c",
         "3af6f7707e79bacbff9aaa6b439097d7970caaca8cae96ec754fe6d09e40d0d6"),
    37: ("5d68ceb742dd05faa06fc844aeb6999f3ac69b680698f475eedab35c4aba8823",
         "d30dec27f6a2ba44bda2e0bb402c62b872df540041df9a75c2b6826fa6b9ad2a",
         "cff55f42bba636ab3a6ea0eada46a556f0446c5f3beeaed4c44f85698ae52115",
         "819cd932edd6fa8ab3d3a77c2e0358dcb99bc572449116602920757d49c34c98"),
    40: ("ac48863a1df414ccb5180dbca755a9670c8e41a8a3d5aa2056f7ecb6e622c39e",
         "f47e762bc7021a7da4c856b04019e5a5f108f6dbf08533d124826a6b414edee5",
         "56f9518b0d9aa5c023791df1b665f7e1b6d6a0c7b4423dde571e1a3cb6efb5fe",
         "205e7328e58fcbfd755a63af3342026224ae4edeb6ebc437609fbff922a3431c"),
    106: ("70d953e2c2dcbe9e13966e805f952a0a5ecb5b03868606d646dac0120addf9b5",
          "fd0cda5f88cd746e1f0316911e61dbfb4f6f8e3239d5586129ec946110d97e5b",
          "c7002f14b47dc15681a6743c6324cbd657a5edbe6d0e617051542aaf2514724a",
          "60b3bd3f8e51b521ec7208196b6f5b061f03f3cd5a12841c6270c325ad903e87")}


def sides(folder, scan, host=None):
    path = folder / f"side_inputs/scan{scan}"
    images = []
    with stability.writer(path):
        for i, digest in zip(SIDES, SIDE_HASH[scan]):
            target = path / f"{i:06d}.png"
            if not target.exists() and host:
                url = (f"https://{host}/datasets/turandai/gaussian-surfels-dtu/resolve/"
                       f"{dtu.REVISION}/scan{scan}/image/{target.name}")
                tmp = target.with_suffix(".partial")
                with urlopen(url, timeout=90) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if sha(tmp) != digest:
                    raise ValueError(f"Wrong image digest {target}")
                tmp.replace(target)
            if sha(target) != digest:
                raise ValueError(f"Held-out image changed {target}")
            images.append(target)
        if host:
            write_json(path / "manifest.json", dict(scan=scan, ids=SIDES, sha256=SIDE_HASH[scan],
                                                    dataset_revision=dtu.REVISION))
    return images


def lookup(root, out, scan):
    args = SimpleNamespace(root=root, runs=root/"runs", scan=scan, name=f"scan{scan}")
    d, feature_sha = real.frozen(args)
    meta = read_json(root / f"runs/dtu_e1/scan{scan}/features.json")
    if (tuple(meta["inputs"]) != dtu.HASHES[scan] or meta.get("crop") is not None
            or meta["camera_unit_m"] != .001):
        raise ValueError("Frozen full-frame input triplet failed verification")
    calib = root / f"data/scan{scan}/cameras.npz"
    if sha(calib) != dtu.HASHES[scan][0]:
        raise ValueError("Wrong camera file")
    side_paths = sides(out, scan)
    paths = [root / f"data/scan{scan}/image/000025.png", *side_paths]
    if sha(paths[0]) != dtu.HASHES[scan][2]:
        raise ValueError("Reference image changed")
    rgb, known, transforms = [], [], []
    with np.load(calib, allow_pickle=False) as cams:
        for camera_id, path in zip((25, *SIDES), paths):
            image = prepare._read(path, 3)
            view = dict(camera_id=camera_id, size=[1600,1200])
            roi, A = prepare._roi(view, image.shape)
            K, E, _, _ = prepare._calibration(view, cams)
            E[:3,3] *= .001
            if not rgb:
                ref = E.copy()
            Kj = A @ K
            H = d["K"][0] @ np.linalg.inv(Kj)
            frame = prepare._resize(image, roi)
            if not np.allclose(H, np.eye(3), atol=1e-8):
                frame = cv2.warpPerspective(frame, H, (256,256), flags=cv2.INTER_LINEAR)
            rgb.append(frame)
            transforms.append(H)
            known.append(E @ np.linalg.inv(ref))
    if not np.array_equal(rgb[0], d["images"][0]) or not np.allclose(known[0], np.eye(4)):
        raise ValueError("Reference crop, camera or normalization differs")
    return d, feature_sha, rgb, np.stack(known), np.stack(transforms)


def seeds(d):
    gray = cv2.cvtColor(d["images"][0], cv2.COLOR_RGB2GRAY)
    fit = _anchors(d["K"], d["w2c"], d["matches"], np.ones(gray.shape, np.int32))
    target_area = np.zeros(gray.shape, bool)
    target_area[64:192,64:192] = True
    uv, xyz, held = pose_probe.anchors(dict(weak=target_area), fit)
    mask = target_area.astype("uint8") * 255
    for x,y in np.rint(fit["anchor_uv"]).astype(int):
        cv2.circle(mask, (x,y), 2, 0, -1)
    pts = cv2.goodFeaturesToTrack(gray, 120, .015, 4., mask=mask, blockSize=5)
    target = np.empty((0,2), float) if pts is None else pts.reshape(-1,2).astype(float)
    return uv, xyz, held, target


def measured_model(root):
    import torch
    sys.path.insert(0, str(root/"external/mast3r"))
    from mast3r.model import AsymmetricMASt3R
    fname = root/"models/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    if sha(fname) != "e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2":
        raise ValueError("Unexpected MASt3R checkpoint")
    torch.set_num_threads(1)
    return AsymmetricMASt3R.from_pretrained(str(fname)).to("cuda").eval()


def track(ref, frame, uv, reader, model):
    if not len(uv):
        return np.empty((0,2))
    if reader == "direct":
        gray = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (ref,frame)]
        return readout._tracks(gray,0,uv)[1]
    import torch
    with torch.no_grad():
        descriptors = pose_probe.matches(ref, frame, uv, model)
    if reader == "refined":
        return pose_refine.refine(ref, frame, uv, descriptors)
    return descriptors


def branch(K, poses, tracks, noise):
    n = tracks.shape[1]
    xyz = np.full((n,3), np.nan)
    diagnostics = np.full((n,3), np.nan)  # accepted RMS, largest angle from seed, largest baseline
    pass_pose = np.isfinite(poses).all(axis=(1,2))
    support = np.isfinite(tracks).all(2) & pass_pose[:,None]
    for k in range(n):
        fit = readout._triangulate(K, poses, tracks[:,k], 0, noise)
        if fit is None:
            continue
        point, rms = fit
        pp = poses[support[:,k]]
        centers = -(pp[:,:3,:3].transpose(0,2,1) @ pp[:,:3,3,None])[:,:,0]
        ray = point - centers
        ray /= np.linalg.norm(ray,axis=1,keepdims=True)
        angle = np.degrees(np.arccos(np.clip(ray @ ray[0], -1, 1))).max()
        xyz[k] = point
        diagnostics[k] = rms, angle, 1000*np.linalg.norm(centers-centers[0],axis=1).max()
    ok = np.isfinite(xyz[:,2])
    supported = support.sum(0)>=4
    row = dict(held_views=4, valid_held_poses=int(pass_pose[1:].sum()), seeds=n,
               observed_any_side=int((support[1:].sum(0)>0).sum()),
               four_view_tracks=int(supported.sum()), rejected_insufficient_views=int((~supported).sum()),
               rejected_geometry=int((supported & ~ok).sum()), triangulated=int(ok.sum()))
    if ok.any():
        row.update(zip(("median_rms_px","median_max_angle_deg","median_max_baseline_mm"),
                       np.median(diagnostics[ok],axis=0).tolist()))
    return row, xyz, diagnostics, support


def run(args, folder):
    d, feature_sha, images, known, H = lookup(args.root, args.out, args.scan)
    K = d["K"][0]
    row_ids = [25,*SIDES]
    code = {Path(p).name:sha(p) for p in (__file__, readout.__file__, prepare.__file__,
           pose_probe.__file__, pose_refine.__file__)}
    config = dict(scan=args.scan, reader=args.reader, files=code, features=feature_sha,
                  triplet=list(dtu.HASHES[args.scan]), side_hashes=list(SIDE_HASH[args.scan]),
                  reference=25, sides=list(SIDES), revision=dtu.REVISION, seed=23,
                  target_roi=[64,64,128,128], target_max=120, excluded_anchor_radius_px=2,
                  scope="Reference-visible corner targets; no hidden-surface truth or mesh update.")
    f = folder / "manifest.json"
    if f.exists() and read_json(f) != config:
        raise ValueError("Run configuration changed; choose a fresh output location")
    write_json(f,config)
    done = folder / "complete.json"
    result = folder / "tracks.npz"
    if done.exists():
        rec = read_json(done)
        if rec["manifest_sha"] != sha(f) or rec["artifact_sha"] != sha(result):
            raise ValueError("Finished control failed integrity check")
        print("verified",args.scan,args.reader,rec["branches"],flush=True)
        return
    uv, xyz, held, targets = seeds(d)
    all_uv = np.vstack((uv,targets))
    model = None
    data = [all_uv.copy()]
    est = np.full_like(known,np.nan)
    est[0] = np.eye(4)
    noise = np.zeros(len(row_ids))
    frame_rows = []
    for j, side in enumerate(SIDES,1):
        meta = folder/f"side{side}.json"
        values = meta.with_suffix(".npz")
        if meta.exists():
            progress = read_json(meta)
            if progress["manifest_sha"] != sha(f) or progress["tracks_sha"] != sha(values):
                raise ValueError("Corrupt side-view checkpoint")
            q = load_npz(values)["q"]
        else:
            if args.reader != "direct" and model is None:
                model = measured_model(args.root)
            q = track(images[0],images[j],all_uv,args.reader,model)
            use = np.isfinite(q).all(1)
            back = np.c_[q[use], np.ones(use.sum())] @ np.linalg.inv(H[j]).T
            native = back[:,:2]/back[:,2:3]
            outside = ~readout._inside(native,(256,256))
            q[np.flatnonzero(use)[outside]] = np.nan
            real.save(values,q=q)
            write_json(meta,dict(manifest_sha=sha(f),tracks_sha=sha(values)))
        data.append(q)
        pose, info = pose_probe.check(K,xyz,q[:len(uv)],held)
        observed = np.isfinite(q[:len(uv)]).all(1) & held
        anchored, _ = readout._project(xyz,known[j],K)
        if observed.any():
            errs = np.linalg.norm(anchored[observed]-q[:len(uv)][observed],axis=1)
            info["calibrated_held_median_px"] = float(np.median(errs))
            info["calibrated_held_p90_px"] = float(np.percentile(errs,90))
        C = -known[j,:3,:3].T @ known[j,:3,3]
        info.update(camera=side, calibrated_baseline_mm=float(1000*np.linalg.norm(C)),
                    target_observations=int(np.isfinite(q[len(uv):]).all(1).sum()))
        if pose is not None:
            est[j] = pose
            noise[j] = info["held_p90_px"]
            Cest = -pose[:3,:3].T @ pose[:3,3]
            rot = pose[:3,:3] @ known[j,:3,:3].T
            info.update(centre_error_mm=float(1000*np.linalg.norm(Cest-C)),
                        rotation_error_deg=float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)))))
        frame_rows.append(info)
        write_json(folder/"progress.json",frame_rows)
        print("view",args.scan,args.reader,side,info,flush=True)
    obs = np.stack(data)
    paired = known.copy()
    paired[~np.isfinite(est).all(axis=(1,2))] = np.nan
    results, arrays = {}, dict(K=K, rectification=H, uv=uv, xyz=xyz, held=held, targets=targets,
                               observations=obs, calibrated=known, estimated=est, noise_px=noise)
    for key, poses, sigma in (("calibrated_all",known,np.zeros_like(noise)),
                               ("calibrated_paired",paired,noise),("estimated",est,noise)):
        result_row, points, stats, support = branch(K,poses,obs[:,len(uv):],sigma)
        results[key] = result_row
        arrays[key+"_xyz"] = points
        arrays[key+"_diagnostics"] = stats
        arrays[key+"_support"] = support
    real.save(result,**arrays)
    write_json(done,dict(scan=args.scan, reader=args.reader, manifest_sha=sha(f),artifact_sha=sha(result),
                         frames=frame_rows,branches=results,anchors=len(uv),targets=len(targets)))
    print("completed",args.scan,args.reader,results,flush=True)


def score(args, folder):
    done = read_json(folder/"complete.json")
    path = folder/"tracks.npz"
    if (done["manifest_sha"] != sha(folder/"manifest.json") or done["artifact_sha"] != sha(path)
            or done["scan"] != args.scan or done["reader"] != args.reader):
        raise ValueError("Unverified frozen control")
    pfm = args.root / f"data/audit/scan{args.scan}_25.pfm"
    truth_sha = dtu.verify_truth(pfm,args.scan)
    gt, _ = audit.read_depth(pfm)
    d = load_npz(path)
    u, v = np.rint(d["targets"]).astype(int).T
    ref = gt[v,u]
    valid = np.isfinite(ref) & (ref>0)
    errors = {k:np.abs(1000*d[k+"_xyz"][:,2]-ref) for k in done["branches"]}
    common = valid.copy()
    for a in errors.values():
        common &= np.isfinite(a)
    result = {}
    for k,a in errors.items():
        ok = valid & np.isfinite(a)
        result[k] = dict(accepted_with_gt=int(ok.sum()), mae_mm=float(a[ok].mean()) if ok.any() else None,
                         common_mae_mm=float(a[common].mean()) if common.any() else None)
    write_json(folder/"pfm_score.json",dict(scan=args.scan, reader=args.reader,
               frozen_sha=sha(folder/"complete.json"),pfm_sha=truth_sha,valid_target_gt=int(valid.sum()),
               common=int(common.sum()),branches=result))
    print("scored",args.scan,args.reader,result,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inputs","run","score"))
    parser.add_argument("--root", required=True, type=Path, help="Frozen development triplets, features, models and PFM")
    parser.add_argument("--out", required=True, type=Path, help="Persistent diagnostic input, artifact and metric directory")
    parser.add_argument("--scan", type=int, required=True, choices=SIDE_HASH)
    parser.add_argument("--reader", choices=("direct","learned","refined"), default="direct")
    parser.add_argument("--host", choices=("huggingface.co","hf-mirror.net","hf-mirror.com"),default="huggingface.co")
    args=parser.parse_args()
    args.root=args.root.resolve(strict=True)
    args.out=args.out.resolve()
    if args.stage == "inputs":
        sides(args.out,args.scan,args.host)
        print("verified",args.scan,SIDES,flush=True)
    else:
        folder=args.out/f"scan{args.scan}"/args.reader
        with stability.writer(folder):
            if args.stage == "run":
                run(args,folder)
            else:
                score(args,folder)


if __name__ == "__main__":
    main()

