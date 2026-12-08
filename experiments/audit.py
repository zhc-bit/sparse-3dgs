"""Visible surface audit for frozen DTU predictions. Requires SciPy for nearest neighbors.

This is a reference-view depth audit and a one-way distance to structured-light
points. It omits mesh sampling, observation masks, planes and reverse distance
and must not be reported as the official DTU Chamfer score.
"""
import argparse
from pathlib import Path

import numpy as np

from e1.initialize import _surface
from e1.io import load_npz, read_json, sha, write_json
from experiments.dtu import HASHES, SCANS, verify_truth


SCOPE = ("Camera 25, 256x256 center crop, valid PFM pixels. Depth and one-way "
         "distance to DTU structured-light points in mm, no alignment or Chamfer.")
WEIGHTED = ("spatial_median", "joint_mean", "joint_median")


def read_depth(path):
    with path.open("rb") as f:
        if (f.readline().strip() != b"Pf" or f.readline().split() != [b"1600", b"1200"]
                or float(f.readline()) != -1):
            raise ValueError("expected full-resolution little-endian single-channel PFM")
        depth = np.fromfile(f, "<f4").reshape(1200, 1600)[::-1]
    # Use the nearest source center. Interpolating across missing GT or a
    # foreground boundary would fabricate depths.
    y = np.floor((np.arange(256) + .5) * (1200 / 256)).astype(int)
    return depth[np.ix_(y, y + 200)], y


def read_points(path):
    dtype = np.dtype([("p", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
    with path.open("rb") as f:
        head = []
        for _ in range(64):
            line = f.readline(256).decode("ascii").strip()
            if line == "end_header":
                break
            head.append(line)
        else:
            raise ValueError("missing PLY header")
        fields = [s for s in head if s.startswith("property ")]
        expected = (["property float " + v for v in ("x", "y", "z", "nx", "ny", "nz")]
                    + ["property uchar " + v for v in ("red", "green", "blue")])
        if head[:2] != ["ply", "format binary_little_endian 1.0"] or fields != expected:
            raise ValueError("unsupported PLY layout")
        count = int(next(s for s in head if s.startswith("element vertex ")).split()[-1])
        if count < 1 or f.tell() + count * dtype.itemsize != path.stat().st_size:
            raise ValueError("incomplete PLY vertices")
        return np.fromfile(f, dtype=dtype, count=count)["p"]


def world_points(K, E, x, y, depth_mm):
    """Invert the original world-to-camera transformation in raw DTU millimetres."""
    rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(K).T
    return (rays * depth_mm[:, None] - E[:3, 3]) @ E[:3, :3]


def load_predictions(root, runs, scan):
    name = f"scan{scan}"
    folder, w = runs / "dtu_e1" / name, runs / "weighted" / name
    frozen = folder if (folder / "features.json").is_file() else root / "runs/dtu_e1" / name
    meta = read_json(frozen / "features.json")
    info = read_json(folder / "summary.json")
    weighted = read_json(w / "summary.json")
    files = [frozen / "features.npz", folder / "initial.npz"]
    files += [w / (key + ".npz") for key in WEIGHTED]
    digests = {p.name: sha(p) for p in files}
    if (meta["stage"] != "complete" or meta["ids"] != [25, 22, 28]
            or meta.get("camera_unit_m") != .001 or tuple(meta.get("inputs", ())) != HASHES[scan]
            or any(int(m["scan"]) != scan for m in (meta, info, weighted))
            or digests["features.npz"] != meta["sha256"]
            or weighted["source"] != meta["sha256"] or info["features_sha256"] != meta["sha256"]
            or digests["initial.npz"] != info["initial_sha256"]):
        raise ValueError("mismatched scan, camera order or frozen input hashes")
    features, initial = map(load_npz, files[:2])
    mono = features["mono"].astype(float)
    single, _, ab = _surface(mono, np.ones_like(mono, dtype=np.int32), initial)
    depth = dict(affine=1 / (ab[0] * mono + ab[1]), one=single, edge=initial["depth"])
    for key, path in zip(WEIGHTED, files[2:]):
        depth[key] = load_npz(path)["depth"]
    return features["K"][0], initial["anchor_uv"], depth, digests


def strata(gt, distance, errors):
    # Post-hoc descriptive splits only. No group is removed from the aggregate.
    masks = dict(near=gt <= 800, far=gt > 800, anchor=distance == 0,
                 local=(distance > 0) & (distance <= 8), gap=distance > 8,
                 tail=errors["joint_median"] > 50)
    total = errors["joint_median"].sum()
    result = {}
    for key, use in masks.items():
        if not use.any():
            continue
        result[key] = dict(count=int(use.sum()), share=float(use.mean()),
                           error_share=float(errors["joint_median"][use].sum() / total) if total else None,
                           depth=float(gt[use].mean()), distance=float(distance[use].mean()),
                           **{k: float(err[use].mean()) for k, err in errors.items()})
    return result


def audit(root, runs, output, scan):
    import cv2
    from scipy.spatial import cKDTree
    from e1.prepare import _projection, _roi

    folder = output / f"scan{scan}"
    folder.mkdir(exist_ok=True, parents=True)
    K, uv, predicted, digest = load_predictions(root, runs, scan)
    cam = root / "data" / f"scan{scan}" / "cameras.npz"
    if sha(cam) != HASHES[scan][0]:
        raise ValueError("wrong camera archive")
    with np.load(cam, allow_pickle=False) as cameras:
        K0, E, _ = _projection(cameras["world_mat_25"])
    _, crop = _roi({"size": [1600, 1200]}, (1200, 1600))
    if not np.allclose(K, crop @ K0, rtol=1e-6, atol=.005):
        raise ValueError("features use a different camera or crop")
    ply = root / "data" / "audit" / f"scan{scan}.ply"
    pfm = ply.with_name(f"scan{scan}_25.pfm")
    ply_sha, depth_sha = (verify_truth(p, scan) for p in (ply, pfm))
    target, center = read_depth(pfm)
    y, x = np.where(np.isfinite(target) & (target > 0))
    gt = target[y, x]
    if not len(gt):
        raise ValueError("no valid reference depth")
    tree = cKDTree(read_points(ply), leafsize=32)
    ref = world_points(K0, E, center[x] + 200, center[y], gt)
    gt_stl = tree.query(ref)[0]
    if not np.isfinite(gt_stl).all() or np.median(gt_stl) >= 2:
        raise ValueError("PFM/PLY misalignment, check units and camera index")
    u, v = np.rint(uv).astype(int).T
    mask = np.ones((256, 256), np.uint8)
    mask[v, u] = 0
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[y, x]
    keep = distance > 0
    if not keep.any():
        raise ValueError("no non-anchor samples")
    rows, errors, stl = {}, {}, {}
    for key, z in predicted.items():
        if z.shape != (256, 256) or not np.isfinite(z[y, x]).all() or (z[y, x] <= 0).any():
            raise ValueError(f"{key} does not cover the shared evaluation mask")
        est = z[y, x] * 1000
        err = errors[key] = np.abs(est - gt)
        dist = stl[key + "_stl"] = tree.query(world_points(K, E, x, y, est))[0]
        rows[key] = dict(n=len(err), mae_mm=float(err.mean()), med_mm=float(np.median(err)),
                         p90_mm=float(np.percentile(err, 90)), within10=float(np.mean(err <= 10)),
                         stl_oneway_mm=float(dist.mean()), stl_median_mm=float(np.median(dist)),
                         no_anchor_mae=float(err[keep].mean()), n_no_anchor=int(keep.sum()))
        print(scan, key, rows[key], flush=True)
    tmp = folder / "errors.partial.npz"
    np.savez_compressed(tmp, x=x, y=y, gt=gt, not_anchor=keep, gt_stl=gt_stl, **errors, **stl)
    tmp.replace(folder / "errors.npz")
    info = dict(scan=scan, scope=SCOPE, code=sha(__file__), depth_sha=depth_sha,
                ply_sha=ply_sha, gt_stl_median=float(np.median(gt_stl)),
                prediction_sha256=digest, results=rows)
    groups = strata(gt, distance, errors)
    write_json(folder / "strata.json", groups)
    write_json(folder / "summary.json", info)
    return info, groups


def aggregate(scenes):
    methods = next(iter(scenes.values()))["results"]
    return {method: {key: float(np.mean([s["results"][method][key] for s in scenes.values()]))
                     for key in vals if key not in ("n", "n_no_anchor")}
            for method, vals in methods.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scan", type=int, nargs="+", choices=SCANS, default=SCANS)
    p.add_argument("--runs", type=Path, help="Prediction tree, defaults to ROOT/runs")
    p.add_argument("--out", type=Path, help="New audit directory, defaults to RUNS/audit_gt")
    args = p.parse_args(argv)
    runs = args.runs or args.root / "runs"
    output = args.out or runs / "audit_gt"
    if output.exists() and any(output.iterdir()):
        p.error("provide a new --out to preserve prior audits")
    scenes, groups = {}, {}
    for scan in args.scan:
        name = f"scan{scan}"
        scenes[name], groups[name] = audit(args.root, runs, output, scan)
    summary = dict(scope=SCOPE, scenes=scenes, macro=aggregate(scenes))
    write_json(output / "strata.json", groups)
    write_json(output / "summary.json", summary)
    print("Equal-scene mean", summary["macro"])


if __name__ == "__main__":
    main()
