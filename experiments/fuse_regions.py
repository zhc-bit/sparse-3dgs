"""Compare support perturbation, equal-scale consensus and real RGB validation.

Predict without opening ground truth. Scoring reads the separate frozen audit only
after all four scenes have published checksums. No extra cameras, pseudo-depth
or per-crop scale alignment. The inferential unit is the scene, not the crop.
"""
import argparse
from pathlib import Path
import warnings
import numpy as np

from e1.io import load_npz, read_json, sha, write_json
from . import real, regions, stability, gate
from .dtu import SCANS, HASHES

METHODS = ("one", "spatial_median", "joint_median")


def reproject(depth, K0, Ki):
    """Same optical centre and axis: retain camera-Z and nearest pixel samples."""
    if depth.shape != (256, 256) or not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError("Invalid source depth")
    y, x = np.indices(depth.shape)
    p = np.stack((x, y, np.ones_like(x)), -1) @ (Ki @ np.linalg.inv(K0)).T
    uv = p[..., :2] / p[..., 2:]
    valid = np.all((uv >= -.5) & (uv < 255.5), -1)
    u, v = np.floor(uv[valid] + .5).astype(int).T
    target = np.full(depth.shape, np.nan)
    target[valid] = depth[v, u]
    return target


def aggregate(z, original, anchors):
    """One vote per scale, including the original full view."""
    if len(z) not in (9, 18, 27):
        raise ValueError("Incomplete scale")
    if not np.isfinite(original).all() or original.min() <= 0:
        raise ValueError("Invalid centre depth")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        scales = [np.nanmedian(z[i:i+9], axis=0) for i in range(0, len(z), 9)]
    stack = np.stack([original, *scales])
    flat = np.nanmedian(np.stack([original, *z]), axis=0)
    centre = np.nanmedian(np.stack([original, *z[4::9]]), axis=0)
    balanced = np.nanmedian(stack, axis=0)
    for x in (flat, centre, balanced):
        x[anchors] = original[anchors]
    return dict(flat=flat, centre=centre, balanced=balanced)


def predictions(root, count, scan, out):
    from e1.prepare import _roi
    d, base, joint, anchor, digests = stability.inputs(root, scan)
    name = f"scan{scan}"
    src = root / "runs/weighted" / name / "spatial_median.npz"
    spatial = load_npz(src)["depth"]
    if not np.allclose(spatial[anchor], base[anchor]):
        raise ValueError("Changed measured anchors")
    digests["spatial"] = sha(src)
    orig = dict(one=base, spatial_median=spatial, joint_median=joint)
    depths = {k: [] for k in METHODS}
    local_anchor = np.zeros_like(anchor)
    coverage = np.zeros(anchor.shape, dtype=np.uint8)
    _, t0 = _roi({"size": [1600, 1200]}, (1200,1600))
    for i, crop in enumerate(regions.windows()[:count]):
        folder = root / f"runs/regions/roi{i:02d}/dtu_e1" / name
        meta = read_json(folder / "surface.json")
        features = read_json(folder / "features.json")
        points = folder / "surface.npz"
        asset = folder / "features.npz"
        if (meta["scan"] != scan or meta["crop"] != crop or features["crop"] != crop
                or meta["features"] != sha(asset) or meta["features"] != features["sha256"]
                or meta["surface"] != sha(points) or features["ids"] != real.IDS
                or tuple(features["inputs"]) != HASHES[scan]
                or meta["code"] != sha(regions.__file__) or meta["real"] != sha(real.__file__)
                or meta["weighted"] != sha(regions.weighted.__file__)):
            raise ValueError(f"Invalid or mixed input at {folder}")
        digests[f"roi{i}"] = sha(folder / "surface.json")
        data = load_npz(asset)
        _, ti = _roi({"size":[1600,1200], "crop":crop}, (1200,1600))
        if (not np.allclose(data["w2c"], d["w2c"], atol=1e-7)
                or not np.allclose(data["K"], ti @ np.linalg.inv(t0) @ d["K"], atol=1e-5)):
            raise ValueError("Camera or crop mismatch")
        surfaces = load_npz(points)
        mapped = reproject(1. + surfaces["anchor"], d["K"][0], data["K"][0])
        local_anchor |= mapped > 1.5
        coverage += np.isfinite(mapped)
        for key in METHODS:
            depths[key].append(reproject(surfaces[key], d["K"][0], data["K"][0]))
    result = dict(orig)
    for key, stack in depths.items():
        for method, z in aggregate(stack, orig[key], anchor).items():
            result[key + "_" + method] = z
    # A conservative update needs one positive RGB vote and no opposing vote.
    prop = result["joint_median_balanced"]
    (c0, v0), (c1, v1) = gate.photometric_costs(d, [joint, prop], "cuda")
    for key, mask in gate.decisions(c0, c1, v0 & v1).items():
        if key in ("one_or_more", "both"):
            result["verified_" + key] = np.where(mask, prop, joint)
    for key, z in result.items():
        if not np.isfinite(z).all() or z.min() <= 0 or not np.allclose(z[anchor], base[anchor]):
            raise ValueError(f"Invalid prediction {key}")
    real.save(out / "depths.npz", **result, local_anchor=local_anchor, coverage=coverage)
    write_json(out / "freeze.json", dict(scan=scan, count=count, code=sha(__file__),
               digest=sha(out / "depths.npz"), inputs=digests, methods=list(result)))


def score(root, folder, count):
    summaries = {}
    for scan in SCANS:
        out = folder / f"scan{scan}"
        record = read_json(out / "freeze.json")
        if (record["count"] != count or record["scan"] != scan or record["code"] != sha(__file__)
                or record["digest"] != sha(out / "depths.npz")):
            raise ValueError("Incomplete or mixed predictions")
        summaries[scan] = record
    scenes = {}
    for scan in SCANS:
        name = f"scan{scan}"
        audit = root / "runs/audit_gt" / name / "errors.npz"
        truth = load_npz(audit)
        x, y, gt = truth["x"], truth["y"], truth["gt"]
        z = load_npz(folder / name / "depths.npz")
        coverage = z.pop("coverage")[y, x]
        local = z.pop("local_anchor")[y, x]
        nonanchor = truth["not_anchor"].astype(bool)
        free = nonanchor & ~local
        if not free.any() or set(z) != set(summaries[scan]["methods"]):
            raise ValueError("Inconsistent common support")
        errors = {k: abs(1000 * v[y, x] - gt) for k, v in z.items()}
        for k in METHODS:
            if not np.allclose(errors[k], truth[k]):
                raise ValueError(f"Baseline mismatch {name} {k}")
        base = errors["joint_median"]
        rows = {k: dict(mae_mm=float(e.mean()), nonanchor_mae=float(e[nonanchor].mean()),
                        free_mae=float(e[free].mean()), median_mm=float(np.median(e)),
                        p90_mm=float(np.percentile(e,90)), within10=float((e<=10).mean()),
                        improve5=float((base-e>5).mean()), damage5=float((e-base>5).mean()))
                for k,e in errors.items()}
        scenes[name] = dict(n=len(gt), n_free=int(free.sum()), n_nonanchor=int(nonanchor.sum()),
                            coverage_hist=np.bincount(coverage).tolist(),
                            results=rows, audit=sha(audit), freeze=summaries[scan])
        print(name, {k: round(v["mae_mm"],4) for k,v in rows.items()}, flush=True)
    macro = {k: {q: float(np.mean([scene["results"][k][q] for scene in scenes.values()]))
                  for q in row} for k,row in rows.items()}
    write_json(folder / "summary.json", dict(scenes=scenes, macro=macro, count=count))
    for k, row in macro.items():
        print(k, *(round(row[q], 5) for q in ("mae_mm", "within10", "improve5", "damage5")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["predict","score"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--count", type=int, choices=[9,18,27], required=True)
    args = p.parse_args()
    path = args.root / "runs" / f"fusion_{args.count}"
    if args.stage == "predict":
        for case in SCANS:
            dst = path / f"scan{case}"
            with stability.writer(dst):
                predictions(args.root, args.count, case, dst)
    else:
        score(args.root, path, args.count)
