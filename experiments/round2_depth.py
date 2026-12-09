"""Predict the preregistered independent DTU triplets, then score the frozen camera-25 depths."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from e1.io import load_npz, read_json, sha, write_json
from . import audit, context, dtu, real, regions, stability, weighted


SCANS = (55, 63, 65, 69, 83, 97)
SERIES = ("context", "context_spatial")
COUNT = 9


def protocol():
    src = Path(__file__).resolve().parent
    code = [src / name for name in (
        "round2_depth.py", "context.py", "dtu.py", "audit.py", "regions.py",
        "real.py", "stability.py", "weighted.py", "fuse_regions.py", "gate.py")]
    code += [src.parent / "e1" / name for name in ("features.py", "initialize.py", "prepare.py", "io.py")]
    return dict(
        development=[24, 37, 40, 106], independent=list(SCANS),
        reserved=[105, 110, 114, 118, 122], input_order=real.IDS,
        input_revision=dtu.REVISION, input_sha256={str(i): dtu.HASHES[i] for i in SCANS},
        windows=regions.windows()[:COUNT], resamples=64, roi_seed="501 + zero-based ROI",
        minimum_support_m=.001, minimum_windows=3, minimum_fraction=.75,
        mask="Camera 25. Valid finite positive PFM at the nearest original pixel centre of 256-square crop",
        score_unit="mm", macro="unweighted mean of each scene's own mean",
        code_sha256={p.relative_to(src.parent).as_posix(): sha(p) for p in code})


def event(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), **fields)
    line = json.dumps(row, allow_nan=False)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def freeze(root):
    folder = root / "runs/round2_depth"
    with stability.writer(folder):
        out = folder / "manifest.json"
        spec = protocol()
        # Normalize tuples before comparing to a persisted JSON value.
        spec = json.loads(json.dumps(spec))
        if out.exists() and read_json(out) != spec:
            raise ValueError("Frozen settings or code changed. Use a new run directory.")
        if not out.exists():
            write_json(out, spec)
    return sha(out)


def seal(root, scan, folder, spec):
    data, spatial, joint, anchor = context.inputs(root, scan)
    output = folder / "artifacts"
    output.mkdir(exist_ok=True)
    artifacts = {}
    masks = {}
    for series in SERIES:
        src = root / "runs" / series / f"prefix{COUNT}/scan{scan}"
        p = src / "prediction.npz"
        expected = dict(scan=scan, count=COUNT, sha=sha(p), code=sha(context.__file__))
        if read_json(src / "frozen.json") != expected:
            raise ValueError(f"Invalid {series} checkpoint")
        record = load_npz(p)
        if not np.array_equal(record["base"], spatial) or not np.array_equal(record["prop"], joint):
            raise ValueError("Window predictions refer to different depth candidates")
        for key, label in ([("worst", "selected")] if series == "context" else
                           [("worst", "spatial_witness"), ("paired_fit", "both_witnesses")]):
            mask = masks[label] = record[key]
            if np.any(mask & anchor):
                raise ValueError("A candidate modifies a protected anchor")
        artifacts[p.relative_to(root).as_posix()] = sha(p)
    if np.any(spatial[anchor] != joint[anchor]):
        raise ValueError("Full candidate modifies protected anchors")
    for k, z in (("spatial", spatial), ("joint", joint)):
        if z.shape != (256, 256) or not np.all(np.isfinite(z) & (z > 0)):
            raise ValueError(f"Invalid depth for {k}")
    path = output / "camera25.npz"
    real.save(path, spatial=spatial, joint=joint, anchor=anchor, K=data["K"][0],
              **{k: np.where(m, joint, spatial) for k, m in masks.items()}, **{"mask_"+k:m for k,m in masks.items()})
    write_json(folder / "frozen.json", dict(scan=scan, protocol=spec, depth_sha=sha(path), witnesses=artifacts))


def predict(root, scan, folder, spec):
    target = folder / "artifacts/camera25.npz"
    record = folder / "frozen.json"
    if record.exists():
        old = read_json(record)
        if old["protocol"] != spec or old["scan"] != scan or old["depth_sha"] != sha(target):
            raise ValueError("Invalid saved prediction")
        event(folder / "events.jsonl", stage="predict", status="verified", sha256=old["depth_sha"])
        return
    dtu.verify_inputs(root, scan)
    args = SimpleNamespace(root=root, scan=scan, name=f"scan{scan}", device="cuda", runs=root/"runs")
    full = root / "runs/dtu_e1" / args.name
    full.mkdir(parents=True, exist_ok=True)
    base = root / "runs/weighted" / args.name
    argv = ["--root", str(root), "--scan", str(scan)]
    event(folder / "events.jsonl", stage="full_view", status="start")
    real.features(args, full)
    if not (full / "summary.json").exists():
        real.holdout(args, full)
    if not (base / "summary.json").exists():
        weighted.main(["spatial", *argv])
    event(folder / "events.jsonl", stage="full_view", status="done")
    for i in range(COUNT):
        event(folder / "events.jsonl", stage="window", index=i, status="start")
        regions.predict(SimpleNamespace(root=root, scan=scan, device="cuda"), i)
        for series in SERIES:
            context.region(root, scan, i, series)
        event(folder / "events.jsonl", stage="window", index=i, status="done")
    for series in SERIES:
        context.finish(root, scan, COUNT, series)
    seal(root, scan, folder, spec)


def score(root, scan, folder, spec):
    frozen = read_json(folder / "frozen.json")
    path = folder / "artifacts/camera25.npz"
    if frozen["protocol"] != spec or frozen["scan"] != scan or sha(path) != frozen["depth_sha"]:
        raise ValueError("Frozen depth/configuration mismatch")
    depth = load_npz(path)
    truth = root / f"data/audit/scan{scan}_25.pfm"
    gt_sha = dtu.verify_truth(truth, scan)
    gt, _ = audit.read_depth(truth)
    valid = np.isfinite(gt) & (gt > 0)
    if not valid.any():
        raise ValueError("No valid camera-25 reference depths")
    eligible = (depth["spatial"] != depth["joint"]) & ~depth["anchor"] & valid
    errors = {k: np.abs(depth[k][valid]*1000 - gt[valid]) for k in
              ("spatial", "joint", "selected", "spatial_witness", "both_witnesses")}
    rows = {}
    base, alt = errors["spatial"], errors["joint"]
    for k, v in errors.items():
        mask = (depth[k] != depth["spatial"]) & valid
        if not np.isfinite(v).all() or np.any(mask & ~eligible):
            raise ValueError(f"Invalid updates in {k}")
        cov = float(mask.sum()/eligible.sum()) if eligible.any() else 0.
        random = base.mean() + cov*(alt-base)[eligible[valid]].sum()/len(base)
        rows[k] = dict(mae_mm=float(v.mean()), median_mm=float(np.median(v)), within10=float((v<=10).mean()),
                       coverage=float(np.isfinite(depth[k][valid]).mean()), anchors_changed=int((mask & depth["anchor"]).sum()),
                       eligible_pixels=int(eligible.sum()), updated_pixels=int(mask.sum()), fraction=cov,
                       random_expected_mae_mm=float(random), improve5=float((base-v>5).mean()),
                       damage5=float((v-base>5).mean()))
    metrics = folder / "metrics"
    metrics.mkdir(exist_ok=True)
    result = dict(scan=scan, valid=int(valid.sum()), grid_pixels=int(valid.size), protocol=spec,
                  depth_sha=frozen["depth_sha"], pfm_sha=gt_sha, reference_camera=25, methods=rows)
    write_json(metrics / "depth.json", result)
    print(json.dumps(result), flush=True)
    return result


def summary(root, out, spec):
    rows = {}
    for scan in SCANS:
        file = out / f"scan{scan}/metrics/depth.json"
        if file.exists():
            record = read_json(file)
            folder = file.parents[1]
            if (record["protocol"] != spec or record["scan"] != scan or
                    sha(folder / "artifacts/camera25.npz") != record["depth_sha"] or
                    record["depth_sha"] != read_json(folder / "frozen.json")["depth_sha"]):
                raise ValueError("Mismatched scored scene")
            rows[str(scan)] = record
    missing = [i for i in SCANS if str(i) not in rows]
    result = dict(expected=list(SCANS), completed=list(map(int,rows)), missing=missing, scenes=rows)
    if not missing:
        names = next(iter(rows.values()))["methods"].keys()
        vals = {k: np.array([v["methods"][k]["mae_mm"] for v in rows.values()]) for k in names}
        result["macro_mae_mm"] = {k:float(v.mean()) for k,v in vals.items()}
        result["macro_random_expected_mm"] = float(np.mean([s["methods"]["selected"]["random_expected_mae_mm"] for s in rows.values()]))
        diff = vals["selected"] - vals["spatial"]
        result["leave_one_out_selected_minus_spatial_mm"] = {str(i):float(np.delete(diff,j).mean()) for j,i in enumerate(SCANS)}
    write_json(out / "summary.json", result)
    print(json.dumps({k:v for k,v in result.items() if k!="scenes"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "predict", "score", "summary"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--scan", type=int, choices=SCANS)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    group = root / "runs/round2_depth"
    if args.stage == "freeze":
        print("Frozen protocol", freeze(root), flush=True)
        return
    spec = sha(group / "manifest.json")
    if read_json(group / "manifest.json") != json.loads(json.dumps(protocol())):
        raise ValueError("Protocol or source changed")
    if args.stage == "summary":
        with stability.writer(group):
            summary(root, group, spec)
        return
    if args.scan is None:
        parser.error("--scan is required for predict and score")
    folder = group / f"scan{args.scan}"
    with stability.writer(folder):
        event(folder / "events.jsonl", stage=args.stage, status="start", protocol=spec)
        try:
            if args.stage == "predict":
                predict(root, args.scan, folder, spec)
            else:
                score(root, args.scan, folder, spec)
        except Exception as exc:
            event(folder / "events.jsonl", stage=args.stage, status="failed", error=str(exc))
            raise
        event(folder / "events.jsonl", stage=args.stage, status="done")


if __name__ == "__main__":
    main()

