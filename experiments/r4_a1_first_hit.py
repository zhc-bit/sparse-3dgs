"""Compare two sealed DTU-world meshes on a fixed PFM first-hit denominator."""

import argparse
from pathlib import Path

import numpy as np

from . import real_anchor_surface as surface
from .dtu import HASHES
from .heldout_mesh_first_hit import HELD, SIZE, camera, pfm_source


CAPS_MM = (20, 50, 100, 200)
CONTROL = 25


def score_view(gt, before, after):
    """Depth arrays are optical-axis millimetres; nonpositive/NaN depths miss."""
    if gt.ndim != 2 or gt.shape != before.shape or gt.shape != after.shape:
        raise ValueError("Expected three matching depth grids")
    valid = np.isfinite(gt) & (gt > 0)
    if not valid.any():
        raise ValueError("No valid PFM depths")
    measured = gt[valid]
    predicted = {"before": before[valid], "after": after[valid]}
    hits = {arm: np.isfinite(dep) & (dep > 0) for arm, dep in predicted.items()}
    error = {
        arm: np.where(hits[arm], np.abs(dep - measured), np.inf)
        for arm, dep in predicted.items()
    }
    stats = surface.paired_rays(gt, before, after, valid)
    stats["both_miss"] = stats["valid"] - stats["paired"] - stats["lost"] - stats["gained"]
    stats["gained_within20"] = int((~hits["before"] & (error["after"] <= 20)).sum())
    stats["before_within20"] = int((error["before"] <= 20).sum())
    stats["after_within20"] = int((error["after"] <= 20).sum())
    stats["fixed_denominator_sums_mm"] = {
        str(cap): {arm: float(np.minimum(err, cap).sum()) for arm, err in error.items()}
        for cap in CAPS_MM
    }
    return stats


def pool_views(views):
    """Pool viewing rays within one scene. Scene means can then be equally weighted."""
    denominator = sum(row["valid"] for row in views)
    paired = sum(row["paired"] for row in views)
    totals = {key: sum(row[key] for row in views) for key, val in views[0].items()
              if isinstance(val, int)}
    for arm in ("before", "after"):
        count = totals[f"{arm}_hit"]
        totals[f"{arm}_coverage"] = count / denominator
        totals[f"{arm}_paired_mae_mm"] = (
            sum(row[f"{arm}_paired_mae_mm"] * row["paired"] for row in views if row["paired"]) / paired
            if paired else None
        )
    totals["delta_paired_mae_mm"] = (
        totals["after_paired_mae_mm"] - totals["before_paired_mae_mm"] if paired else None
    )
    totals["fixed_denominator_mm"] = {}
    for cap in CAPS_MM:
        sums = {arm: sum(row["fixed_denominator_sums_mm"][str(cap)][arm] for row in views)
                for arm in ("before", "after")}
        totals["fixed_denominator_mm"][str(cap)] = dict(
            before=sums["before"] / denominator, after=sums["after"] / denominator,
            delta=(sums["after"] - sums["before"]) / denominator,
        )
    return totals


def run(args):
    paths = {arm: getattr(args, arm).resolve(strict=True) for arm in ("before", "after")}
    camera_file = args.assets / "data" / f"scan{args.scan}" / "cameras.npz"
    identity = dict(scan=args.scan, views=list(args.views),
                    code_sha256=surface.sha(Path(__file__)),
                    camera_sha256=HASHES[args.scan][0],
                    meshes={arm: dict(path=str(path), sha256=surface.sha(path))
                            for arm, path in paths.items()})
    existing = surface.read(args.out) if args.out.exists() else None
    if existing is not None and existing.get("inputs") != identity:
        raise ValueError("Output already belongs to a different frozen comparison")
    scenes = {arm: surface.mesh_scene(path, args.threads)[1] for arm, path in paths.items()}
    uv = np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T
    report = dict(inputs=identity, views={}, protocol=dict(
        renderer="Open3D two-sided first hit", depth="optical-axis z in mm",
        shape=[SIZE, SIZE], valid="finite positive PFM only", miss="cap for every valid ray",
        caps_mm=list(CAPS_MM), scene_aggregation="pooled within scene, then equal weight across scenes",
    ))
    for cid in args.views:
        cam = camera(camera_file, args.scan, cid)
        gt, pfm_sha = pfm_source(args.assets, args.truth, args.scan, cid)
        rays = surface.raw_rays(cam, uv)
        dep, face = {}, {}
        for arm, scene in scenes.items():
            z, ids, _ = surface.cast(scene, rays, args.threads)
            dep[arm] = z.reshape(SIZE, SIZE) * 1000.
            face[arm] = ids.reshape(SIZE, SIZE)
        role = "input_control" if cid == CONTROL else "held_out"
        row = dict(role=role, pfm_sha256=pfm_sha, metrics=score_view(gt, **dep))
        if args.maps_dir:
            dst = args.maps_dir / f"scan{args.scan}-view{cid}.npz"
            surface.npz_atomic(dst, valid_pfm=np.isfinite(gt) & (gt > 0),
                               before_mm=dep["before"], after_mm=dep["after"],
                               before_face=face["before"], after_face=face["after"])
            row["maps"] = dict(path=str(dst.resolve()), sha256=surface.sha(dst))
        report["views"][str(cid)] = row
        print(f"scan{args.scan} view{cid} {role} valid_pfm={row['metrics']['valid']}", flush=True)
    for role in ("held_out", "input_control"):
        rows = [view["metrics"] for view in report["views"].values() if view["role"] == role]
        if rows:
            report[role] = pool_views(rows)
    if any(surface.sha(path) != identity["meshes"][arm]["sha256"] for arm, path in paths.items()):
        raise ValueError("A mesh changed during scoring")
    surface.put(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "truth", "before", "after", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scan", type=int, choices=tuple(HASHES), required=True)
    parser.add_argument("--views", type=int, nargs="+", choices=(*HELD, CONTROL), default=HELD)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--maps-dir", type=Path, help="Optional first-hit buffers for this comparison")
    args = parser.parse_args()
    if args.threads < 1 or len(set(args.views)) != len(args.views):
        parser.error("Positive threads and distinct views are required")
    if args.out.suffix.lower() != ".json":
        parser.error("--out must be a JSON filename")
    if any(path.suffix.lower() != ".ply" for path in (args.before, args.after)):
        parser.error("--before and --after must be PLY meshes in DTU-world metres")
    run(args)


if __name__ == "__main__":
    main()
