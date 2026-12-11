"""Export depth intervals from the three calibrated, sealed R3 input images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SERVER_ROOT = Path("/UNICOMFS/sysu_xdliang_5/VRLab")
VIEWS = (22, 25, 28)
DEVELOPMENT_SCANS = (24, 37, 40, 106)
REPROJECTION_BOX_PX = 1.5
POSITIVE_Z_M = 1e-9
NUMERIC_TOLERANCE = 1e-12
STATUS = {"finite": 0, "empty": 1, "unbounded": 2, "missing": 3}


def validate_camera(view):
    k, pose = np.asarray(view["K"], dtype=float), np.asarray(view["w2c"], dtype=float)
    if k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(pose).all():
        raise ValueError("Invalid sealed camera dimensions or values")
    if not np.allclose(k[2], [0, 0, 1], atol=NUMERIC_TOLERANCE, rtol=0) or np.linalg.det(k) <= 0:
        raise ValueError("Expected calibrated pinhole pixels with the optical z denominator")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=NUMERIC_TOLERANCE, rtol=0)
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(rotation) < 0):
        raise ValueError("Expected a valid world-to-camera rigid transform")
    return k, pose


def constrain(lower, upper, empty, slope, value, index):
    """Intersect with slope*z + value <= 0 for the selected observations."""
    value = np.broadcast_to(value, slope.shape)
    positive = slope > NUMERIC_TOLERANCE
    negative = slope < -NUMERIC_TOLERANCE
    upper[index[positive]] = np.minimum(upper[index[positive]], -value[positive] / slope[positive])
    lower[index[negative]] = np.maximum(lower[index[negative]], -value[negative] / slope[negative])
    empty[index[~(positive | negative)]] |= value[~(positive | negative)] > NUMERIC_TOLERANCE


def camera_ray_intervals(reference, sides):
    """Use side observation squares to get closed feasible optical-z intervals."""
    k, pose = validate_camera(reference)
    uv = np.asarray(reference["anchor_uv"], dtype=float)
    present = np.asarray(reference["anchor_sides"], dtype=bool)
    observed = np.asarray(reference["anchor_side_uv"], dtype=float)
    world_xyz = np.asarray(reference["anchor_xyz_world_m"], dtype=float)
    n = len(uv)
    if (uv.shape != (n, 2) or not np.isfinite(uv).all() or len(sides) != 2 or present.shape != (n, 2)
            or observed.shape != (n, 2, 2) or not np.array_equal(np.isfinite(observed).all(axis=2), present)
            or world_xyz.shape != (n, 3) or not np.isfinite(world_xyz).all()):
        raise ValueError("Invalid sealed observations for the reference camera")

    # z is reference optical depth: the ray is not Euclidean-normalized.
    rays_camera = np.c_[uv, np.ones(n)] @ np.linalg.inv(k).T
    rotation = pose[:3, :3]
    camera_center = np.linalg.solve(rotation, -pose[:3, 3])
    world_rays = np.linalg.solve(rotation, rays_camera.T).T
    lower = np.full(n, POSITIVE_Z_M)
    upper = np.full(n, np.inf)
    empty = np.zeros(n, dtype=bool)
    nominal_residual_xy = np.full((n, 2, 2), np.nan)

    for slot, side in enumerate(sides):
        side_k, side_pose = validate_camera(side)
        index = np.flatnonzero(present[:, slot])
        side_rotation = side_pose[:3, :3]
        side_shift = side_pose[:3, 3]
        x_slope = world_rays[index] @ side_rotation.T
        x_value = side_rotation @ camera_center + side_shift
        # Positive secondary optical z is imposed separately from pixel bounds.
        constrain(lower, upper, empty, -x_slope[:, 2], POSITIVE_Z_M - x_value[2], index)
        q_slope = x_slope @ side_k.T
        q_value = side_k @ x_value
        lower_pixel = observed[index, slot] - REPROJECTION_BOX_PX
        upper_pixel = observed[index, slot] + REPROJECTION_BOX_PX
        for axis in (0, 1):
            low, high = lower_pixel[:, axis], upper_pixel[:, axis]
            constrain(lower, upper, empty, low * q_slope[:, 2] - q_slope[:, axis],
                      low * q_value[2] - q_value[axis], index)
            constrain(lower, upper, empty, q_slope[:, axis] - high * q_slope[:, 2],
                      q_value[axis] - high * q_value[2], index)

        side_xyz = world_xyz[index] @ side_rotation.T + side_shift
        projectable = side_xyz[:, 2] >= POSITIVE_Z_M
        projected = side_xyz[projectable] @ side_k.T
        nominal_residual_xy[index[projectable], slot] = projected[:, :2] / projected[:, 2, None] - observed[index[projectable], slot]

    empty |= lower > upper
    missing = ~present.any(axis=1)
    state = np.full(n, STATUS["finite"], dtype=np.uint8)
    state[np.isposinf(upper)] = STATUS["unbounded"]
    state[empty] = STATUS["empty"]
    state[missing] = STATUS["missing"]
    lower[empty | missing] = np.nan
    upper[empty | missing] = np.nan
    return dict(lower_z_m=lower, upper_z_m=upper, status=state,
                ray_origin_world_m=camera_center, ray_direction_world_per_optical_z=world_rays,
                side_nominal_reprojection_residual_px=nominal_residual_xy)


def diagnostics(result):
    status = result["status"]
    lo, hi, z = (result[key] for key in ("lower_z_m", "upper_z_m", "anchor_z_m"))
    finite = status == STATUS["finite"]
    with np.errstate(invalid="ignore"):
        inside = (lo <= z + NUMERIC_TOLERANCE) & (z - NUMERIC_TOLERANCE <= hi)
        width = (hi[finite] - lo[finite]) * 1000
    residual = np.linalg.norm(result["side_nominal_reprojection_residual_px"], axis=2)
    good = np.isfinite(residual)
    pct = lambda x: np.percentile(x, [5, 50, 95, 100]).tolist() if len(x) else None
    return dict(anchors=len(status), counts={name: int((status == code).sum()) for name, code in STATUS.items()},
                available_side_count=np.bincount(result["anchor_sides"].sum(axis=1), minlength=3).tolist(),
                nominal_inside_interval=int(inside.sum()), finite_nominal_outside=int((finite & ~inside).sum()),
                finite_width_p05_p50_p95_max_mm=pct(width),
                measured_side_residual_l2_p05_p50_p95_max_px=pct(residual[good]))


def inside(path, allowed_root):
    path = path.resolve(strict=True)
    if allowed_root not in path.parents and path != allowed_root:
        raise ValueError(f"Path resolves outside the allowed experiment root: {path}")
    return path


def freeze_view(root, folder, cam, view, views, entry, stage):
    path = inside(stage.source_path(folder, entry["file"]), root)
    stage.verified(path, entry["sha256"])
    # The legacy loader checks the core arrays and source hashes. It does not
    # expose the archived triangulation residual, which is kept here verbatim.
    with np.load(path, allow_pickle=False) as arrays:
        residual = arrays["anchor_reprojection_px"]
        camera_id = arrays["view"]
    if camera_id.shape != () or int(camera_id) != cam or residual.shape != view["anchor_z_m"].shape:
        raise ValueError(f"R3 supplementary view metadata differs for camera {cam}")
    if not np.isfinite(residual).all() or not np.isfinite(view["anchor_z_m"]).all() or np.any(view["anchor_z_m"] <= 0):
        raise ValueError(f"R3 nominal anchor depths or source residuals are invalid for camera {cam}")
    keep = ("K", "w2c", "anchor_uv", "anchor_z_m", "anchor_xyz_world_m", "anchor_sides", "side_ids", "anchor_side_uv")
    sides = [views[int(cid)] for cid in view["side_ids"]]
    return dict(**{key: view[key] for key in keep}, reference_camera=np.int64(cam),
                anchor_row_id=np.arange(len(residual), dtype=np.int64), anchor_reprojection_px=residual,
                side_K=np.stack([side["K"] for side in sides]), side_w2c=np.stack([side["w2c"] for side in sides]),
                **camera_ray_intervals(view, sides))


def main():
    from experiments import real_anchor_surface as stage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allowed-root", type=Path, default=SERVER_ROOT)
    parser.add_argument("--source", required=True, type=Path, help="R3 directory that contains inputs/scanNN")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scan", nargs="+", choices=stage.DEV + stage.SEEN, type=int, default=DEVELOPMENT_SCANS)
    args = parser.parse_args()
    allowed = args.allowed_root.resolve(strict=True)
    source = inside(args.source, allowed)
    out = args.out.resolve()
    if allowed not in out.parents or out == source or source in out.parents:
        raise ValueError("Use a new output directory within VRLab and outside the frozen source run")
    script_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary = dict(schema_version=1, script_sha256=script_digest, stage="R4-A0/I1 partial real-input evidence export",
                   source_scope="R3 sealed calibrated views 22, 25 and 28; no PFM, scan or other ground truth",
                   depth_units="optical z in metres along the measured reference pixel ray",
                   source_identity="A row ID is local to each sealed reference NPZ; repeated observations across reference views are not independent identities.",
                   policy=dict(side_observation_geometry="Closed square of side pixel residuals, ±1.5 px per axis."
                               " The archived R3 track selection originally used a 1.5 px L2 threshold.",
                               reference_pixel_uncertainty="Fixed measured reference ray",
                               calibration_uncertainty="Not modeled; supplied cameras fixed",
                               min_positive_optical_z_m=POSITIVE_Z_M,
                               visibility="No empty-space status is assigned by missing or infeasible intervals",
                               gate_status="G0a not evaluated; working surface, unexplained rays and structure hypotheses are separate inputs"),
                   status_codes=STATUS, scans={})

    for scan in args.scan:
        folder = source / "inputs" / f"scan{scan}"
        spec = stage.read(inside(folder / "inputs.json", allowed))
        if spec["scan"] != scan or spec["identity"]["scan"] != scan or tuple(sorted(map(int, spec["views"]))) != VIEWS:
            raise ValueError(f"Unexpected source scan/views in {folder}")
        for relative in [spec["mesh"], *(entry["file"] for entry in spec["views"].values())]:
            inside(stage.source_path(folder, relative), allowed)
        _, views, source_digest = stage.load_input(source, scan)
        target = out / f"scan{scan}"
        prior = target / "evidence.json"
        identity = dict(manifest_sha256=source_digest, script_sha256=script_digest,
                        camera_ids=list(VIEWS), frame="DTU central 256 crop; world coordinates in metres",
                        R3_view_hashes={str(cid): spec["views"][str(cid)]["sha256"] for cid in VIEWS})
        if prior.exists():
            receipt = stage.read(prior)
            if receipt["identity"] != identity:
                raise ValueError(f"Source or script changed; select a new output directory: {target}")
            for item in receipt["views"].values():
                stage.verified(target / item["file"], item["sha256"])
        else:
            receipt = dict(identity=identity, views={})
            for cam, view in sorted(views.items()):
                arrays = freeze_view(allowed, folder, cam, view, views, spec["views"][str(cam)], stage)
                destination = target / f"view{cam}-evidence.npz"
                stage.npz_atomic(destination, **arrays)
                receipt["views"][str(cam)] = dict(file=destination.name, sha256=stage.sha(destination),
                                                   **diagnostics(arrays))
            stage.put(prior, receipt)
        summary["scans"][str(scan)] = dict(file=prior.relative_to(out).as_posix(), sha256=stage.sha(prior), **receipt)
        print("EVIDENCE", scan, {cid: entry["counts"] for cid, entry in receipt["views"].items()}, flush=True)
    stage.put(out / "evidence_intervals.json", summary)


if __name__ == "__main__":
    main()

