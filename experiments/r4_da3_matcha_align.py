"""Run MAtCha neural chart alignment with the pinned DA3 optical-depth front end."""

import argparse
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from e1.io import read_json, sha, write_json
from .matcha_stage import OFFICIAL_SHA, artifact_paths
from .r3_prepare_surface import checked_receipt
from .r4_da3_pilot import ROOT, VIEWS, UPSTREAM_SHA, MODEL_REV, FILES, verify_path


MAX_ITERATIONS = 6
REPLAY_LIMIT_UM = 2
MIN_DIRECTION_Z = 1e-8
EDGE_LIMIT_PX = 2.0
STAGE = "r4-i3-align"
REASONS = dict(supported=0, initial_behind_or_nonfinite=1, initial_outside=2,
               initial_invalid_da3=3, iteration_behind_or_nonfinite=4,
               iteration_outside=5, iteration_invalid_da3=6, fixed_point_unresolved=7)
EXACT_SEARCH = dict(zero=0, unique=1, multiple=2, not_attempted=255)


def to_camera(points, w2c):
    return points @ w2c[:3, :3].T + w2c[:3, 3]


def uv_z(points, K):
    q = points @ K.T
    uv = np.full((len(points), 2), np.nan, dtype=np.float64)
    good = np.isfinite(q).all(axis=1) & (q[:, 2] > MIN_DIRECTION_Z)
    uv[good] = q[good, :2] / q[good, 2, None]
    return uv, good


def pixel_queries(camera_xyz, K, valid, edge_limit=0.0):
    pixels, front = uv_z(camera_xyz, K)
    h, w = valid.shape
    lo, hi = np.array([-.5, -.5]), np.array([w-.5, h-.5])
    outside_vector = np.maximum(np.maximum(lo - pixels, pixels - hi), 0)
    outside_distance = np.linalg.norm(outside_vector, axis=1)
    inside = front & (pixels >= lo).all(axis=1) & (pixels < hi).all(axis=1)
    in_domain = inside | (front & (outside_distance <= edge_limit) & (edge_limit > 0))
    coords = np.zeros_like(pixels, dtype=np.int64)
    coords[in_domain] = np.clip(np.floor(pixels[in_domain] + .5), [0, 0], [w-1, h-1]).astype(np.int64)
    usable = in_domain & valid[coords[:, 1], coords[:, 0]]
    return coords, usable, front, in_domain, pixels, outside_distance


def solve_rays(ray, origin, K, depth, valid, reference_z, edge_limit):
    direction = ray[:, 2]
    positive = np.isfinite(ray).all(axis=1) & (direction > MIN_DIRECTION_Z)
    initial_z = np.divide(reference_z - origin[2], direction, out=np.full(len(ray), np.nan), where=positive)
    initial_z[initial_z <= 0] = np.nan
    pixels, ok, front, in_domain, initial_uv, initial_distance = pixel_queries(
        origin + ray * initial_z[:, None], K, valid, edge_limit)
    reason = np.full(len(ray), REASONS["initial_behind_or_nonfinite"], dtype=np.uint8)
    reason[front & ~in_domain] = REASONS["initial_outside"]
    reason[in_domain & ~ok] = REASONS["initial_invalid_da3"]
    reason[ok] = REASONS["fixed_point_unresolved"]
    active, pixels = np.flatnonzero(ok), pixels[ok]
    chosen_uv = np.full((len(ray), 2), -1, dtype=np.int32)
    chosen_z = np.full(len(ray), np.nan, dtype=np.float64)
    latest_uv, latest_distance = initial_uv.copy(), initial_distance.copy()
    initially_supported = len(active)
    for _ in range(MAX_ITERATIONS):
        if not len(active):
            break
        target = depth[pixels[:, 1], pixels[:, 0]].astype(np.float64)
        candidate_z = (target - origin[2]) / direction[active]
        candidate_z[candidate_z <= 0] = np.nan
        hit, usable, front, in_domain, uv, distance = pixel_queries(
            origin + ray[active] * candidate_z[:, None], K, valid, edge_limit)
        latest_uv[active], latest_distance[active] = uv, distance
        reason[active[~front]] = REASONS["iteration_behind_or_nonfinite"]
        reason[active[front & ~in_domain]] = REASONS["iteration_outside"]
        reason[active[in_domain & ~usable]] = REASONS["iteration_invalid_da3"]
        accept = usable & np.all(pixels == hit, axis=1)
        chosen_uv[active[accept]] = hit[accept]
        chosen_z[active[accept]] = candidate_z[accept]
        reason[active[accept]] = REASONS["supported"]
        advance = usable & ~accept
        active, pixels = active[advance], hit[advance]
    return chosen_z, chosen_uv, initially_supported, dict(
        strict_reason=reason, initial_uv=initial_uv, initial_outside_distance_px=initial_distance,
        strict_final_uv=latest_uv, strict_final_outside_distance_px=latest_distance)


def intersected_pixels(start, end, height, width):
    """Enumerate a conservative pixel set for the projected ray segment."""
    # One contiguous x interval per crossed y strip bounds work by the raster
    # dimensions and the segment length, including exact boundary crossings.
    eps = 1e-8
    lo = np.floor(np.minimum(start, end) + .5 - eps)
    hi = np.floor(np.maximum(start, end) + .5 + eps)
    y0, y1 = int(max(lo[1], 0)), int(min(hi[1], height-1))
    rows = np.arange(y0, y1+1, dtype=np.int64)
    if not len(rows):
        return np.empty((0, 2), dtype=np.int64)
    delta = end - start
    if abs(delta[1]) < eps:
        left = np.full(len(rows), min(start[0], end[0]))
        right = np.full(len(rows), max(start[0], end[0]))
    else:
        enter = (rows - .5 - eps - start[1]) / delta[1]
        leave = (rows + .5 + eps - start[1]) / delta[1]
        endpoints = np.clip(np.array([enter, leave]), 0, 1)
        x_at_boundary = start[0] + delta[0] * endpoints
        left, right = x_at_boundary.min(axis=0), x_at_boundary.max(axis=0)
    first = np.maximum(np.floor(left + .5 - eps), 0)
    last = np.minimum(np.floor(right + .5 + eps), width-1)
    spans = np.maximum(last - first + 1, 0).astype(np.int64)
    # Clip first before integer conversion so extremely distant footprints do
    # not overflow the candidate index type in an empty strip.
    first = np.minimum(first, width).astype(np.int64)
    offsets = np.cumsum(spans) - spans
    x = np.arange(int(spans.sum())) - np.repeat(offsets, spans) + np.repeat(first, spans)
    return np.column_stack((x, np.repeat(rows, spans)))


def exact_interior_roots(ray, origin, K, depth, valid, near_z, far_z):
    """Intersect each reachable DA3 depth cell and return all positive roots."""
    direction = ray[2]
    if not np.isfinite(ray).all() or direction <= MIN_DIRECTION_Z or origin[2] >= far_z:
        return np.empty((0, 2), dtype=np.int64), np.empty(0), 0
    endpoints = (np.asarray([max(near_z, origin[2]), far_z]) - origin[2]) / direction
    projected, front = uv_z(origin + ray * endpoints[:, None], K)
    if not front.all():
        # The admissible interval starts at a positive frozen DA3 depth. If
        # this cannot be projected numerically, no root is certified.
        return np.empty((0, 2), dtype=np.int64), np.empty(0), 0
    candidates = intersected_pixels(*projected, *valid.shape)
    x, y = candidates.T
    candidates = candidates[valid[y, x]]
    x, y = candidates.T
    z = (depth[y, x].astype(np.float64) - origin[2]) / direction
    hit, usable, *_ = pixel_queries(origin + ray * z[:, None], K, valid)
    accepted = (z > 0) & usable & (hit == candidates).all(axis=1)
    return candidates[accepted], z[accepted], len(candidates)


def ray_plane_intersections(center, unit_points, pose, K, depth, valid, bounded_edge=False,
                            exact_interior=False):
    """Intersect actual rays and optionally extend verified DA3 edge pixels."""
    if (depth.ndim != 2 or valid.shape != depth.shape or not valid.any()
            or not np.all(np.isfinite(depth[valid]) & (depth[valid] > 0))):
        raise ValueError("Expected a DA3 positive optical-depth raster with an explicit valid mask")
    ray = (unit_points - center) @ pose[:3, :3].T
    origin = to_camera(center, pose)
    reference_z = float(np.median(depth[valid]))
    z, coords, initial, diagnostic = solve_rays(ray, origin, K, depth, valid, reference_z, 0.)
    reasons = diagnostic["strict_reason"]
    distances = diagnostic["strict_final_outside_distance_px"]
    admissible = (np.isin(reasons, [REASONS["initial_outside"], REASONS["iteration_outside"]])
                  & (distances <= EDGE_LIMIT_PX))
    use_edge = np.zeros(len(z), dtype=bool)
    edge_reason = np.full(len(z), 255, dtype=np.uint8)
    final_uv = diagnostic["strict_final_uv"].copy()
    final_distance = distances.copy()
    found = np.full(len(z), EXACT_SEARCH["not_attempted"], dtype=np.uint8)
    tested = np.zeros(len(z), dtype=np.int32)
    roots = np.zeros(len(z), dtype=np.int32)
    if exact_interior:
        near_z = float(depth[valid].min())
        far_z = float(depth[valid].max())
        for index in np.flatnonzero(reasons == REASONS["fixed_point_unresolved"]):
            cells, optical_z, tested[index] = exact_interior_roots(
                ray[index], origin, K, depth, valid, near_z, far_z)
            roots[index] = len(cells)
            found[index] = min(len(cells), EXACT_SEARCH["multiple"])
            if len(cells) == 1:
                z[index], coords[index] = optical_z[0], cells[0]
                uv, _ = uv_z((origin + ray[index] * z[index])[None], K)
                final_uv[index], final_distance[index] = uv[0], 0.
    missing = ~np.isfinite(z)
    diagnostic["bounded_edge_admissible"] = admissible
    if bounded_edge and missing.any() and np.all(admissible[missing]):
        ext_z, ext_coords, _, extended = solve_rays(
            ray[missing], origin, K, depth, valid, reference_z, EDGE_LIMIT_PX)
        final_uv[missing] = extended["strict_final_uv"]
        final_distance[missing] = extended["strict_final_outside_distance_px"]
        edge_reason[missing] = extended["strict_reason"]
        if np.isfinite(ext_z).all():
            z[missing] = ext_z
            coords[missing] = ext_coords
            use_edge[missing] = True
    diagnostic.update(final_uv=final_uv, final_outside_distance_px=final_distance,
                      bounded_edge_continued=use_edge, bounded_edge_trial_reason=edge_reason,
                      exact_interior_result=found, exact_interior_root_count=roots,
                      exact_interior_valid_cells_checked=tested)
    return z, coords, initial, diagnostic


def verify_replay(points, pose, K, da3, valid, expected_uv, continued):
    calibrated = to_camera(points, pose)
    # Only strictly rejected rays explicitly accepted by the bounded-edge
    # diagnostic may be checked with a clipped coordinate rule.
    pixels, supported, _, _, _, distance = pixel_queries(calibrated, K, valid)
    if continued.any():
        pixels[continued], supported[continued], _, _, _, _ = pixel_queries(
            calibrated[continued], K, valid, EDGE_LIMIT_PX)
    same_pixel = supported & np.all(pixels == expected_uv, axis=1)
    target = da3[expected_uv[:, 1], expected_uv[:, 0]]
    replay_um = np.abs(calibrated[:, 2] - target) * 1e6
    if not np.all(same_pixel):
        raise ValueError(f"Native float32 backprojection changed {np.count_nonzero(~same_pixel)} DA3 pixel assignments")
    maximum = float(replay_um.max())
    if maximum > REPLAY_LIMIT_UM:
        raise ValueError(f"Native float32 backprojection misses DA3 optical depths by {maximum:.3f} um")
    return maximum, float(distance[continued].max()) if continued.any() else 0.


def write_ray_diagnostic(path, width, diagnostic, coords, z):
    part = path.with_suffix(".partial")
    with part.open("wb") as stream:
        np.savez_compressed(stream, **diagnostic, da3_sample_xy=coords, native_optical_z=z,
                            native_grid_width=np.int64(width))
    os.replace(part, path)


def max_finite(values):
    finite = values[np.isfinite(values)]
    return float(finite.max()) if len(finite) else None


def emit(log, event, **fields):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), event=event, **fields),
                                allow_nan=False) + "\n")
    print(event, fields, flush=True)


class NativeDepthProvider:
    def __init__(self, data, log, bounded_edge, exact_interior, matched_support_da2=False):
        self.data = data
        self.log = log
        self.bounded_edge = bounded_edge
        self.exact_interior = exact_interior
        self.matched_support_da2 = matched_support_da2
        self.audit_folder = log.parent / "ray-maps"
        self.audit_folder.mkdir(exist_ok=True)
        self.views = {}

    def depth(self, wrapper, camera_idx, image, image_name, da2_depth=None):
        import torch

        view = int(Path(image_name).stem)
        if view in self.views:
            raise ValueError(f"Duplicate official chart input: {view}")
        index = VIEWS.index(view)
        pose = self.data["w2c_input"][index]
        K = self.data["K_processed"][index]
        da3 = self.data["depth_z"][index]
        valid = self.data["valid"][index]
        height, width = image.shape[:2]
        p3d = wrapper.p3d_cameras[camera_idx]
        center = p3d.get_camera_center()[0].double().cpu().numpy()
        # Use the actual pinned backprojector, which uses a nontrivial NDC
        # sampling rule and a centred FoV. Do not reconstruct rays from JSON.
        ones = torch.ones((height, width), device=image.device, dtype=torch.float32)
        units = wrapper.backproject_depth(camera_idx, ones).double().cpu().numpy()
        z, pix, initially_supported, diagnostic = ray_plane_intersections(
            center, units, pose, K, da3, valid, self.bounded_edge, self.exact_interior)
        filled = np.isfinite(z)
        if da2_depth is not None:
            if da2_depth.numel() != len(z):
                raise ValueError("Official DA2 depth raster has an unexpected shape")
            da2 = da2_depth.reshape(height, width)
            candidate = torch.as_tensor(z.reshape(height, width), device=da2.device, dtype=da2.dtype)
            probe = torch.where(torch.isfinite(candidate), candidate, da2)
            projected = wrapper.backproject_depth(camera_idx, probe).detach().double().cpu().numpy()
            camera_points = to_camera(projected, pose)
            replay_pixels, supported, _, _, _, _ = pixel_queries(camera_points, K, valid)
            replay_target = da3[replay_pixels[:, 1], replay_pixels[:, 0]]
            filled &= (supported & np.all(replay_pixels == pix, axis=1)
                       & (np.abs(camera_points[:, 2] - replay_target) <= REPLAY_LIMIT_UM * 1e-6))
            diagnostic["uses_original_da2"] = ~filled
            diagnostic["original_da2_z_m"] = da2.detach().cpu().numpy().reshape(-1)
        reasons = diagnostic["strict_reason"]
        distances = diagnostic["strict_final_outside_distance_px"]
        continued = diagnostic["bounded_edge_continued"]
        file = verify_path(self.audit_folder, self.audit_folder / f"view{view}.npz", strict=False)
        write_ray_diagnostic(file, width, diagnostic, pix, z)
        reason_counts = {}
        for label, code in REASONS.items():
            selected = (reasons == code)
            reason_counts[label] = dict(count=int(np.count_nonzero(selected)),
                                        max_outside_px=max_finite(distances[selected]))
        counters = dict(view=view, shape=[height, width], total=len(z), accepted=int(filled.sum()),
                        initial_supported=initially_supported, strict_reasons=reason_counts,
                        original_da2_rays=int((~filled).sum()) if da2_depth is not None else 0,
                        usable_da3_fraction=float(filled.mean()),
                        bounded_edge_admissible=int(np.count_nonzero(diagnostic["bounded_edge_admissible"])),
                        bounded_edge_continued=int(np.count_nonzero(continued)),
                        max_outside_px_among_continued=max_finite(
                            diagnostic["final_outside_distance_px"][continued]),
                        exact_interior_results={
                            name: int(np.count_nonzero(diagnostic["exact_interior_result"] == code))
                            for name, code in EXACT_SEARCH.items()},
                        exact_interior_valid_cells_checked=int(
                            diagnostic["exact_interior_valid_cells_checked"].sum()),
                        ray_map=str(file), ray_map_sha256=sha(file))
        emit(self.log, "mapped", **counters)
        if da2_depth is not None and filled.mean() < .95:
            raise ValueError(f"Matched support below 95% in view {view}")
        if da2_depth is None and not np.all(filled):
            raise ValueError(f"DA3 did not map to {np.count_nonzero(~filled)} native rays in view {view}. "
                             f"Strict reason and projected pixel diagnostics: {file}")
        value = torch.as_tensor(z.reshape(height, width), dtype=ones.dtype, device=ones.device)
        if da2_depth is not None:
            value = torch.where(torch.as_tensor(filled.reshape(height, width), device=value.device), value, da2)
            if not bool(torch.isfinite(value).all() & (value > 0).all()):
                raise ValueError("Hybrid optical depth contains invalid values")
        return value, (view, pix, continued, counters, filled)

    def verify(self, points, audit):
        view, pixels, continued, counters, filled = audit
        index = VIEWS.index(view)
        replay, edge_distance = verify_replay(
            points.detach().reshape(-1, 3).double().cpu().numpy()[filled],
            self.data["w2c_input"][index], self.data["K_processed"][index],
            self.data["depth_z"][index], self.data["valid"][index], pixels[filled], continued[filled])
        self.views[str(view)] = dict(**counters, maximum_native_replay_um=replay,
                                     replay_max_outside_px=edge_distance)
        emit(self.log, "ray_replay_passed", **self.views[str(view)])


def replacement_pointmap(official, provider):
    """Replace the two DA2-only sections of the exact frozen pointmap constructor."""
    source = inspect.getsource(official)
    load_start = source.index("    # Load DepthAnythingV2 model")
    load_end = source.index("    # Get indices of images to process", load_start)
    start = source.index("        # Points3d", load_end)
    end = source.index("        # Confidence", start)
    original = source[start:end]
    step = "        points3d_i = pointmap_cameras.backproject_depth(cam_idx=cam_idx, depth=depth).view(_height, _width, 3)\n"
    if original.count(step) != 1 or original.count("fit_depth_to_point_cloud(") != 1:
        raise RuntimeError("Frozen official constructor no longer matches")
    injected = (
        "        depth, audit = da3_provider.depth(pointmap_cameras, cam_idx, gt_image, image_name)\n"
        + step + "        da3_provider.verify(points3d_i, audit)\n\n"
    )
    if provider.matched_support_da2:
        injected = injected.replace("gt_image, image_name)", "gt_image, image_name, da2_depth=depth)")
        overlay = source[:start] + original[:original.index(step)] + injected + source[end:]
    else:
        overlay = source[:load_start] + source[load_end:start] + injected + source[end:]
    scope = dict(official.__globals__, da3_provider=provider)
    exec(compile(overlay, "<pinned-matcha-da3-pointmap-overlay>", "exec"), scope)
    return scope[official.__name__]


def confirmed_inputs(run, pilot, scan):
    site = verify_path(run, run / "e2" / f"scan{scan}")
    native = verify_path(site, site / "native")
    manifest = verify_path(site, site / "input/input.json")
    try:
        sfm = checked_receipt(native, "sfm")
        old = checked_receipt(native, "align")
    except (FileNotFoundError, ValueError):
        raise ValueError(f"The original scene is missing its pinned MAtCha receipts: {native}") from None
    manifest_hash = sha(manifest)
    sfm_hash = sha(native / "round2-sfm.json")
    if (sfm["fingerprint"]["manifest"] != manifest_hash or old["fingerprint"]["sfm"] != sfm_hash):
        raise ValueError("The official SfM scene does not trace to the actual three input photos")
    da = verify_path(pilot, pilot / f"scan{scan}")
    primary = verify_path(da, da / "primary.npz")
    meta = read_json(verify_path(da, da / "primary.json"))
    expected = dict(scan=scan, views=list(VIEWS), upstream_sha=UPSTREAM_SHA, model_revision=MODEL_REV,
                    model_files=FILES, input_manifest_sha256=manifest_hash,
                    align_to_input_ext_scale=True, infer_gs=False,
                    input_mode="native_rectified", native_sfm_receipt_sha256=sfm_hash)
    if any(meta["identity"].get(k) != v for k, v in expected.items()) or meta["npz_sha256"] != sha(primary):
        raise ValueError("DA3 primary output differs from the frozen inputs and model")
    scale_file = verify_path(da, da / "scale_check.json")
    scales = read_json(scale_file)
    if (scales["identity"] != meta["identity"]
            or scales["metrics"]["scale_multiplier"] != 2
            or any(row is None or row["p95"] > .01
                   for row in scales["metrics"]["relative_depth_abs_error_by_view"])):
        raise ValueError("DA3 failed the pre-alignment scale check (1% p95 in all three views)")
    with np.load(primary, allow_pickle=False) as npz:
        keys = ("depth_z", "K_processed", "w2c_input", "valid")
        data = {key: npz[key] for key in keys}
        if tuple(npz["views"]) != VIEWS or float(npz["scale_multiplier"]) != 1:
            raise ValueError("Unexpected DA3 calibration or view order")
        frozen_K = [meta["identity"]["native_rectification"][str(v)]["rectified_K"] for v in VIEWS]
        np.testing.assert_allclose(npz["K_input"], frozen_K, rtol=0, atol=1e-8)
    rows = sorted(read_json(manifest)["views"], key=lambda row: row["view"])
    np.testing.assert_allclose(data["w2c_input"], [row["world_to_camera_m"] for row in rows],
                               atol=1e-8, rtol=0)
    inputs = dict(scan=scan, native_sfm_receipt=sfm_hash, native_alignment=sha(native / "round2-align.json"),
                  da3_primary=meta["npz_sha256"], da3_scale_check=sha(scale_file), manifest=manifest_hash)
    return native, data, inputs, sfm["artifacts"]


def isolated_scene(original, new, assets):
    new.mkdir(parents=True, exist_ok=True)
    for name in ("images", "pointmaps", "cameras.json", "points.ply"):
        source = verify_path(ROOT, original / name)
        target = new / name
        if target.is_symlink():
            if target.resolve(strict=True) != source:
                raise ValueError(f"Unexpected scene link: {target}")
        else:
            target.symlink_to(source, target_is_directory=source.is_dir())
    # COLMAP readers may create a cached points3D.ply beside the binaries.
    # Copy the three source binaries into a new writable R4 tree.
    for name, digest in assets.items():
        if not name.startswith("sparse/0/"):
            continue
        target = verify_path(new, new / name, strict=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            part = target.with_suffix(".partial")
            shutil.copyfile(verify_path(ROOT, original / name), part)
            os.replace(part, target)
        if sha(target) != digest:
            raise ValueError(f"Unexpected COLMAP asset: {name}")


def align(args):
    original, da3, fingerprints, assets = confirmed_inputs(args.source, args.pilot, args.scan)
    output = verify_path(args.out, args.out / f"scan{args.scan}", strict=False)
    scene = verify_path(output, output / "native", strict=False)
    output.mkdir(parents=True, exist_ok=True)
    log = output / (STAGE + ".jsonl")
    receipt = scene / (STAGE + ".json")
    entry = args.repo / "scripts/align_charts.py"
    config = args.repo / "configs/charts_alignment/default.yaml"
    fingerprints.update(adapter_sha=sha(Path(__file__)), official=OFFICIAL_SHA,
                        upstream_entry=sha(entry), charts_alignment_config=sha(config),
                        edge_policy="bounded_DA3_edge_continuation" if args.bounded_edge else "strict",
                        edge_limit_px=EDGE_LIMIT_PX if args.bounded_edge else 0.,
                        exact_interior=args.exact_interior, matched_support_da2=args.matched_support_da2)
    if receipt.exists():
        existing = read_json(receipt)
        if (existing["inputs"] == fingerprints and existing["artifacts"] == artifact_paths("align", scene)
                and all(sha(verify_path(output, Path(r["ray_map"]))) == r["ray_map_sha256"]
                        for r in existing["replay"].values())):
            emit(log, "verified_existing", artifacts=existing["artifacts"])
            return
        raise ValueError("Existing I3 receipt differs. Use an independent output directory.")
    isolated_scene(original, scene, assets)
    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))
    import torch
    from matcha.pointmap import depthanythingv2 as pointmap

    if not torch.cuda.is_available():
        raise RuntimeError("Native MAtCha chart alignment needs CUDA")
    provider = NativeDepthProvider(da3, log, args.bounded_edge, args.exact_interior, args.matched_support_da2)
    overlay = replacement_pointmap(pointmap.get_pointmap_from_sfm_data_with_depthanything, provider)
    command = [str(entry), "--source_path", str(scene), "--mast3r_scene", str(scene),
               "--output_path", str(scene)]
    emit(log, "started", inputs=fingerprints, argv=command, gpu=torch.cuda.get_device_name())
    try:
        with patch.object(pointmap, "get_pointmap_from_sfm_data_with_depthanything", overlay):
            with patch.object(sys, "argv", command):
                runpy.run_path(str(entry), run_name="__main__")
    except BaseException as error:
        emit(log, "failed", reason=str(error))
        raise
    if set(provider.views) != set(map(str, VIEWS)):
        raise ValueError("The official pipeline did not consume all three verified DA3 views")
    files = artifact_paths("align", scene)
    write_json(receipt, dict(inputs=fingerprints, artifacts=files, replay=provider.views,
                             method="DA3 optical-z sampled on the actual pinned MAtCha rays; official neural alignment unchanged"))
    emit(log, "completed", artifacts=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "source", "pilot", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--scan", type=int, choices=(24, 37, 40, 106), required=True)
    parser.add_argument("--bounded-edge", action="store_true",
                        help="Diagnostic: continue only valid DA3 boundary samples within 2 pixels")
    parser.add_argument("--exact-interior", action="store_true",
                        help="Enumerate projected depth cells only for interior fixed-point failures")
    parser.add_argument("--matched-support-da2", action="store_true",
                        help="Hybrid ablation: keep upstream DA2 only at uncertified native rays")
    args = parser.parse_args()
    if args.bounded_edge and args.matched_support_da2:
        parser.error("Matched support uses only in-domain verified DA3 rays")
    for key in ("repo", "source", "pilot", "out"):
        setattr(args, key, verify_path(ROOT, getattr(args, key), strict=(key != "out")))
    if (args.out in {args.repo, args.source, args.pilot}
            or args.source in args.out.parents or args.repo in args.out.parents):
        parser.error("Write I3 artifacts to a separate experiment directory")
    sha_actual = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"],
                                         text=True).strip()
    if sha_actual != OFFICIAL_SHA or subprocess.check_output(
        ["git", "-C", str(args.repo), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("Require the original clean pinned MAtCha repository")
    import fcntl
    args.out.mkdir(parents=True, exist_ok=True)
    with verify_path(args.out, args.out / f"scan{args.scan}.lock", strict=False).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        align(args)


if __name__ == "__main__":
    main()

