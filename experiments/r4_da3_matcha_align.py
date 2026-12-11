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
STAGE = "r4-i3-align"


def to_camera(points, w2c):
    return points @ w2c[:3, :3].T + w2c[:3, 3]


def uv_z(points, K):
    q = points @ K.T
    uv = np.full((len(points), 2), np.nan, dtype=np.float64)
    good = np.isfinite(q).all(axis=1) & (q[:, 2] > MIN_DIRECTION_Z)
    uv[good] = q[good, :2] / q[good, 2, None]
    return uv, good


def sampled_pixels(camera_xyz, K, valid):
    pixels, front = uv_z(camera_xyz, K)
    h, w = valid.shape
    inside = front & (pixels >= [-.5, -.5]).all(axis=1) & (pixels < [w-.5, h-.5]).all(axis=1)
    coords = np.zeros_like(pixels, dtype=np.int64)
    coords[inside] = np.floor(pixels[inside] + .5).astype(np.int64)
    inside &= valid[coords[:, 1], coords[:, 0]]
    return coords, inside


def ray_plane_intersections(center, unit_points, pose, K, depth, valid):
    """Return nominal P3D optical z at the stable nearest DA3 pixel on each ray."""
    if (depth.ndim != 2 or valid.shape != depth.shape or not valid.any()
            or not np.all(np.isfinite(depth[valid]) & (depth[valid] > 0))):
        raise ValueError("Expected a DA3 positive optical-depth raster with an explicit valid mask")
    ray = (unit_points - center) @ pose[:3, :3].T
    origin = to_camera(center, pose)
    direction = ray[:, 2]
    reference_z = float(np.median(depth[valid]))
    initial = np.flatnonzero(direction > MIN_DIRECTION_Z)
    initial_z = (reference_z - origin[2]) / direction[initial]
    initial = initial[initial_z > 0]
    initial_z = (reference_z - origin[2]) / direction[initial]
    pixels, ok = sampled_pixels(origin + ray[initial] * initial_z[:, None], K, valid)
    active, pixels = initial[ok], pixels[ok]
    h = len(unit_points)
    chosen_uv = np.full((h, 2), -1, dtype=np.int32)
    chosen_z = np.full(h, np.nan, dtype=np.float64)
    initially_supported = len(active)
    for _ in range(MAX_ITERATIONS):
        if not len(active):
            break
        target = depth[pixels[:, 1], pixels[:, 0]].astype(np.float64)
        candidate_z = (target - origin[2]) / direction[active]
        hit, usable = sampled_pixels(origin + ray[active] * candidate_z[:, None], K, valid)
        usable &= candidate_z > 0
        accept = usable & np.all(pixels == hit, axis=1)
        chosen_uv[active[accept]] = hit[accept]
        chosen_z[active[accept]] = candidate_z[accept]
        advance = usable & ~accept
        active, pixels = active[advance], hit[advance]
    return chosen_z, chosen_uv, initially_supported


def verify_replay(points, pose, K, da3, valid, expected_uv):
    calibrated = to_camera(points, pose)
    pixels, supported = sampled_pixels(calibrated, K, valid)
    same_pixel = supported & np.all(pixels == expected_uv, axis=1)
    target = da3[expected_uv[:, 1], expected_uv[:, 0]]
    replay_um = np.abs(calibrated[:, 2] - target) * 1e6
    if not np.all(same_pixel):
        raise ValueError(f"Native float32 backprojection changed {np.count_nonzero(~same_pixel)} DA3 pixel assignments")
    maximum = float(replay_um.max())
    if maximum > REPLAY_LIMIT_UM:
        raise ValueError(f"Native float32 backprojection misses DA3 optical depths by {maximum:.3f} um")
    return maximum


def emit(log, event, **fields):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), event=event, **fields),
                                allow_nan=False) + "\n")
    print(event, fields, flush=True)


class NativeDepthProvider:
    def __init__(self, data, log):
        self.data = data
        self.log = log
        self.views = {}

    def depth(self, wrapper, camera_idx, image, image_name):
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
        z, pix, initially_supported = ray_plane_intersections(center, units, pose, K, da3, valid)
        filled = np.isfinite(z)
        counters = dict(view=view, shape=[height, width], total=len(z), accepted=int(filled.sum()),
                        initial_supported=initially_supported)
        emit(self.log, "mapped", **counters)
        if not np.all(filled):
            raise ValueError(f"DA3 did not map to {np.count_nonzero(~filled)} native rays in view {view}")
        return torch.as_tensor(z.reshape(height, width), dtype=ones.dtype, device=ones.device), (view, pix, counters)

    def verify(self, points, audit):
        view, pixels, counters = audit
        index = VIEWS.index(view)
        replay = verify_replay(points.detach().reshape(-1, 3).double().cpu().numpy(),
                               self.data["w2c_input"][index], self.data["K_processed"][index],
                               self.data["depth_z"][index], self.data["valid"][index], pixels)
        self.views[str(view)] = dict(**counters, maximum_native_replay_um=replay)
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
                        upstream_entry=sha(entry), charts_alignment_config=sha(config))
    if receipt.exists():
        existing = read_json(receipt)
        if existing["inputs"] == fingerprints and existing["artifacts"] == artifact_paths("align", scene):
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
    provider = NativeDepthProvider(da3, log)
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
    args = parser.parse_args()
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

