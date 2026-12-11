"""Cache calibrated DA3 depth proposals and check the scale interface on DTU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np


ROOT = Path("/UNICOMFS/sysu_xdliang_5/VRLab")
VIEWS = (22, 25, 28)
UPSTREAM_SHA = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
MODEL_REV = "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"
FILES = {
    "config.json": "744dcaf53859490ed92fc6cb98d68d3daf624b8c54533aaf604bdb53f06321f5",
    "model.safetensors": "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64",
}
RESOLUTION = 504
REF_VIEW = "saddle_balanced"
PROCESS_METHOD = "upper_bound_resize"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def verify_path(parent, path, strict=True):
    real = path.resolve(strict=strict)
    if parent not in real.parents:
        raise ValueError(f"Path outside {parent}: {path}")
    return real


def load_scene(source, scan):
    folder = source / "e2" / f"scan{scan}" / "input"
    manifest = verify_path(ROOT, folder / "input.json")
    note = read_json(manifest)
    rows = sorted(note["views"], key=lambda row: row["view"])
    if ([row["view"] for row in rows] != list(VIEWS)
            or note["coordinate_unit"] != "metres"
            or note["camera_convention"] != "opencv"):
        raise ValueError(f"Unexpected camera manifest: {manifest}")

    outputs = note["outputs"]
    images = []
    for row, view in zip(rows, VIEWS):
        name = f"images/{view:06d}.png"
        image = verify_path(ROOT, folder / name)
        if (row["filename"] != image.name or row["crop"] != [200, 0, 1200]
                or sha(image) != outputs[name]):
            raise ValueError(f"Frozen input crop does not match: {image}")
        images.append(image)

    intrinsics = np.asarray([row["K_input"] for row in rows], dtype=np.float64)
    work_intrinsics = np.asarray([row["K_depth"] for row in rows], dtype=np.float64)
    extrinsics = np.asarray([row["world_to_camera_m"] for row in rows], dtype=np.float64)
    if (intrinsics.shape != (3, 3, 3) or work_intrinsics.shape != (3, 3, 3)
            or not np.isfinite(intrinsics).all() or not np.isfinite(work_intrinsics).all()
            or not np.allclose(intrinsics[:, 2], [0, 0, 1])
            or not np.allclose(work_intrinsics[:, 2], [0, 0, 1])
            or np.any(intrinsics[:, [0, 1], [0, 1]] <= 0)
            or np.any(work_intrinsics[:, [0, 1], [0, 1]] <= 0)
            or extrinsics.shape != (3, 4, 4) or not np.isfinite(extrinsics).all()
            or not np.allclose(extrinsics[:, 3], [0, 0, 0, 1])):
        raise ValueError("Expected finite pinhole K and homogeneous world-to-camera matrices")
    rotation = extrinsics[:, :3, :3]
    np.testing.assert_allclose(rotation @ rotation.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(3), rotation.shape), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-5)
    return {
        "manifest": manifest, "images": images, "image_hashes": outputs,
        "K": intrinsics, "K_work": work_intrinsics, "extrinsics": extrinsics,
        "input_wh": [1200, 1200], "input_mode": "prepared_square",
    }


def native_rectified_scene(source, scan):
    """Use the actual pinned MAtCha image FoV for a paired I3 input."""
    import cv2
    from .matcha_stage import OFFICIAL_SHA, artifact_paths
    from .training_frame_probe import calibrated_target

    scene = load_scene(source, scan)
    site = scene["manifest"].parent.parent
    native = verify_path(site, site / "native")
    receipt_path = verify_path(native, native / "round2-sfm.json")
    receipt = read_json(receipt_path)
    if (receipt["fingerprint"]["official"] != OFFICIAL_SHA
            or receipt["fingerprint"]["manifest"] != sha(scene["manifest"])
            or receipt["artifacts"] != artifact_paths("sfm", native)):
        raise ValueError("Native rectification does not trace to the pinned scene")

    new_images, intrinsics, sizes = [], [], []
    diagnostic = {}
    prepared = verify_path(site, site / "input/cameras.npz")
    if sha(prepared) != scene["image_hashes"]["cameras.npz"]:
        raise ValueError("Frozen metric cameras changed")
    with np.load(prepared, allow_pickle=False) as cameras:
        for i, (view, before) in enumerate(zip(VIEWS, scene["images"])):
            name = f"images/{view:06d}.png"
            path = verify_path(native, native / name)
            mat = cameras[f"world_mat_{i}"].astype(np.float32) @ cameras[f"scale_mat_{i}"].astype(np.float32)
            camera = cv2.decomposeProjectionMatrix(mat[:3, :4])[0]
            camera /= camera[2, 2]
            np.testing.assert_allclose(camera, scene["K"][i], atol=1.e-3, rtol=1.e-6)
            target, wh = calibrated_target(camera, 1200, 1200)
            original = cv2.imread(str(before))
            image = cv2.imread(str(path))
            if original is None or image is None or original.shape != (1200, 1200, 3) or image.shape != (*wh[::-1], 3):
                raise ValueError(f"Unexpected paired rectified raster for view {view}")
            maps = cv2.initUndistortRectifyMap(camera, np.zeros(4), None, target, wh, cv2.CV_32FC2)
            replay = cv2.remap(original, *maps, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            difference = np.abs(replay.astype(np.int16) - image)
            mae = float(difference.mean())
            if mae > .10:
                raise ValueError(f"Pinned chart RGB does not replay to within .10 levels (view {view}: {mae:g})")
            new_images.append(path)
            intrinsics.append(target)
            sizes.append(wh)
            diagnostic[str(view)] = {
                "rgb_sha256": receipt["artifacts"][name],
                "size_wh": list(wh), "replay_rgb_mae_255": mae,
                "replay_rgb_maximum_255": int(difference.max()),
                "rectified_K": target.tolist(),
            }
    if len(set(sizes)) != 1:
        raise ValueError("Cannot preserve matching native FoV with variable preprocessor batch shapes")
    scene.update(images=new_images, K=np.asarray(intrinsics), input_wh=list(sizes[0]),
                 image_hashes=receipt["artifacts"], input_mode="native_rectified",
                 native_sfm_receipt_sha256=sha(receipt_path), native_rectification=diagnostic)
    return scene


def centers(extrinsics):
    return (-extrinsics[:, :3, :3].transpose(0, 2, 1)
            @ extrinsics[:, :3, 3:4])[..., 0]


def pose_geometry(extrinsics):
    points = centers(extrinsics)
    baselines = np.linalg.norm(points[:, None] - points[None, :], axis=-1)[np.triu_indices(3, 1)]
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if singular[0] <= 0 or np.min(baselines) <= 0:
        raise ValueError("Camera centers have a degenerate baseline")
    return {
        "pair_order": [[22, 25], [22, 28], [25, 28]],
        "baselines": baselines.tolist(),
        "singular_values": singular.tolist(),
        "second_over_first": float(singular[1] / singular[0]),
    }


def save_npz(path, arrays):
    temp = path.with_suffix(".npz.partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def quantiles(values):
    items = np.asarray(values)
    items = items[np.isfinite(items)]
    if not len(items):
        return None
    return dict(zip(("median", "p95", "max"), map(float, np.quantile(items, [0.5, 0.95, 1]))))


def run_forward(model, scene, scale, torch, da3_api, device):
    extrinsics = scene["extrinsics"].copy()
    extrinsics[:, :3, 3] *= scale
    raw = {}
    convert = model.output_processor

    def record_prediction(output):
        prediction = convert(output)
        raw["depth"] = prediction.depth.astype(np.float32, copy=True)
        raw["extrinsics"] = prediction.extrinsics.copy()
        return prediction

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with patch.object(model, "output_processor", side_effect=record_prediction):
        prediction = model.inference(
            [str(p) for p in scene["images"]], extrinsics=extrinsics, intrinsics=scene["K"],
            align_to_input_ext_scale=True, infer_gs=False, use_ray_pose=False,
            ref_view_strategy=REF_VIEW, process_res=RESOLUTION, process_res_method=PROCESS_METHOD,
        )
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started

    height, width = prediction.depth.shape[1:]
    if (prediction.depth.shape != (3, height, width)
            or prediction.processed_images.shape != (3, height, width, 3)
            or prediction.processed_images.dtype != np.uint8
            or prediction.conf is None or prediction.conf.shape != prediction.depth.shape
            or not np.isfinite(prediction.conf).all() or prediction.gaussians is not None):
        raise ValueError("Unexpected official DA3 depth, confidence, image or Gaussian output")
    np.testing.assert_allclose(prediction.extrinsics, extrinsics[:, :3], atol=1e-6, rtol=0)
    input_width, input_height = scene.get("input_wh", [1200, 1200])
    expected_k = np.diag([width / input_width, height / input_height, 1]) @ scene["K"]
    np.testing.assert_allclose(prediction.intrinsics, expected_k, atol=2e-4, rtol=1e-6)
    if not np.isfinite(raw["extrinsics"]).all():
        raise ValueError("Model predicted nonfinite camera poses")
    _, _, fit_scale, aligned_reference = da3_api.align_poses_umeyama(
        raw["extrinsics"], extrinsics, ransac=False, random_state=42, return_aligned=True)
    if not np.isfinite(fit_scale) or fit_scale <= 0:
        raise ValueError("Invalid official three-frame scale fit")
    valid = np.isfinite(prediction.depth) & (prediction.depth > 0)
    if not valid.reshape(3, -1).any(axis=1).all():
        raise ValueError("A DA3 view is missing positive finite optical-z predictions")
    np.testing.assert_allclose(prediction.depth[valid],
                               raw["depth"][valid] / fit_scale, rtol=2e-5, atol=1e-6)
    center_residual = np.linalg.norm(centers(aligned_reference) - centers(raw["extrinsics"]), axis=1)
    arrays = {
        "views": np.asarray(VIEWS), "depth_z": prediction.depth, "raw_depth": raw["depth"],
        "confidence": prediction.conf, "processed_rgb": prediction.processed_images,
        "K_input": scene["K"], "K_work_256": scene["K_work"], "K_processed": prediction.intrinsics,
        "w2c_input": extrinsics, "w2c_returned": prediction.extrinsics,
        "w2c_predicted_before_scaling": raw["extrinsics"],
        "input_to_processed": prediction.intrinsics @ np.linalg.inv(scene["K"]),
        "work_to_processed": prediction.intrinsics @ np.linalg.inv(scene["K_work"]),
        "scale_multiplier": np.float64(scale), "valid": valid,
    }
    if prediction.sky is not None:
        arrays["sky"] = prediction.sky
    metric_flag = prediction.is_metric
    diagnostics = {
        "forward_and_preprocess_seconds": seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "fit_input_to_model_scale": float(fit_scale),
        "fitted_center_residual_model_units": center_residual.tolist(),
        "input_camera_geometry": pose_geometry(extrinsics),
        "predicted_camera_geometry": pose_geometry(raw["extrinsics"]),
        "depth_valid": valid.reshape(3, -1).sum(axis=1).tolist(),
        "depth_pixels_per_view": height * width,
        "processed_hw": [height, width],
        "returned_model_is_metric_flag": int(metric_flag) if isinstance(metric_flag, (int, np.integer)) else None,
    }
    return arrays, diagnostics


def check_equivariance(primary, doubled):
    np.testing.assert_array_equal(primary["K_processed"], doubled["K_processed"])
    np.testing.assert_array_equal(primary["processed_rgb"], doubled["processed_rgb"])
    shared = primary["valid"] & doubled["valid"]
    if not shared.reshape(3, -1).any(axis=1).all():
        raise ValueError("Scale test has no shared valid pixels in at least one camera")
    d1, d2 = primary["depth_z"], doubled["depth_z"]
    ratio_error = np.full(d1.shape, np.nan, dtype=np.float64)
    ratio_error[shared] = np.abs(d2[shared] / (2 * d1[shared]) - 1)

    # Compare cross-camera projections of the same numerical samples in the two
    # unit systems. Camera 22 is the source; rays are sampled on a fixed grid.
    yy, xx = np.indices(d1.shape[1:])[:, ::8, ::8]
    select = shared[0, yy, xx]
    yy, xx = yy[select], xx[select]
    pixel = np.column_stack((xx, yy, np.ones(len(yy))))
    camera_ray = pixel @ np.linalg.inv(primary["K_processed"][0]).T

    def points_and_projections(result):
        pose = result["w2c_input"]
        source = camera_ray * result["depth_z"][0, yy, xx, None]
        world = (source - pose[0, :3, 3]) @ pose[0, :3, :3]
        projected = []
        for target in (1, 2):
            xyz = world @ pose[target, :3, :3].T + pose[target, :3, 3]
            p = xyz @ result["K_processed"][target].T
            uv = np.full((len(p), 2), np.nan)
            front = p[:, 2] > 0
            uv[front] = p[front, :2] / p[front, 2:]
            projected.append(uv)
        return world, projected

    world1, project1 = points_and_projections(primary)
    world2, project2 = points_and_projections(doubled)
    return {
        "scale_multiplier": 2,
        "shared_valid": shared.reshape(3, -1).sum(axis=1).tolist(),
        "changed_valid_mask": np.count_nonzero(primary["valid"] != doubled["valid"],
                                                axis=(1, 2)).tolist(),
        "relative_depth_abs_error_by_view": [quantiles(x) for x in ratio_error],
        "sampled_22_world_point_half_scaled_delta_m": quantiles(
            np.linalg.norm(world2 / 2 - world1, axis=1)),
        "cross_view_pixel_delta_from_22": {
            str(view): quantiles(np.linalg.norm(uv2 - uv1, axis=1))
            for view, uv1, uv2 in zip(VIEWS[1:], project1, project2)
        },
        "interpretation": "Interface sensitivity to an input unit change; no depth truth used.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "upstream", "model"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--scan", required=True, nargs="+", type=int, choices=(24, 37, 40, 106))
    parser.add_argument("--native-rectified", action="store_true",
                        help="Pair I3 with the frozen MAtCha rectification; write a distinct cache")
    args = parser.parse_args()
    source = verify_path(ROOT, args.source)
    upstream = verify_path(ROOT, args.upstream)
    model_dir = verify_path(ROOT, args.model)
    output = verify_path(ROOT, args.out, strict=False)
    if output == source or source in output.parents or output in source.parents:
        parser.error("Output must use a separate round-four directory")
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != UPSTREAM_SHA or subprocess.check_output(
            ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"],
            text=True).strip():
        raise ValueError("Require a clean pinned DA3 checkout")
    for filename, expected_sha in FILES.items():
        if sha(verify_path(ROOT, model_dir / filename)) != expected_sha:
            raise ValueError(f"DA3 model revision file hash mismatch: {filename}")

    import torch
    from depth_anything_3 import api as da3_api
    if upstream not in Path(da3_api.__file__).resolve().parents:
        raise ValueError("DA3 API import is not from the pinned checkout")
    if not torch.cuda.is_available():
        raise RuntimeError("This DA3 pilot requires a CUDA GPU")
    gpu = torch.device("cuda")
    model = None
    output.mkdir(parents=True, exist_ok=True)
    for scan in dict.fromkeys(args.scan):
        scene = native_rectified_scene(source, scan) if args.native_rectified else load_scene(source, scan)
        identity = dict(scan=scan, views=list(VIEWS), code_sha256=sha(Path(__file__)),
                        input_manifest_sha256=sha(scene["manifest"]),
                        image_sha256=[scene["image_hashes"][f"images/{v:06d}.png"] for v in VIEWS],
                        upstream_sha=UPSTREAM_SHA, model_revision=MODEL_REV, model_files=FILES,
                        preprocessor=PROCESS_METHOD, resolution=RESOLUTION, reference_view=REF_VIEW,
                        align_to_input_ext_scale=True, infer_gs=False)
        if args.native_rectified:
            identity.update(input_mode=scene["input_mode"], input_wh=scene["input_wh"],
                            native_sfm_receipt_sha256=scene["native_sfm_receipt_sha256"],
                            native_rectification=scene["native_rectification"])
        folder = verify_path(output, output / f"scan{scan}", strict=False)
        folder.mkdir(exist_ok=True)
        results = []
        for mode, scale in (("primary", 1), ("scale2", 2)):
            data, record = folder / f"{mode}.npz", folder / f"{mode}.json"
            if record.exists():
                receipt = read_json(record)
                if (receipt["identity"] != identity or receipt["scale_multiplier"] != scale
                        or receipt["npz_sha256"] != sha(data)):
                    raise ValueError(f"Cached DA3 output does not match this run: {record}")
                with np.load(data, allow_pickle=False) as arrays:
                    result = {key: arrays[key] for key in arrays.files}
            else:
                if model is None:
                    model = da3_api.DepthAnything3.from_pretrained(
                        str(model_dir), local_files_only=True, strict=True).to(gpu).eval()
                print(f"scan{scan}: starting {mode}", flush=True)
                result, diagnostics = run_forward(model, scene, scale, torch, da3_api, gpu)
                save_npz(data, result)
                receipt = dict(identity=identity, scale_multiplier=scale, npz_sha256=sha(data),
                               torch_version=torch.__version__, device=torch.cuda.get_device_name(gpu),
                               diagnostics=diagnostics)
                write_json(record, receipt)
            results.append(result)
        metrics = check_equivariance(*results)
        write_json(folder / "scale_check.json", dict(identity=identity, metrics=metrics))
        print(f"scan{scan}: scale check {metrics}", flush=True)


if __name__ == "__main__":
    main()

