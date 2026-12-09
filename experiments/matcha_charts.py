"""Inject frozen metric depth into official chart rays for a shared 2DGS backend."""
import argparse
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np

from e1.io import load_npz, read_json, sha, write_json


def replace_depth(pts, depths, scale, metric_depth, calibration, c2w):
    """Native and replacement points share the original ray, including native crop/resize."""
    pose = np.array(calibration["world_to_camera_m"], dtype=float)
    if not np.allclose(np.linalg.inv(c2w), pose, rtol=1.e-5, atol=2.e-5):
        raise ValueError("Calibrated dataset and official world coordinates disagree")
    if metric_depth.shape != (256, 256) or not np.isfinite(metric_depth).all() or (metric_depth <= 0).any():
        raise ValueError("Expected positive finite 256x256 metric optical-axis depth")
    metric_pts = pts.astype(float) / scale
    cam = metric_pts @ pose[:3, :3].T + pose[:3, 3]
    z = cam[..., 2]
    if not np.allclose(z, depths / scale, rtol=2.e-4, atol=3.e-5):
        raise ValueError("Official chart scale, chart order or camera differs from stored depths")
    uvw = cam @ np.array(calibration["K_depth"]).T
    positive = z > 1.e-6
    uv = uvw[..., :2] / np.where(positive, z, 1.)[..., None]
    pix = np.floor(uv + .5).astype(np.int64)
    valid = positive & (pix >= 0).all(axis=-1) & (pix < 256).all(axis=-1)
    if not valid.any():
        raise ValueError("Official chart has no rays inside the predicted depth crop")
    requested = metric_depth[pix[..., 1][valid], pix[..., 0][valid]]
    cam_new = cam[valid] * (requested / z[valid])[:, None]
    new_pts = pts.copy()
    new_depths = depths.copy()
    new_pts[valid] = ((cam_new - pose[:3, 3]) @ pose[:3, :3]) * scale
    new_depths[valid] = requested * scale
    restored = new_pts[valid].astype(float) / scale @ pose[:3, :3].T + pose[:3, 3]
    err_mm = 1000. * np.abs(restored[:, 2] - requested)
    reproj = restored @ np.array(calibration["K_depth"]).T
    error_px = np.linalg.norm(reproj[:, :2] / reproj[:, 2:3] - uv[valid], axis=-1)
    if np.max(err_mm) > .05 or np.max(error_px) > .01:
        raise ValueError("Replacement points do not round-trip to requested depth and original rays")
    return new_pts, new_depths, dict(accepted=int(valid.sum()), total=int(valid.size),
                                     max_roundtrip_mm=float(err_mm.max()), max_pixel_drift=float(error_px.max()))


def adapt(data_path, native_scene, fields, output):
    native_scene, output = Path(native_scene), Path(output)
    manifest = read_json(Path(data_path) / "input.json")
    cameras = read_json(native_scene / "cameras.json")
    by_name = {row["filename"]: row for row in manifest["views"]}
    names = [Path(p).name for p in cameras["filepaths"]]
    if len(names) != 3 or set(names) != set(by_name):
        raise ValueError("Official cameras do not match the three frozen source images")
    inputs = {"charts": sha(native_scene / "charts_data.npz"), "cameras": sha(native_scene / "cameras.json"),
              "data": sha(Path(data_path) / "input.json"), "adapter": sha(__file__),
              "proposals": {str(view): [sha(path), key] for view, (path, key) in fields.items()}}
    if not fields or set(fields) - {r["view"] for r in manifest["views"]}:
        raise ValueError("Supply at least one depth map from the calibrated views")
    if output.exists():
        note = read_json(output / "adapter.json")
        if note["inputs"] != inputs or note["chart_sha256"] != sha(output / "charts_data.npz"):
            raise ValueError("Existing chart output or its frozen inputs differ")
        return note
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    arrays = load_npz(native_scene / "charts_data.npz")
    scale = np.asarray(arrays["scale_factor"]).item()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid native chart scale")
    stats = {}
    for i, name in enumerate(names):
        row = by_name[name]
        view = row["view"]
        if view not in fields:
            continue
        file, key = fields[view]
        with np.load(file, allow_pickle=False) as data:
            if "view_ids" in data and int(data["view_ids"][0]) != view:
                raise ValueError("Requested chart view differs from the frozen prediction reference")
            if "K" in data and not np.allclose(data["K"],row["K_depth"],atol=1.e-5):
                raise ValueError("Frozen prediction intrinsics differ from the native input crop")
            new_pts, new_depths, stats[str(view)] = replace_depth(
                arrays["pts"][i], arrays["depths"][i], scale, data[key], row,
                np.array(cameras["cams2world"][i]))
        arrays["pts"][i] = new_pts
        arrays["depths"][i] = new_depths
    np.savez(stage / "charts_data.npz", **arrays)
    # The 2DGS loader may construct sparse/0/points3D.ply on its first run.
    shutil.copytree(native_scene / "sparse", stage / "sparse")
    for name in ("images", "pointmaps", "cameras.json", "points.ply"):
        src = (native_scene / name).resolve(strict=True)
        (stage / name).symlink_to(src, target_is_directory=src.is_dir())
    note = dict(inputs=inputs, chart_sha256=sha(stage / "charts_data.npz"), per_view=stats,
                mode="change provided chart depths and vertices; keep native priors and confidence",
                sampler="nearest integer centre in the frozen 256x256 metric depth map")
    write_json(stage / "adapter.json", note)
    stage.rename(output)
    return note


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--native-scene", required=True, type=Path)
    p.add_argument("--depth", nargs=3, metavar=("VIEW", "NPZ", "FIELD"), action="append", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    fields = {int(view): (Path(file), key) for view, file, key in a.depth}
    if len(fields) != len(a.depth):
        p.error("duplicate depth view")
    result = adapt(a.input, a.native_scene, fields, a.out)
    print("Metric depth round trips", result["per_view"], flush=True)


if __name__ == "__main__":
    main()
