"""Two-camera metric chart transfer. Every accepted vertex must map back to its sampled DTU pixel."""
from pathlib import Path
import numpy as np

from e1.io import read_json, sha
from .matcha_stage import OFFICIAL_SHA


MICROMETRES = 2.


def load_camera_proof(path, native_scene, input_dir):
    path, native_scene, input_dir = Path(path), Path(native_scene), Path(input_dir)
    note = read_json(path)
    expected = {"official": OFFICIAL_SHA, "chart": sha(native_scene/"charts_data.npz"),
                "json_camera": sha(native_scene/"cameras.json"), "input": sha(input_dir/"input.json"),
                "colmap_images": sha(native_scene/"sparse/0/images.bin"), "passed": True,
                "protocol": "native-chart-pose-replay-v2"}
    if any(note.get(k) != v for k,v in expected.items()) or set(note["views"]) != {"22","25","28"}:
        raise ValueError(f"Original chart pose replay failed or its inputs changed: {path}")
    for row in note["views"].values():
        for key in ("p3d_gpu_saved","p3d_matrix_saved"):
            if not 0 <= row[key]["maximum_um"] <= MICROMETRES:
                raise ValueError(f"Invalid original chart depth replay: {key}")
    return note


def in_frame(points, pose):
    return points @ pose[:3,:3].T + pose[:3,3]


def compare_depths(points, depths, native_pose):
    err = np.abs(points @ native_pose[2,:3] + native_pose[2,3] - depths)
    if not np.isfinite(err).all() or err.max()*1e6 > MICROMETRES:
        raise ValueError(f"Metric chart depth differs from its certified native camera by {np.max(err)*1e6:g} um")
    return float(err.max()*1e6)


def project(cam, intrinsic):
    h = cam @ intrinsic.T
    return h[...,:2] / np.where(np.abs(h[...,2:3])>1e-10,h[...,2:3],np.nan)


def transfer(pts, depths, scale, metric_depth, calibration, c2w, native_row):
    data_pose = np.asarray(calibration["world_to_camera_m"])
    original = np.asarray(native_row["mast3r_json_w2c_m"])
    chart_pose = np.asarray(native_row["p3d_w2c_m"])
    if not (np.allclose(np.linalg.inv(c2w),original,rtol=1e-8,atol=1e-8)
            and np.allclose(original,data_pose,rtol=1e-5,atol=2e-5)
            and np.allclose(data_pose,native_row["dataset_w2c_m"],rtol=1e-8,atol=1e-8)):
        raise ValueError("Wrong chart, dataset camera, or metric world frame")
    if metric_depth.shape != (256,256) or not np.isfinite(metric_depth).all() or metric_depth.min() <= 0:
        raise ValueError("Expected positive, finite, 256-square DTU optical-axis depths")
    if tuple(native_row["shape"]) != depths.shape or pts.shape != depths.shape+(3,) or not scale>0:
        raise ValueError("Chart geometry dimensions or scale differ")
    points = pts.reshape(-1,3).astype(np.float64)/scale
    native_err=compare_depths(points,depths.ravel().astype(np.float64)/scale,chart_pose)
    center = np.linalg.inv(chart_pose)[:3,3]
    center_cal = in_frame(center,data_pose)
    rays = points-center
    cal_points = in_frame(points,data_pose)
    directions_z = rays @ data_pose[2,:3]
    intrinsic = np.asarray(calibration["K_depth"])
    uv = project(cal_points,intrinsic)
    def nearest(u):
        return np.floor(np.nan_to_num(np.clip(u,-1e8,1e8),nan=-1.)+.5).astype(np.int64)
    pixels = nearest(uv)
    valid = (cal_points[:,2]>0)&(directions_z>1e-8)&(pixels>=0).all(1)&(pixels<256).all(1)
    if not valid.any():
        raise ValueError("No overlaid positive rays in the calibrated crop")
    # Solve on each actual native world ray for the optical depth of its reprojected calibrated pixel.
    # A shifted camera centre can move the lookup to a neighbouring pixel across a depth discontinuity.
    active = np.flatnonzero(valid)
    changed = np.zeros(len(points),dtype=bool)
    new_pts = pts.copy().reshape(-1,3)
    new_depths = depths.copy().ravel()
    max_depth_um = max_drift_px = max_native_px = 0.
    native_k = np.asarray(native_row["p3d_ndc_K"])
    native_fpx = np.abs(np.diag(native_k)[:2])*(min(depths.shape)-1)/2.
    for _ in range(6):
        if not len(active):
            break
        pd = pixels[active]
        target = metric_depth[pd[:,1],pd[:,0]]
        factor = (target-center_cal[2])/directions_z[active]
        trial = ((center+rays[active]*factor[:,None])*scale).astype(pts.dtype)
        world = trial.astype(np.float64)/scale
        after = in_frame(world,data_pose)
        trial_uv = project(after,intrinsic)
        trial_pixel = nearest(trial_uv)
        inside = (trial_pixel>=0).all(1)&(trial_pixel<256).all(1)&(factor>0)
        accepted = inside & (trial_pixel==pd).all(1)
        take = active[accepted]
        if len(take):
            new_pts[take] = trial[accepted]
            native_z = in_frame(world[accepted],chart_pose)[:,2]
            if np.min(native_z)<=0:
                raise ValueError("Replacement lies behind the native chart camera")
            new_depths[take] = native_z*scale
            changed[take] = True
            max_depth_um = max(max_depth_um,float(np.max(np.abs(after[accepted,2]-target[accepted]))*1e6))
            before_native = in_frame(points[take],chart_pose)
            after_native = in_frame(world[accepted],chart_pose)
            norm=lambda v:v[:,:2]/v[:,2:3]
            native_drift = (norm(before_native)-norm(after_native))*native_fpx
            max_native_px = max(max_native_px,float(np.linalg.norm(native_drift,axis=1).max()))
            max_drift_px = max(max_drift_px,float(np.linalg.norm(trial_uv[accepted]-uv[take],axis=1).max()))
        pixels[active] = trial_pixel
        active=active[inside & ~accepted]
    if not changed.any() or max_depth_um>MICROMETRES or max_native_px>.01:
        raise ValueError(f"Chart round-trip failed: {max_depth_um:g} um, {max_native_px:g} native pixels")
    frozen_err=compare_depths(new_pts.astype(np.float64)/scale,new_depths.astype(np.float64)/scale,chart_pose)
    stats=dict(accepted=int(changed.sum()),total=len(points),initial_inside=int(valid.sum()),
               unresolved_or_exiting=int(valid.sum()-changed.sum()),max_roundtrip_mm=max_depth_um/1000.,
               max_native_ray_drift_px=max_native_px,max_calibrated_lookup_drift_px=max_drift_px,
               max_native_depth_replay_um=native_err,max_export_native_depth_replay_um=frozen_err)
    return new_pts.reshape(pts.shape),new_depths.reshape(depths.shape),changed.reshape(depths.shape),stats
