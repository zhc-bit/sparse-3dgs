"""Check DA3 and the frozen Gaussian surface against the same input tracks."""

import argparse
from pathlib import Path

import numpy as np

from .r4_da3_pilot import ROOT, VIEWS, quantiles, read_json, sha, verify_path, write_json


def project(points, matrix):
    pixel = points @ matrix.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return pixel[:, :2] / pixel[:, 2:]


def bilinear(depth, valid, uv):
    h, w = depth.shape
    inside = ((uv >= 0) & (uv < [w - 1, h - 1])).all(axis=1)
    out = np.full(len(uv), np.nan)
    indices = np.flatnonzero(inside)
    x, y = np.floor(uv[indices]).astype(int).T
    dx, dy = (uv[indices] - np.column_stack((x, y))).T
    good = valid[y, x] & valid[y, x + 1] & valid[y + 1, x] & valid[y + 1, x + 1]
    values = ((1-dy) * ((1-dx) * depth[y, x] + dx * depth[y, x+1])
              + dy * ((1-dx) * depth[y+1, x] + dx * depth[y+1, x+1]))
    out[indices[good]] = values[good]
    return out


def deviation(actual, estimate, mask):
    delta = (estimate - actual)[mask] * 1000
    return {
        "count": len(delta),
        "signed_mm": quantiles(delta),
        "absolute_mm": quantiles(np.abs(delta)),
        "abs_at_most_5_mm": int(np.count_nonzero(np.abs(delta) <= 5)),
        "abs_at_most_20_mm": int(np.count_nonzero(np.abs(delta) <= 20)),
    }


def measure(model, source):
    observed = {}
    for i, (cid, track) in enumerate(zip(VIEWS, source)):
        np.testing.assert_allclose(track["K"], model["K_work_256"][i], rtol=0, atol=1e-4)
        np.testing.assert_allclose(track["w2c"], model["w2c_input"][i], rtol=0, atol=1e-6)
        uv, measured_z = track["anchor_uv"], track["anchor_z_m"]
        homog = np.column_stack((uv, np.ones(len(uv))))
        processed_uv = project(homog, model["work_to_processed"][i])
        da3_z = bilinear(model["depth_z"][i], model["valid"][i], processed_uv)
        gaussian = track["median_m"]
        gaussian_z = bilinear(gaussian, np.isfinite(gaussian) & (gaussian > 0)
                              & (track["alpha"] >= .5) & track["mapped_valid"], uv)
        da3_valid = np.isfinite(da3_z)
        gaussian_valid = np.isfinite(gaussian_z)
        measured_valid = np.isfinite(measured_z) & (measured_z > 0)
        common = da3_valid & gaussian_valid & measured_valid
        results = {
            "anchor_count": len(uv),
            "both_sides_count": int(np.count_nonzero(track["anchor_sides"].all(axis=1))),
            "DA3_available": deviation(measured_z, da3_z, measured_valid & da3_valid),
            "Gaussian_available": deviation(measured_z, gaussian_z, measured_valid & gaussian_valid),
            "DA3_common": deviation(measured_z, da3_z, common),
            "Gaussian_common": deviation(measured_z, gaussian_z, common),
        }

        pose = track["w2c"]
        rays = homog @ np.linalg.inv(track["K"]).T
        projected = {}
        for column, side in enumerate(track["side_ids"]):
            target = source[VIEWS.index(side)]
            target_pose = target["w2c"]
            matched = track["anchor_sides"][:, column] & common
            side_uv = track["anchor_side_uv"][:, column]
            diagnostics = {}
            for name, dep in dict(track=measured_z, DA3=da3_z, Gaussian=gaussian_z).items():
                points = (rays * dep[:, None] - pose[:3, 3]) @ pose[:3, :3]
                cam_xyz = points @ target_pose[:3, :3].T + target_pose[:3, 3]
                front = matched & (cam_xyz[:, 2] > 0)
                target_uv = project(cam_xyz[front], target["K"])
                diagnostics[name] = {
                    "front": int(np.count_nonzero(front)),
                    "reprojection_abs_px": quantiles(np.linalg.norm(target_uv-side_uv[front], axis=1)),
                }
            projected[str(side)] = {"common_matched": int(np.count_nonzero(matched)), **diagnostics}
        results["reprojection_to_measured_side_uv"] = projected
        observed[str(cid)] = results
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pilot"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--scan", required=True, nargs="+", type=int, choices=(24, 37, 40, 106))
    args = parser.parse_args()
    source = verify_path(ROOT, args.source)
    pilot = verify_path(ROOT, args.pilot)
    if pilot == source or source in pilot.parents or pilot in source.parents:
        parser.error("Use a separate round-four output tree")

    for scan in dict.fromkeys(args.scan):
        obs = source / "inputs" / f"scan{scan}"
        tracks = verify_path(source, obs / "inputs.json")
        panels = verify_path(pilot, pilot / f"scan{scan}")
        track_spec = read_json(tracks)
        receipt = read_json(verify_path(panels, panels / "primary.json"))
        primary = verify_path(panels, panels / "primary.npz")
        site_input = verify_path(source, source / "e2" / f"scan{scan}" / "input/input.json")
        if (receipt["npz_sha256"] != sha(primary)
                or receipt["identity"]["input_manifest_sha256"] != sha(site_input)
                or track_spec["identity"]["input_sha256"] != sha(site_input)
                or int(track_spec["scan"]) != scan or receipt["identity"]["scan"] != scan):
            raise ValueError(f"Archives are not from the same scene and camera manifest: {scan}")

        keys = ("anchor_uv", "anchor_z_m", "anchor_sides", "anchor_side_uv", "side_ids",
                "K", "w2c", "median_m", "alpha", "mapped_valid")
        cameras = []
        for cid in VIEWS:
            info = track_spec["views"][str(cid)]
            f = verify_path(obs, obs / info["file"])
            if sha(f) != info["sha256"]:
                raise ValueError(f"Changed round-three view: {f}")
            with np.load(f, allow_pickle=False) as frame:
                cameras.append({key: frame[key] for key in keys})
        with np.load(primary, allow_pickle=False) as frame:
            if tuple(frame["views"]) != VIEWS:
                raise ValueError("DA3 camera order differs from the fixed scene")
            per_camera = measure(frame, cameras)
        write_json(panels / "anchor_check.json", {
            "input_track_sha256": sha(tracks), "DA3_sha256": sha(primary), "scan": scan,
            "camera_results": per_camera,
            "evidence": "Input-image triangulation only. Each reference-view population is"
                        " distinct for diagnostics; repeated tracks are not independent observations.",
        })
        print(f"scan{scan}: three-view track diagnostics complete", flush=True)


if __name__ == "__main__":
    main()

