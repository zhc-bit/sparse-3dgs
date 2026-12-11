"""R5-A3, the exact C5 loss on the sealed A2 tracks' full measured observations."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import r4_c5_prefix as exact


ROOT = Path("/UNICOMFS/sysu_xdliang_5/VRLab")
GROUPS = ("active_near", "protected")
PAIR_KEYS = (
    "parent_checkpoint_sha256", "parent_protocol_sha256", "trainer_sha256",
    "patched_trainer_sha256", "official_sha", "prefix_build_receipt_sha256",
    "prefix_library_sha256", "evidence_sha256", "r3_inputs_sha256", "policy",
)


@dataclass(frozen=True)
class Ray:
    track: str
    src_camera: int
    row: int
    group: str
    camera: int
    observed: tuple
    xy: tuple
    lower: float
    upper: float
    seed: bool


def measure_identity(scene_sha, observations):
    """Exact measured observations in fixed camera order; no world-space bin."""
    matrix = np.asarray([observations[c] for c in exact.VIEWS], dtype="<f8").copy()
    if matrix.shape != (3, 2) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite triplet of sealed measured pixels")
    matrix[matrix == 0] = 0
    return hashlib.sha256(scene_sha.encode("ascii") + matrix.tobytes()).hexdigest()


def recover_native(cam, arrays, observations, ks, poses):
    """Evaluate the complete triplet on its recorded target view's native ray."""
    n = len(observations)
    reasons = np.full(n, "", dtype="<U32")
    pixels = np.full((n, 2), -1, dtype=np.int64)
    lower, upper = np.full(n, np.nan), np.full(n, np.nan)
    if not n:
        return pixels, lower, upper, reasons
    w, h = cam.image_width, cam.image_height
    if list(arrays["native_render_wh"]) != [w, h]:
        raise ValueError("Mapped raster dimensions differ from the native camera")
    uv = np.rint(observations[:, exact.VIEWS.index(exact.base.key(cam))]).astype(np.int64)
    inside = ((uv >= 0) & (uv < 256)).all(axis=1)
    reasons[~inside] = "outside_working_crop"
    ids = np.flatnonzero(inside)
    x, y = uv[ids].T
    xy = arrays["raster_xy"][y, x]
    if xy.dtype.kind not in "iu":
        raise ValueError("Native ray mapping is required to have integer raster indices")
    mapped = arrays["mapped_valid"][y, x] & ((xy >= 0) & (xy < [w, h])).all(axis=1)
    reasons[ids[~mapped]] = "unmapped_native_pixel"
    ids, xy = ids[mapped], xy[mapped]
    pixels[ids] = xy
    pose = cam.world_view_transform.detach().cpu().numpy().T.astype(float)
    rotation = pose[:3, :3]
    origin = np.linalg.solve(rotation, -pose[:3, 3])
    native = np.column_stack(((xy[:, 0] - (w - 1) * .5) / float(cam.focal_x),
                              (xy[:, 1] - (h - 1) * .5) / float(cam.focal_y), np.ones(len(ids))))
    world = np.linalg.solve(rotation, native.T).T
    x, y = uv[ids].T
    archived = arrays["raster_rays"][y, x]
    if (not np.allclose(archived[:, :3], origin[None], atol=5e-6, rtol=0)
            or not np.allclose(archived[:, 3:], world, atol=5e-6, rtol=0)):
        raise ValueError("Recovered rays do not reproduce the archived native ray field")
    lo, hi, supported = exact.base.rays_to_intervals(origin, world, observations[ids], ks, poses)
    reasons[ids[~supported]] = "no_finite_measured_interval"
    too_narrow = supported & ((hi - lo) < exact.POLICY["min_interval_m"])
    reasons[ids[too_narrow]] = "narrow_native_interval"
    lower[ids], upper[ids] = lo, hi
    return pixels, lower, upper, reasons


def assign_native_pixels(seeds, recovered):
    """Keep A2 target pixels fixed. Merge only compatible additional constraints."""
    slots = {(r.camera, r.xy): (r, [r.track]) for r in seeds}
    if len(slots) != len(seeds):
        raise ValueError("A2 contains multiple selected intervals for a native pixel")
    dropped, candidates = {}, defaultdict(list)
    for ray in recovered:
        candidates[(ray.camera, ray.xy)].append(ray)
    for key, rays in candidates.items():
        if key in slots:
            seed, provenance = slots[key]
            for ray in rays:
                if ray.lower <= seed.lower + 1.e-10 and ray.upper >= seed.upper - 1.e-10:
                    provenance.append(ray.track)
                else:
                    dropped[(ray.track, ray.camera)] = "would_change_frozen_a2_interval"
            continue
        lo = max(ray.lower for ray in rays)
        hi = min(ray.upper for ray in rays)
        if hi - lo < exact.POLICY["min_interval_m"]:
            for ray in rays:
                dropped[(ray.track, ray.camera)] = "colliding_measured_intervals"
            continue
        representative = next((ray for ray in rays if ray.group == "active_near"), rays[0])
        slots[key] = (replace(representative, lower=lo, upper=hi), [r.track for r in rays])
    return slots, dropped


class AllViews(exact.PrefixRun):
    def __init__(self, *args, reference, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference = reference.resolve(strict=True)
        if ROOT not in self.reference.parents:
            raise ValueError("A2 reference must be in the permitted experiment root")
        self.reference_result_path = self.reference / "events-result.json"
        self.reference_protocol_path = self.reference / "protocol.json"
        complete = self.stage.read(self.reference / "complete.json")
        fixed = self.stage.verified(self.reference / "fixed-input-events.npz",
                                    complete["fixed_events_sha256"])
        self.reference_result = self.stage.read(self.stage.verified(
            self.reference_result_path, complete["results_sha256"]))
        self.reference_protocol = self.stage.read(self.reference_protocol_path)
        if (self.reference_protocol["arm"] != "prefix"
                or int(self.reference_protocol["scan"]) != self.scan
                or self.reference_result["n_render_iterations"] != 500
                or self.reference_result["n_optimizer_steps"] != 499):
            raise ValueError("A3 needs a completed A2 exact-prefix reference for the same scene")
        self.reference_fixed_sha = complete["fixed_events_sha256"]
        with np.load(fixed, allow_pickle=False) as data:
            self.frozen = {k: data[k] for k in data.files}
        self.side_ids = {}
        receipt = self.stage.read(self.ev_dir / "evidence.json")
        for cid in exact.VIEWS:
            view = receipt["views"][str(cid)]
            p = self.stage.verified(self.ev_dir / view["file"], view["sha256"])
            with np.load(p, allow_pickle=False) as data:
                ids = tuple(map(int, data["side_ids"]))
                rows = data["anchor_row_id"]
            if set(ids) != set(exact.VIEWS) - {cid} or not np.array_equal(
                    rows, np.arange(len(self.data[cid]["anchor_uv"]))):
                raise ValueError("The sealed camera ordering or row identity did not replay")
            self.side_ids[cid] = ids

    def frozen_tracks(self, cameras):
        seeds, tracks = [], {}
        for cam in sorted(cameras, key=exact.base.key):
            cid = exact.base.key(cam)
            data = self.data[cid]
            allowed, xy, lo, hi = exact.guarded_rays(cam, data)
            index = {int(row): i for i, row in enumerate(allowed)}
            for group in GROUPS:
                name = f"{cid}_{group}_"
                rows = self.frozen[name + "rows"]
                positions = [index[int(row)] for row in rows]
                if not all(np.array_equal(self.frozen[name + k], reality[positions])
                           for k, reality in (("xy", xy), ("lower", lo), ("upper", hi))):
                    raise ValueError(f"Frozen A2 row footprints cannot be reconstructed: {name}")
                for row, pos in zip(rows, positions):
                    row = int(row)
                    obs = {cid: data["anchor_uv"][row]}
                    obs.update(zip(self.side_ids[cid], data["anchor_side_uv"][row]))
                    ident = measure_identity(self.r3sha, obs)
                    ray = Ray(ident, cid, row, group, cid,
                              tuple(map(float, obs[cid])), tuple(map(int, xy[pos])),
                              float(lo[pos]), float(hi[pos]), True)
                    if ident not in tracks:
                        tracks[ident] = {"obs": np.asarray([obs[c] for c in exact.VIEWS], dtype=float),
                                         "seeds": []}
                    tracks[ident]["seeds"].append(ray)
                    seeds.append(ray)
        return seeds, tracks

    def all_side_rays(self, cameras, tracks):
        ks = np.asarray([self.data[c]["K"] for c in exact.VIEWS])
        poses = np.asarray([self.data[c]["w2c"] for c in exact.VIEWS])
        recovered, rejected = [], {}
        for cam in sorted(cameras, key=exact.base.key):
            cid = exact.base.key(cam)
            entries = [(key, track) for key, track in tracks.items()
                       if not any(ray.camera == cid for ray in track["seeds"])]
            observations = np.asarray([track["obs"] for _, track in entries], dtype=float)
            pix, lo, hi, reasons = recover_native(cam, self.data[cid], observations, ks, poses)
            for i, (key, track) in enumerate(entries):
                if reasons[i]:
                    rejected[(key, cid)] = str(reasons[i])
                    continue
                ray = next((r for r in track["seeds"] if r.group == "active_near"), track["seeds"][0])
                coordinate = tuple(observations[i, exact.VIEWS.index(cid)].tolist())
                recovered.append(Ray(key, ray.src_camera, ray.row, ray.group, cid, coordinate,
                                     tuple(map(int, pix[i])), float(lo[i]), float(hi[i]), False))
        return recovered, rejected

    def prepare(self, cameras, render, gaussians, pipe, bg):
        import torch

        current = self.stage.read(self.out / "protocol.json")
        mismatch = [key for key in PAIR_KEYS if current[key] != self.reference_protocol[key]]
        if mismatch or sorted(map(exact.base.key, cameras)) != list(exact.VIEWS):
            raise ValueError(f"R5-A3 replay differs from A2: {mismatch}")
        self.cameras, self.gaussians, self.pipe, self.bg = cameras, gaussians, pipe, bg
        seeds, tracks = self.frozen_tracks(cameras)
        recovered, rejected = self.all_side_rays(cameras, tracks)
        pixels, colliding = assign_native_pixels(seeds, recovered)
        rejected.update(colliding)
        records, self.a2_slots, self.before = {}, {}, {}
        self.ray_tracks = {}
        self.camera_arrays = {}
        for cam in sorted(cameras, key=exact.base.key):
            cid = exact.base.key(cam)
            items = [item for (camera, _), item in pixels.items() if camera == cid]
            bounds_xy = np.asarray([ray.xy for ray, _ in items], dtype=int).reshape(-1, 2)
            self.cached[cid] = exact.bounds_map(
                range(len(items)), bounds_xy,
                [ray.lower for ray, _ in items], [ray.upper for ray, _ in items],
                cam.image_width, cam.image_height,
            ) if items else None
            with torch.no_grad():
                pkg = self.raw_render(cam, gaussians, pipe, bg, prefix_bounds=self.cached[cid],
                                      prefix_half_width=0.) if items else None
            for group in GROUPS:
                label, stem = f"{cid}/{group}", f"{cid}_{group}_"
                chosen = [(ray, sorted(set(track_list))) for ray, track_list in items
                          if ray.group == group]
                xy = np.asarray([ray.xy for ray, _ in chosen], dtype=int).reshape(-1, 2)
                lower = np.asarray([ray.lower for ray, _ in chosen])
                upper = np.asarray([ray.upper for ray, _ in chosen])
                near, far, alpha = exact.masses(pkg, xy) if len(xy) else (np.empty(0),) * 3
                baseline_idx = np.flatnonzero([ray.seed for ray, _ in chosen])
                self.a2_slots[label] = baseline_idx
                names = ("parent_lower_mass", "parent_upper_mass", "parent_alpha")
                if any(not np.allclose(values[baseline_idx], self.frozen[stem + k],
                                       rtol=0, atol=3.e-6) for k, values in zip(names, (near, far, alpha))):
                    raise ValueError(f"Frozen A2 parent masses do not replay: {label}")
                floor = np.maximum(exact.POLICY["target_band"],
                                   far - near - exact.POLICY["allowed_band_drop"])
                floor[baseline_idx] = self.frozen[stem + "band_floor"]
                self.layouts[label] = dict(xy=xy, lower=lower, upper=upper, floor=floor)
                self.before[label] = exact.summary(near, far, alpha)
                self.ray_tracks[label] = [track_list for _, track_list in chosen]
                fields = dict(rows=np.asarray([ray.row for ray, _ in chosen], dtype=np.int64),
                              xy=xy, lower=lower, upper=upper, parent_lower_mass=near,
                              parent_upper_mass=far, parent_alpha=alpha, band_floor=floor,
                              track_id=np.asarray([ray.track for ray, _ in chosen], dtype="<U64"),
                              source_camera=np.asarray([ray.src_camera for ray, _ in chosen], dtype=np.int64),
                              is_original_a2=np.asarray([ray.seed for ray, _ in chosen], dtype=bool))
                records.update({stem + key: value for key, value in fields.items()})
        self.any_active = any(r.group == "active_near" for r in seeds)
        self.applied = self.any_active
        self.stage.npz_atomic(self.out / "fixed-input-events.npz", **records)
        included = {(t, c) for (c, _), (_, ids) in pixels.items() for t in ids}
        if included & set(rejected) or len(included) + len(rejected) != len(tracks) * len(exact.VIEWS):
            raise ValueError("Expanded observation accounting differs from the fixed tracks")
        audit = {
            "scan": self.scan,
            "identity": "SHA-256 of sealed input manifest digest and the full float64 measured pixel triplet",
            "reference_run": str(self.reference),
            "reference_fixed_events_sha256": self.reference_fixed_sha,
            "reference_results_sha256": self.stage.sha(self.reference_result_path),
            "reference_protocol_sha256": self.stage.sha(self.reference_protocol_path),
            "implementation_sha256": self.stage.sha(Path(__file__)),
            "n_a2_seed_rays": len(seeds),
            "n_a2_measured_tracks": len(tracks),
            "n_retained_measured_observations": len(included),
            "n_restored_measured_observations": len(included) - len({(r.track, r.camera) for r in seeds}),
            "n_training_raster_slots": len(pixels),
            "n_rejected_measured_observations": len(rejected),
            "tracks": {
                key: {
                    "a2_sources": [[r.src_camera, r.row, r.group] for r in track["seeds"]],
                    "observed_pixels": track["obs"].tolist(),
                    "retained_views": [cid for cid in exact.VIEWS if (key, cid) in included],
                    "rejected_views": {str(cid): rejected[(key, cid)] for cid in exact.VIEWS
                                       if (key, cid) in rejected},
                } for key, track in tracks.items()
            },
            "slot_track_ids": self.ray_tracks,
        }
        self.stage.put(self.out / "all-views-audit.json", audit)
        self.stage.put(self.out / "initial-events.json", dict(selected=self.before,
                       a2_fixed_selected=self.reference_result["before"]))
        current.update(arm="a3_all_views",
                       a2_fixed_events_sha256=self.reference_fixed_sha,
                       observation_audit_sha256=self.stage.sha(self.out / "all-views-audit.json"))
        self.stage.put(self.out / "protocol.json", current)

    def finish(self):
        if self.schedule != self.reference_result["render_schedule"]:
            raise ValueError("A3 and A2 camera order or optimization budget differ")
        super().finish()
        result_path = self.out / "events-result.json"
        result = self.stage.read(result_path)
        after = {}
        with np.load(self.out / "final-input-events.npz", allow_pickle=False) as archive:
            for label, selected in self.a2_slots.items():
                prefix = label.replace("/", "_") + "_"
                after[label] = exact.summary(*(archive[prefix + k][selected]
                                              for k in ("lower_mass", "upper_mass", "alpha")))
        result.update(arm="a3_all_views", a2_fixed_before=self.reference_result["before"], a2_fixed_after=after)
        self.stage.put(result_path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--reference-run", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    if any(s == "--arm" or s.startswith("--arm=") for s in remaining):
        parser.error("This entry point runs only the R5-A3 all-views matched arm")

    def construct(*a, **k):
        return AllViews(*a, **k, reference=args.reference_run)

    with patch.object(exact, "PrefixRun", construct), patch.object(
            sys, "argv", [sys.argv[0], *remaining, "--arm", "prefix"]):
        exact.main()


if __name__ == "__main__":
    main()
