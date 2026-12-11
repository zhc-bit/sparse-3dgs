"""A3 track-balanced diagnostic with sealed rays and the same total loss mass."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

from . import r5_a3_all_views as a3


exact = a3.exact
FLOAT_KEYS = ("parent_lower_mass", "parent_upper_mass", "parent_alpha", "band_floor")


def track_weights(slot_track_ids, camera_schedule, *, track_roles=None, normalization="scene"):
    """Balance track/view loss mass over the first 499 optimizer updates.

    Each of its retained views gets an equal share, corrected for camera visits.
    A native slot sums contributions from every compatible track assigned to it.
    The reference total is one unit per nonempty camera/group on each optimizer
    update, as in the inherited unweighted per-camera means.
    """
    if len(camera_schedule) != 500:
        raise ValueError("Expected the sealed 500-render schedule")
    visits = Counter(map(int, camera_schedule[:-1]))
    if set(visits) != set(exact.VIEWS):
        raise ValueError("Every measured input must appear in the optimizer schedule")
    if set(slot_track_ids) != {f"{c}/{g}" for c in exact.VIEWS for g in a3.GROUPS}:
        raise ValueError("Missing or unexpected camera/group in sealed slots")
    count_by_track, seen = Counter(), set()
    old_mass = Counter()
    for label, slots in slot_track_ids.items():
        camera, group = label.split("/")
        c = int(camera)
        if slots:
            old_mass[group] += visits[c]
        for sources in slots:
            if not sources:
                raise ValueError("A native slot has no measured track provenance")
            for track in sources:
                if not isinstance(track, str) or (track, c) in seen:
                    raise ValueError("A measured track contributes more than once to a camera")
                seen.add((track, c))
                count_by_track[track] += 1
    total = sum(old_mass.values())
    if normalization not in ("group", "scene"):
        raise ValueError("Unknown track normalization")
    groups = list(a3.GROUPS)
    if normalization == "group" and count_by_track:
        if track_roles is None or set(track_roles) != set(count_by_track) or not set(track_roles.values()) <= set(groups):
            raise ValueError("Every globally counted track needs its frozen A2 source role")
        active = [g for g in groups if g in track_roles.values()]
        role_column = {g: i for i, g in enumerate(active)}
        membership = np.zeros((len(groups), len(active)), dtype=float)
        for label, slots in slot_track_ids.items():
            target = groups.index(label.split("/")[1])
            for sources in slots:
                for t in sources:
                    membership[target, role_column[track_roles[t]]] += 1. / count_by_track[t]
        inherited = np.array([old_mass[g] for g in groups], dtype=float)
        mass, _, _, _ = np.linalg.lstsq(membership, inherited, rcond=None)
        if (not np.allclose(membership @ mass, inherited, atol=1.e-9, rtol=0.)
                or np.any(mass <= 0.)):
            raise ValueError("Cannot preserve repair/protection mass with the sealed source-role overlaps")
        role_mass = dict(zip(active, map(float, mass)))
        desired = {t: role_mass[track_roles[t]] for t in count_by_track}
    else:
        equal = total / len(count_by_track) if count_by_track else 0.
        desired = {t: equal for t in count_by_track}
        role_mass = {"all": equal}
    weights, new_mass, achieved, exposure = {}, Counter(), Counter(), {}
    for label, slots in slot_track_ids.items():
        camera, group = label.split("/")
        visits_here = visits[int(camera)]
        array = np.zeros(len(slots), dtype=np.float64)
        for i, sources in enumerate(slots):
            for track in sources:
                unit = desired[track] / count_by_track[track]
                array[i] += unit / visits_here
                achieved[track] += unit
        weights[label] = array
        new_mass[group] += float(array.sum() * visits_here)
        exposure[label] = float(array.sum())
    drift = max((abs(v - desired[t]) for t, v in achieved.items()), default=0.)
    if not np.isclose(sum(new_mass.values()), total, rtol=0., atol=1.e-9) or drift > 1.e-9:
        raise ValueError("Track or scene loss mass is inconsistent")
    audit = dict(training_camera_visits=dict(visits), training_tracks=len(count_by_track),
                 observation_counts_by_track=dict(count_by_track), observations_per_track_histogram=dict(
                     Counter(count_by_track.values())), normalization=normalization, cumulative_weight_by_source_role=role_mass,
                 max_track_weight_drift=drift, inherited_total_scene_weight=total,
                 balanced_total_scene_weight=sum(new_mass.values()),
                 inherited_group_weight={g: old_mass[g] for g in a3.GROUPS},
                 balanced_group_weight={g: new_mass[g] for g in a3.GROUPS},
                 weights_sum_per_camera_group_per_update=exposure)
    return weights, audit


class Balanced(a3.AllViews):
    def __init__(self, *args, reference_a3, normalization, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_a3 = reference_a3.resolve(strict=True)
        if a3.ROOT not in self.reference_a3.parents:
            raise ValueError("Frozen A3 source must be within VRLab")
        self.balanced_source = self.stage.read(self.reference_a3 / "protocol.json")
        complete = self.stage.read(self.reference_a3 / "complete.json")
        self.balance_events = self.stage.verified(self.reference_a3 / "fixed-input-events.npz",
                                                 complete["fixed_events_sha256"])
        self.archived_a3 = self.stage.read(self.stage.verified(self.reference_a3 / "events-result.json",
                                                              complete["results_sha256"]))
        self.ancestor_audit = self.stage.read(self.stage.verified(self.reference_a3 / "all-views-audit.json",
                                        self.balanced_source["observation_audit_sha256"]))
        if (int(self.balanced_source["scan"]) != self.scan or self.balanced_source["arm"] != "a3_all_views"
                or self.archived_a3["n_optimizer_steps"] != 499
                or self.archived_a3["render_schedule"] != self.reference_result["render_schedule"]
                or self.ancestor_audit["reference_fixed_events_sha256"] != self.reference_fixed_sha):
            raise ValueError("Expected the completed A3 arm with the same frozen A2 replay")
        self.balance_device = {}
        self.normalization = normalization

    def prepare(self, cameras, render, gaussians, pipe, bg):
        super().prepare(cameras, render, gaussians, pipe, bg)
        protocol = self.stage.read(self.out / "protocol.json")
        if (any(protocol[k] != self.balanced_source[k] for k in a3.PAIR_KEYS)
                or self.ray_tracks != self.ancestor_audit["slot_track_ids"]):
            raise ValueError("A3 slot provenance, native replay or tracking identity changed")
        current = self.out / "fixed-input-events.npz"
        with np.load(current, allow_pickle=False) as reconstructed, np.load(self.balance_events, allow_pickle=False) as fixed:
            if set(reconstructed.files) != set(fixed.files):
                raise ValueError("The reconstructed and frozen A3 packets differ")
            for k in fixed.files:
                if k.endswith(FLOAT_KEYS):
                    same = np.allclose(reconstructed[k], fixed[k], atol=3.e-6, rtol=0.)
                else:
                    same = np.array_equal(reconstructed[k], fixed[k])
                if not same:
                    raise ValueError(f"Frozen A3 event packet does not replay: {k}")
            for label, layout in self.layouts.items():
                layout["floor"] = fixed[label.replace("/", "_") + "_band_floor"]
        # Freeze exact A3 input bytes, including all floating-point target arrays.
        self.before = self.archived_a3["before"]
        temporary = self.out / "fixed-input-events.a3-balance.partial"
        shutil.copyfile(self.balance_events, temporary)
        os.replace(temporary, current)
        role = {track: "active_near" if any(row[2] == "active_near" for row in desc["a2_sources"])
                else "protected" for track, desc in self.ancestor_audit["tracks"].items()}
        self.balance_weights, audit = track_weights(
            self.ray_tracks, self.archived_a3["render_schedule"],
            track_roles=role, normalization=self.normalization)
        self.stage.npz_atomic(self.out / "track-balanced-weights.npz",
                              **{k.replace("/", "_"): v for k, v in self.balance_weights.items()})
        audit.update(reference_a3=str(self.reference_a3), fixed_events_sha256=self.stage.sha(current),
                     fixed_weights_sha256=self.stage.sha(self.out / "track-balanced-weights.npz"),
                     loss_applied=self.applied, evidence_scope="Input measurements only")
        self.stage.put(self.out / "track-balanced-audit.json", audit)
        protocol.update(arm="a3_balanced", balanced_runner_sha256=self.stage.sha(Path(__file__)),
                        balanced_audit_sha256=self.stage.sha(self.out / "track-balanced-audit.json"))
        self.stage.put(self.out / "protocol.json", protocol)

    def loss(self, cam, maps, loss):
        import torch
        from torch.nn import functional as F

        camera = exact.base.key(cam)
        self.schedule.append(camera)
        if not self.applied or self.cached.get(camera) is None:
            return loss
        scale = exact.POLICY["residual_scale"]
        for group in a3.GROUPS:
            label = f"{camera}/{group}"
            layout = self.layouts[label]
            if not len(layout["xy"]):
                continue
            if label not in self.balance_device:
                xy = tuple(torch.as_tensor(a, device=loss.device, dtype=torch.long) for a in layout["xy"].T[::-1])
                floor = torch.as_tensor(layout["floor"], device=loss.device, dtype=maps["prefix_lower"].dtype)
                weight = torch.as_tensor(self.balance_weights[label], device=loss.device, dtype=floor.dtype)
                self.balance_device[label] = (xy, floor, weight)
            index, floor, weight = self.balance_device[label]
            lo, hi = maps["prefix_lower"][index], maps["prefix_upper"][index]
            front = torch.relu(lo - exact.POLICY["front_limit"]) / scale
            band = torch.relu(floor - (hi - lo)) / scale
            front = F.smooth_l1_loss(front, torch.zeros_like(front), beta=1., reduction="none")
            band = F.smooth_l1_loss(band, torch.zeros_like(band), beta=1., reduction="none")
            loss = loss + exact.POLICY["weight"] * torch.dot(weight, front + band)
        return loss

    def finish(self):
        super().finish()
        path = self.out / "events-result.json"
        result = self.stage.read(path)
        result.update(arm="a3_balanced", original_a3_before=self.archived_a3["before"],
                      original_a3_after=self.archived_a3["after"])
        self.stage.put(path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--reference-a3-run", type=Path, required=True)
    parser.add_argument("--normalization", choices=("group", "scene"), default="group")
    args, remaining = parser.parse_known_args()

    def construct(*os_args, **kwargs):
        return Balanced(*os_args, **kwargs, reference_a3=args.reference_a3_run, normalization=args.normalization)

    with patch.object(a3, "AllViews", construct), patch.object(sys, "argv", [sys.argv[0], *remaining]):
        a3.main()


if __name__ == "__main__":
    main()

