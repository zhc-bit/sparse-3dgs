"""R5-A4 causal diagnostic: bounded XYZ-only movement of sealed opacity-scope rows."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import r5_a4_opacity_diagnostic as opacity
from .r5_a4_projected_adam import ProjectedAdamRows, identical_bytes, require_fixed_topology


SCHEMA = "r5_a4_xyz_diagnostic_v1"
CAPS = (0.002, 0.001, 0.0005)
MAX_INPUT_RGB = .15
MAX_INPUT_ALPHA = .10
EPS = 2.e-6


def native_centres(splat, proj, width, height):
    centre, radius, valid = opacity.project_disk_aabb(splat, proj, width, height)
    p = proj.to(torch.float64)
    blocks = torch.stack(
        ((width * p[:, 0] + (width - 1) * p[:, 3]) / 2.,
         (height * p[:, 1] + (height - 1) * p[:, 3]) / 2., p[:, 3]), dim=1)
    t = splat[:, (0, 1, 3), :].to(torch.float64) @ blocks
    # Lowest homogeneous denominator anywhere on the original 3-sigma disk.
    w_min = t[:, 2, 2] - 3. * t[:, :2, 2].square().sum(1).sqrt()
    return centre, radius, valid, w_min, blocks[:3].square().sum(0).sqrt()


def max_motion_bound(centre, radius, w_min, norms, cap):
    """Bound change of x/w and y/w over each fixed disk and 3D centre ball."""
    denom = w_min - cap * norms[2]
    valid = denom > 0.001
    denom = torch.where(valid, denom, torch.ones_like(denom))
    delta = cap * (norms[:2] + (centre.abs() + radius[:, None]) * norms[2]) / denom[:, None]
    return delta, (valid & torch.isfinite(delta).all(1))


def projected_rect(centre, radius, width, height):
    """Padded union of possible tile support and its intersection with the raster."""
    radius = radius[:, None]
    low, high = (centre - radius).floor(), (centre + radius).ceil()
    shape = centre.new_tensor([width - 1, height - 1])
    intersects = (high >= 0).all(1) & (low <= shape).all(1)
    return (torch.maximum(torch.zeros_like(low), low),
            torch.minimum(shape[None, :], high), intersects)


def compare_layout(this, other):
    with np.load(this, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
        return set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)


class XYZOnlyDiagnostic(opacity.OpacityDiagnostic):
    def __init__(self, *args, opacity_reference, **kwargs):
        super().__init__(*args, **kwargs)
        self.opacity_reference = opacity_reference

    def load_parent_scope(self):
        p = self.opacity_reference
        receipt = self.stage.read(p / "complete.json")
        initial = self.stage.read(p / "localization-initial.json")
        other_protocol = self.stage.read(p / "protocol.json")
        protocol = self.stage.read(self.out / "protocol.json")
        archive = p / "source-influence.npz"
        if (
            initial["schema"] != "r5_a4_opacity_diagnostic_v1"
            or receipt["localization_initial_sha256"] != self.stage.sha(p / "localization-initial.json")
            or initial["source_influence_sha256"] != self.stage.sha(archive)
            or initial["native_bbox_source_sha256"] != self.bbox_sha
            or initial["input_event_ids"] != self.source_tracks()
            or any(other_protocol[k] != protocol[k] for k in opacity.a3.PAIR_KEYS)
            or not compare_layout(self.fixed_events, p / "fixed-input-events.npz")
        ):
            raise ValueError("XYZ-only arm is not paired to the sealed opacity parent and A3 scope")
        with np.load(archive, allow_pickle=False) as packet:
            ids = packet["approved_opacity_rows"]
            for cam in self.cameras:
                cid = opacity.exact.base.key(cam)
                if not np.array_equal(packet[f"{cid}_candidate_pixels_xy"],
                                      self.event_pixels(cid, set(initial["input_event_ids"]))):
                    raise ValueError("The sealed opacity scope uses different source pixels")
        return torch.as_tensor(ids, dtype=torch.long, device=self.gaussians.get_xyz.device), initial

    @torch.no_grad()
    def sweep(self, ids, initial):
        g = self.gaussians
        packets = {}
        splat = g.get_covariance(1.)[ids]
        xyz = g.get_xyz[ids].to(torch.float64)
        tracks = set(initial["input_event_ids"])
        tile_pad = opacity.POLICY["tile_px"] + opacity.POLICY["centre_safety_pad_px"]
        for cam in self.cameras:
            cid = opacity.exact.base.key(cam)
            w, h = cam.image_width, cam.image_height
            proj = cam.full_proj_transform
            centre, radii, valid, w_min, norms = native_centres(splat, proj, w, h)
            pkg = self.raw_render(cam, g, self.pipe, self.bg)
            native_radii = pkg["radii"][ids]
            viewz = cam.world_view_transform[:, 2].to(torch.float64)
            z = xyz @ viewz[:3] + viewz[3]
            pix = self.event_pixels(cid, tracks)
            packets[cid] = (w, h, centre, radii, valid, w_min, norms, z, viewz[:3].norm(),
                            native_radii, pix, pkg)

        mask = {}
        sealed = {}
        tests = {}
        for cap in CAPS:
            safe = True
            for cid, packet in packets.items():
                (w, h, centre, radii, valid, w_min, norms, z, zn, native_radii, pix, pkg) = packet
                motion, w_safe = max_motion_bound(centre, radii, w_min, norms, cap)
                # A translated ellipse's centre and each half extent can move,
                # so reserve the centre shift and the worst radius growth.
                r = torch.maximum(native_radii.to(radii.dtype), radii) + 2. * motion.max(1).values.ceil() + tile_pad
                lo, hi, on_raster = projected_rect(centre, r, w, h)
                can_cross_near = z + cap * zn > .2
                bounded = valid & w_safe
                possibly_visible = can_cross_near & (on_raster | ~bounded)
                native_ok = (native_radii == 0) | ((radii - native_radii).abs() <= 1.)
                contained = opacity.inside_event_boxes(lo, hi, pix)
                row_ok = ~possibly_visible | (bounded & native_ok & contained)
                n_bad = int((~row_ok).sum())
                tests[f"{cap:.6f}/{cid}"] = n_bad
                safe &= not n_bad
                selected = possibly_visible & row_ok
                mask[cid] = np.zeros((h, w), dtype=bool)
                for (lx, ly), (hx, hy) in zip(lo[selected].long().cpu().numpy(), hi[selected].long().cpu().numpy()):
                    mask[cid][ly:hy + 1, lx:hx + 1] = True
                sealed[cid] = (lo, hi, selected)
            if safe:
                return cap, mask, sealed, packets, tests
        return None, {}, {}, packets, tests

    def prepare_projected_optimization(self, opt, first_iteration):
        require_fixed_topology(opt, first_iteration, opt.iterations)
        g = self.gaussians
        if g.active_sh_degree < g.max_sh_degree and opt.iterations // 1000 >= (first_iteration + 999) // 1000:
            raise ValueError("A diagnostic with fixed appearance cannot change the SH degree")
        requested, initial = self.load_parent_scope()
        trust, influence, self.swept_rects, packets, tests = self.sweep(requested, initial)
        self.ids = requested if trust is not None else requested[:0]
        self.cap = float(trust or 0.)
        self.influence = {}
        self.parent_mip = g.mip_filter.detach().clone() if g.use_mip_filter else None
        self.projected = ProjectedAdamRows(g.optimizer, self.ids, groups=("xyz",),
                                           mip_filter=self.parent_mip)
        self.xyz_parent = g._xyz.detach().index_select(0, self.ids)
        xyz_state = g.optimizer.state[g._xyz]
        self.xyz_moments = {k: v.detach().index_select(0, self.ids) for k, v in xyz_state.items() if k != "step"}
        step = xyz_state["step"]
        self.xyz_step = step.detach().clone() if torch.is_tensor(step) else step
        self.group_settings = [copy.deepcopy({k: v for k, v in q.items() if k != "params"})
                               for q in g.optimizer.param_groups]
        self.old_inside = {}
        records = dict(approved_xyz_rows=self.ids.cpu().numpy(), requested_pair_rows=requested.cpu().numpy())
        for cid, packet in packets.items():
            w, h, *_, pkg = packet
            region = influence.get(cid, np.zeros((h, w), dtype=bool))
            self.influence[cid] = region
            self.old_maps[cid] = opacity.snapshot_maps(pkg, ~region)
            self.old_inside[cid] = opacity.snapshot_maps(pkg, region)
            records[f"{cid}_input_influence_mask"] = region
        self.applied = self.applied and bool(len(self.ids))
        self.stage.npz_atomic(self.out / "source-influence.npz", **records)
        self.stage.put(self.out / "localization-initial.json", dict(
            schema=SCHEMA, scoped_xyz_rows=len(self.ids), requested_paired_rows=len(requested),
            native_bbox_source_sha256=self.bbox_sha, source_A4_scope=str(self.opacity_reference),
            source_A4_scope_sha256=initial["source_influence_sha256"],
            input_event_ids=initial["input_event_ids"], candidate_trust_radii_m=list(CAPS),
            trust_radius_m=self.cap, sweep_bad_rows_by_attempt=tests,
            source_influence_sha256=self.stage.sha(self.out / "source-influence.npz"),
            patched_trainer_sha256=self.trainer_hash[0],
            abstention_reason="source trust-region support cannot be bounded inside all selected ROIs"
            if not trust else ("sealed opacity scope has no editable rows" if not len(self.ids) else None),
        ))

    @torch.no_grad()
    def projected_step(self, g):
        self.projected.step(g.optimizer)
        delta = g._xyz.index_select(0, self.ids) - self.xyz_parent
        scale = (self.cap / delta.norm(dim=1, keepdim=True).clamp_min(1.e-12)).clamp_max(1.)
        g._xyz.index_copy_(0, self.ids, self.xyz_parent + delta * scale)

    @torch.no_grad()
    def rollback(self, g):
        g._xyz.index_copy_(0, self.ids, self.xyz_parent)
        state = g.optimizer.state[g._xyz]
        for k, v in self.xyz_moments.items():
            state[k].index_copy_(0, self.ids, v)
        if torch.is_tensor(self.xyz_step):
            state["step"].copy_(self.xyz_step)
        else:
            state["step"] = self.xyz_step
        for q, parent in zip(g.optimizer.param_groups, self.group_settings):
            q.update(parent)
        if not identical_bytes(g._xyz.index_select(0, self.ids), self.xyz_parent):
            raise RuntimeError("Selected Gaussian position rollback failed")
        if any(not identical_bytes(state[k].index_select(0, self.ids), v) for k,v in self.xyz_moments.items()):
            raise RuntimeError("Selected optimizer-moment rollback failed")
        self.projected.verify(g.optimizer, mip_filter=g.mip_filter if g.use_mip_filter else None)

    @torch.no_grad()
    def final_checks(self):
        g = self.gaussians
        results = {}
        splat = g.get_covariance(1.)[self.ids]
        shift = (g._xyz.index_select(0, self.ids) - self.xyz_parent).norm(dim=1)
        max_shift = float(shift.max()) if len(shift) else 0.
        with np.load(self.fixed_events, allow_pickle=False) as fixed:
            for cam in self.cameras:
                cid = opacity.exact.base.key(cam)
                w,h = cam.image_width, cam.image_height
                region = self.influence[cid]
                pkg = self.raw_render(cam, g, self.pipe, self.bg, prefix_bounds=self.cached[cid], prefix_half_width=0.)
                now_out = opacity.snapshot_maps(pkg, ~region)
                now_in = opacity.snapshot_maps(pkg, region)
                delta_out = {k:float(np.max(np.abs(v-now_out[k]), initial=0.)) for k,v in self.old_maps[cid].items()}
                delta_in = {k:float(np.max(np.abs(v-now_in[k]), initial=0.)) for k,v in self.old_inside[cid].items()}
                violations = 0
                if len(self.ids):
                    centre, radius, valid, _, _ = native_centres(splat, cam.full_proj_transform, w, h)
                    native = pkg["radii"][self.ids]
                    pad = opacity.POLICY["tile_px"] + opacity.POLICY["centre_safety_pad_px"]
                    lo, hi, _ = projected_rect(centre, native + pad, w, h)
                    swept_lo, swept_hi, allowed = self.swept_rects[cid]
                    inside = (lo >= swept_lo).all(1) & (hi <= swept_hi).all(1)
                    violations = int(((native > 0) & (~valid | ~inside | ~allowed | ((native-radius).abs()>1))).sum())
                key = f"{cid}_protected_"
                px = self.layouts[f"{cid}/protected"]["xy"]
                old = fixed[key+"parent_lower_mass"]
                floor = fixed[key+"band_floor"]
                before_band = fixed[key+"parent_upper_mass"] - old
                limit = opacity.exact.POLICY["front_limit"]
                old_ok = (old <= limit+EPS) & (before_band >= floor-EPS)
                lo, hi, _ = opacity.exact.masses(pkg, px) if len(px) else (np.empty(0),)*3
                damage = int((old_ok & ((lo > limit+EPS) | (hi-lo < floor-EPS))).sum())
                passed = (
                    violations == 0 and damage == 0 and max(delta_out.values()) <= EPS
                    and delta_in["render"] <= MAX_INPUT_RGB + EPS
                    and delta_in["rend_alpha"] <= MAX_INPUT_ALPHA + EPS
                )
                results[str(cid)] = dict(
                    pass_source_guards=passed, footprint_violations=violations,
                    new_protected_interval_violations=damage,
                    eligible_protected_rays=int(old_ok.sum()),
                    max_inside_change=delta_in, max_outside_change=delta_out,
                )
        return results, max_shift, (max_shift <= self.cap + 1.e-6
                                    and all(r["pass_source_guards"] for r in results.values()))

    def finish(self):
        g = self.gaussians
        mip = g.mip_filter if g.use_mip_filter else None
        audit = self.projected.verify(g.optimizer, mip_filter=mip)
        checks, shift, passed = self.final_checks()
        if not passed and len(self.ids):
            # Preserve rejected raw geometry for separate evaluation. The normal
            # point cloud/checkpoint entries will instead contain the rollback.
            g.save_ply(str(self.out / "rejected-xyz-trial.ply"))
            self.rollback(g)
        opacity.a3.AllViews.finish(self)
        self.stage.put(self.out / "localization-final.json", dict(
            schema=SCHEMA, source_only_checks_pass=passed, max_trial_displacement_m=shift,
            trial_input_checks=checks, projection_audit=audit, max_inside_rgb=MAX_INPUT_RGB,
            max_inside_alpha=MAX_INPUT_ALPHA, accepted_source_trial=passed and bool(len(self.ids)),
            rolled_back_to_parent_xyz_and_optimizer=not passed and bool(len(self.ids)),
            would_commit=False, official_A4=False, actual_attempted_updates=self.projected.updates,
            qualification="Three native source cameras, frozen MAtCha raster geometry and held-in guard events. "
                          "No closed mesh extraction or novel-view guard is implied.",
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--reference-opacity-run", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    reference = args.reference_opacity_run.resolve(strict=True)
    if opacity.a3.ROOT not in reference.parents:
        parser.error("Use only paths inside the authorized VRLab directory")

    def construct(*args, **kwargs):
        return XYZOnlyDiagnostic(*args, **kwargs, opacity_reference=reference)

    with patch.object(opacity, "OpacityDiagnostic", construct), patch.object(opacity, "SCHEMA", SCHEMA), \
            patch.object(sys, "argv", [sys.argv[0], *remaining]):
        opacity.main()


if __name__ == "__main__":
    main()

