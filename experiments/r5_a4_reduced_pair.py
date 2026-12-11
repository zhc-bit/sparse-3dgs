"""R5 A4 reduced-intersection cause pair with identical XYZ and opacity rows."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import r5_a4_opacity_diagnostic as opacity
from . import r5_a4_xyz_diagnostic as xyz
from .r5_a4_projected_adam import ProjectedAdamRows, identical_bytes


_ORIGINAL_OPACITY = opacity.OpacityDiagnostic

TRUST_M = .001
PAIR = "r5_a4_safe_intersection_v1"


def intersect_rows(checks):
    """Return the common Boolean row mask without manufacturing absent evidence."""
    if not checks:
        raise ValueError("The frozen three-camera roster is required")
    return torch.stack(list(checks.values()), dim=0).all(dim=0)


class ReducedXYZ(xyz.XYZOnlyDiagnostic):
    def __init__(self, *args, pair_label, pair_reference, **kwargs):
        super().__init__(*args, **kwargs)
        self.pair_label = pair_label
        self.pair_reference = pair_reference

    @torch.no_grad()
    def load_parent_scope(self):
        requested, original = super().load_parent_scope()
        g = self.gaussians
        points = g.get_xyz[requested].to(torch.float64)
        splats = g.get_covariance(1.)[requested]
        tracks = set(original["input_event_ids"])
        bounds = {}
        checks = {}
        packets = {}
        self.rejections = {}
        tile_pad = opacity.POLICY["tile_px"] + opacity.POLICY["centre_safety_pad_px"]
        for camera in self.cameras:
            cid = opacity.exact.base.key(camera)
            w, h = camera.image_width, camera.image_height
            centre, radius, valid, w_min, norms = xyz.native_centres(splats, camera.full_proj_transform, w, h)
            pkg = self.raw_render(camera, g, self.pipe, self.bg)
            native = pkg["radii"][requested]
            z_axis = camera.world_view_transform[:, 2].to(torch.float64)
            z = points @ z_axis[:3] + z_axis[3]
            move, finite = xyz.max_motion_bound(centre, radius, w_min, norms, TRUST_M)
            possible_radius = torch.maximum(radius, native.to(radius.dtype))
            possible_radius += 2. * move.max(1).values.ceil() + tile_pad
            lo, hi, on_screen = xyz.projected_rect(centre, possible_radius, w, h)
            bounded = valid & finite
            visible = (z + TRUST_M * z_axis[:3].norm() > .2) & (on_screen | ~bounded)
            native_parity = (native == 0) | ((native-radius).abs() <= 1.)
            in_roi = opacity.inside_event_boxes(lo, hi, self.event_pixels(cid, tracks))
            checks[cid] = ~visible | (bounded & native_parity & in_roi)
            self.rejections[str(cid)] = dict(
                possible_input_visibility=int(visible.sum()),
                failed_bound_or_native_projection=int((visible & (~bounded | ~native_parity)).sum()),
                failed_fixed_event_roi=int((visible & ~in_roi).sum()),
                total_rejected_rows=int((~checks[cid]).sum()),
            )
            bounds[cid] = lo, hi, visible
            packets[cid] = (w, h, pkg)
        approved = intersect_rows(checks)
        self.full_scope_count = len(requested)
        self.original_scope_sha = original["source_influence_sha256"]
        self.approved = requested[approved]
        self.excluded_rows = requested[~approved].cpu().numpy()
        for cid, ok in checks.items():
            others = [v for cam, v in checks.items() if cam != cid]
            self.rejections[str(cid)]["only_this_camera_rejected_rows"] = int(
                ((~ok) & torch.stack(others).all(dim=0)).sum()) if others else int((~ok).sum())

        masks, rectangles = {}, {}
        for cid, (lo, hi, visible) in bounds.items():
            w, h = packets[cid][:2]
            admitted_visible = approved & visible
            mask = np.zeros((h,w), dtype=bool)
            for (lx, ly), (hx, hy) in zip(
                lo[admitted_visible].long().cpu().numpy(), hi[admitted_visible].long().cpu().numpy()
            ):
                mask[ly:hy+1, lx:hx+1] = True
            masks[cid] = mask
            rectangles[cid] = (lo[approved], hi[approved], visible[approved])
            self.rejections[str(cid)]["paired_sweep_pixels"] = int(mask.sum())
        self._planned = TRUST_M if len(self.approved) else None, masks, rectangles, packets, self.rejections
        return self.approved, original

    def sweep(self, ids, _):
        if not torch.equal(ids, self.approved):
            raise ValueError("The reduced pair changed its prechecked row identities")
        return self._planned

    def prepare_projected_optimization(self, opt, first_iteration):
        super().prepare_projected_optimization(opt, first_iteration)
        self._planned = None
        self.pair_receipt()

    def pair_receipt(self):
        path = self.out / "localization-initial.json"
        initial = self.stage.read(path)
        initial.update(
            comparison=PAIR, paired_arm=self.pair_label, candidate_trust_radii_m=[TRUST_M],
            original_reference_rows=self.full_scope_count, reduced_paired_rows=len(self.ids),
            excluded_rows=self.excluded_rows.tolist(), limiting_input_views=self.rejections,
            common_fixed_event_sha256=self.stage.sha(self.fixed_events),
            initial_opacity_scope_sha256=self.original_scope_sha,
        )
        if not len(self.ids):
            initial["abstention_reason"] = "No row belongs to the safe input-camera intersection at the declared cap"
        else:
            initial["abstention_reason"] = None
        self.stage.put(path, initial)
        if self.pair_reference:
            self.verify_pair_reference(initial)

    def verify_pair_reference(self, initial):
        ref = self.pair_reference
        prior = self.stage.read(ref / "localization-initial.json")
        packet = ref / "source-influence.npz"
        if (
            prior.get("comparison") != PAIR or prior.get("paired_arm") != "xyz"
            or prior.get("initial_opacity_scope_sha256") != self.original_scope_sha
            or prior["input_event_ids"] != initial["input_event_ids"]
            or prior["source_influence_sha256"] != self.stage.sha(packet)
            or not xyz.compare_layout(self.fixed_events, ref / self.fixed_events.name)
            or not xyz.compare_layout(self.out / packet.name, packet)
        ):
            raise ValueError("The two arms do not have identical prechecked rows and source influence masks")
        initial["paired_xyz_initial_sha256"] = self.stage.sha(ref / "localization-initial.json")
        self.stage.put(self.out / "localization-initial.json", initial)


class ReducedOpacity(ReducedXYZ):
    def prepare_projected_optimization(self, opt, first_iteration):
        super().prepare_projected_optimization(opt, first_iteration)
        g = self.gaussians
        self.projected = ProjectedAdamRows(g.optimizer,self.ids,groups=("opacity",),mip_filter=self.parent_mip)
        self.opacity_parent = g._opacity.detach().index_select(0,self.ids)
        state = g.optimizer.state[g._opacity]
        self.opacity_moments = {k:v.detach().index_select(0,self.ids) for k,v in state.items() if k!="step"}
        step = state["step"]
        self.opacity_step = step.detach().clone() if torch.is_tensor(step) else step

    @torch.no_grad()
    def projected_step(self, g):
        _ORIGINAL_OPACITY.projected_step(self, g)

    @torch.no_grad()
    def rollback(self, g):
        g._opacity.index_copy_(0,self.ids,self.opacity_parent)
        state = g.optimizer.state[g._opacity]
        for key, moment in self.opacity_moments.items():
            state[key].index_copy_(0,self.ids,moment)
        if torch.is_tensor(self.opacity_step):
            state["step"].copy_(self.opacity_step)
        else:
            state["step"] = self.opacity_step
        for q, parent in zip(g.optimizer.param_groups, self.group_settings):
            q.update(parent)
        if not identical_bytes(g._opacity.index_select(0,self.ids), self.opacity_parent):
            raise RuntimeError("Selected opacity rollback failed")
        if any(not identical_bytes(state[k].index_select(0,self.ids), v) for k,v in self.opacity_moments.items()):
            raise RuntimeError("Selected opacity-moment rollback failed")
        self.projected.verify(g.optimizer, mip_filter=g.mip_filter if g.use_mip_filter else None)

    def finish(self):
        raw_change = (self.gaussians._opacity.detach()[self.ids] - self.opacity_parent).abs()
        super().finish()
        raw = self.out / "rejected-xyz-trial.ply"
        if raw.is_file():
            raw.rename(self.out / "rejected-opacity-trial.ply")
        path = self.out / "localization-final.json"
        result = self.stage.read(path)
        result.update(max_trial_raw_opacity_change=float(raw_change.max()) if raw_change.numel() else 0.,
                      rolled_back_to_parent_opacity_and_optimizer=result.pop("rolled_back_to_parent_xyz_and_optimizer"))
        self.stage.put(path,result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--pair-arm", choices=("xyz","opacity"), required=True)
    parser.add_argument("--reference-opacity-run", type=Path, required=True)
    parser.add_argument("--sealed-xyz-run", type=Path)
    args, remaining = parser.parse_known_args()
    if (args.pair_arm == "opacity") != (args.sealed_xyz_run is not None):
        parser.error("The opacity arm requires the sealed XYZ scope, and the XYZ arm creates it")
    reference = args.reference_opacity_run.resolve(strict=True)
    pair_ref = args.sealed_xyz_run.resolve(strict=True) if args.sealed_xyz_run else None
    if opacity.a3.ROOT not in reference.parents or (pair_ref and opacity.a3.ROOT not in pair_ref.parents):
        parser.error("Use only paths inside the authorized VRLab directory")
    cls = ReducedXYZ if args.pair_arm == "xyz" else ReducedOpacity
    label = PAIR + "_" + args.pair_arm

    def construct(*a, **k):
        return cls(*a, **k, opacity_reference=reference, pair_label=args.pair_arm, pair_reference=pair_ref)

    with patch.object(opacity,"OpacityDiagnostic",construct), patch.object(opacity,"SCHEMA",label), \
            patch.object(xyz,"SCHEMA",label), patch.object(sys,"argv",[sys.argv[0],*remaining]):
        opacity.main()


if __name__ == "__main__":
    main()

