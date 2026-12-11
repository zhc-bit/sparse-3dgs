"""R5 source-only localization and bounded opacity diagnostic from A3 tracks.

This arm does not implement the movable shared surface or authorize promotion.
Its trial cloud is intended for a separate evaluation process.
"""
from __future__ import annotations

import argparse
import builtins
import hashlib
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import r4_c5_prefix as exact
from . import r5_a3_all_views as a3
from .r5_a4_projected_adam import ProjectedAdamRows, require_fixed_topology


POLICY = {
    "max_events": 8,
    "max_gaussian_rows": 128,
    "positive_front_gradient_min": 1.e-8,
    "max_native_radius_px": 24,
    "event_half_extent_px": 64,
    "tile_px": 16,
    "centre_safety_pad_px": 2,
    "max_raw_opacity_change": 1.0,
    "post_render_abs_tol": 2.e-6,
}
SCHEMA = "r5_a4_opacity_diagnostic_v1"


def project_disk_aabb(splat2world, full_proj, width, height):
    """Reconstruct native TIGHTBBOX=0 from the MAtCha row-vector transform."""
    full_proj = full_proj.to(dtype=torch.float64)
    ndc_w = full_proj[:, 3]
    columns = torch.stack(
        ((width * full_proj[:, 0] + (width - 1) * ndc_w) / 2.,
         (height * full_proj[:, 1] + (height - 1) * ndc_w) / 2., ndc_w),
        dim=1,
    )
    t = splat2world[:, (0, 1, 3), :].to(dtype=torch.float64) @ columns
    cutoff = torch.as_tensor([9., 9., -1.], dtype=t.dtype, device=t.device)
    z = t[:, :, 2]
    denom = (z.square() * cutoff).sum(1)
    scale = z.square().abs().sum(1).clamp_min(1.)
    valid = (denom < -1.e-10 * scale) & torch.isfinite(t).all(dim=1).all(dim=1)
    f = cutoff[None, :] / torch.where(valid, denom, -torch.ones_like(denom))[:, None]
    centre = (f[:, :, None] * t[:, :, :2] * z[:, :, None]).sum(1)
    tmp = (f[:, :, None] * t[:, :, :2].square()).sum(1)
    half_extent = (centre.square() - tmp).clamp_min(1.e-4).sqrt()
    valid = valid & torch.isfinite(centre).all(1) & torch.isfinite(half_extent).all(1)
    radius = half_extent.max(1).values.ceil()
    return centre, radius, valid


def support_rectangles(centre, native_radius, width, height):
    """Overpad the native square's tile registration on all four sides."""
    pad = POLICY["tile_px"] + POLICY["centre_safety_pad_px"]
    r = native_radius[:, None] + float(pad)
    shape = torch.tensor([width - 1, height - 1], device=centre.device, dtype=centre.dtype)
    low = torch.maximum(torch.zeros_like(centre), (centre - r).floor())
    high = torch.minimum(shape[None, :], (centre + r).ceil())
    return low, high


def radius_is_compatible(native_radius, computed_radius, valid):
    return (
        valid
        & (native_radius <= POLICY["max_native_radius_px"])
        & ((native_radius - computed_radius).abs() <= 1)
    )


def inside_event_boxes(low, high, pixels):
    if not len(pixels):
        return torch.zeros(len(low), device=low.device, dtype=torch.bool)
    points = torch.as_tensor(pixels, device=low.device, dtype=low.dtype)
    gap = torch.maximum(points[None] - low[:, None], high[:, None] - points[None])
    return (gap <= POLICY["event_half_extent_px"]).all(2).any(1)


def check_native_bbox_policy(official):
    root = a3.ROOT.resolve()
    aux = (
        official.resolve() / "2d-gaussian-splatting" / "submodules"
        / "diff-surfel-rasterization" / "cuda_rasterizer" / "auxiliary.h"
    ).resolve(strict=True)
    if root not in aux.parents:
        raise ValueError("Rasterizer source is outside the authorized directory")
    if re.findall(r"^\s*#define\s+TIGHTBBOX\s+([0-9]+)", aux.read_text(), re.M) != ["0"]:
        raise ValueError("Opacity-only finite footprint assumes opacity-independent raster support")
    config = aux.with_name("config.h").read_text()
    for axis in "XY":
        if re.findall(r"^\s*#define\s+BLOCK_"+axis+r"\s+([0-9]+)", config, re.M) != ["16"]:
            raise ValueError("Native raster tile size differs from the checked support bound")
    return hashlib.sha256(aux.read_bytes()).hexdigest()


def snapshot_maps(pkg, outside):
    """Read three full-frame representation channels, then use a fixed ROI."""
    out = {}
    ix = torch.as_tensor(outside, device=pkg["rend_alpha"].device)
    for key in ("render", "rend_alpha", "surf_depth"):
        vals = pkg[key][:, ix].detach().cpu().numpy()
        if not np.isfinite(vals).all():
            raise ValueError(f"Nonfinite source-view diagnostic values in {key}")
        out[key] = vals
    return out


class OpacityDiagnostic(a3.AllViews):
    def __init__(self, *args, reference_a3, bbox_sha, max_events, trainer_hash, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_a3 = reference_a3
        self.bbox_sha = bbox_sha
        self.max_events = max_events
        self.trainer_hash = trainer_hash
        self.projected = None
        self.old_maps = {}

    def prepare(self, cameras, render, gaussians, pipe, bg):
        super().prepare(cameras, render, gaussians, pipe, bg)
        self.fixed_events = self.out / "fixed-input-events.npz"
        if self.reference_a3:
            other = self.reference_a3 / self.fixed_events.name
            with np.load(self.fixed_events, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
                if set(a.files) != set(b.files) or any(not np.array_equal(a[key], b[key]) for key in a.files):
                    raise ValueError("Opacity diagnostic and A3 measured event layouts differ")

    def source_tracks(self):
        candidates = {
            track for key, lists in self.ray_tracks.items()
            if key.endswith("/active_near") for group in lists for track in group
        }
        return sorted(candidates)[:self.max_events]

    def event_pixels(self, cid, tracks):
        active = self.layouts[f"{cid}/active_near"]["xy"]
        masks = self.ray_tracks[f"{cid}/active_near"]
        take = np.asarray([bool(tracks.intersection(x)) for x in masks], dtype=bool)
        return active[take]

    def scope(self):
        g = self.gaussians
        cams = self.cameras
        tracks = self.source_tracks()
        track_set = set(tracks)
        xyz = g.get_xyz
        score = xyz.new_zeros(len(xyz))
        radii, pixels, base_positives = {}, {}, {}
        by_camera = {}
        for cam in cams:
            cid = exact.base.key(cam)
            px = self.event_pixels(cid, track_set)
            with torch.enable_grad():
                pkg = self.raw_render(cam, g, self.pipe, self.bg, prefix_bounds=self.cached[cid],
                                      prefix_half_width=0.)
                if len(px):
                    x, y = torch.as_tensor(px.T, device=xyz.device, dtype=torch.long)
                    value = pkg["prefix_lower"][y, x].sum()
                    grad, = torch.autograd.grad(value, g._opacity)
                    grad = grad.detach().flatten()
                    if not torch.isfinite(grad).all():
                        raise RuntimeError("Nonfinite native prefix opacity derivative")
                    base_positives[cid] = int((grad > POLICY["positive_front_gradient_min"]).sum())
                    score += grad.clamp_min(0)
            radii[cid] = pkg["radii"].detach()
            pixels[cid] = px
            del pkg
        ids = torch.where(score > POLICY["positive_front_gradient_min"])[0]
        with torch.no_grad():
            matrices = g.get_covariance(1.)[ids]
            keep = torch.ones(len(ids), dtype=torch.bool, device=ids.device)
            boxes = {}
            for cam in cams:
                cid = exact.base.key(cam)
                w, h = cam.image_width, cam.image_height
                radius = radii[cid][ids]
                visible = radius > 0
                centre, copied_radius, valid = project_disk_aabb(matrices, cam.full_proj_transform, w, h)
                low, high = support_rectangles(centre, radius, w, h)
                native_ok = radius_is_compatible(radius, copied_radius, valid)
                in_box = inside_event_boxes(low, high, pixels[cid])
                keep &= ~visible | (native_ok & in_box)
                boxes[cid] = low, high, visible
                by_camera[str(cid)] = dict(
                    chosen_active_rays=len(pixels[cid]), positive_opacity_rows=base_positives.get(cid, 0),
                    rejected_radius_or_projection=int((visible & ~native_ok).sum()),
                    rejected_roi=int((visible & ~in_box).sum()),
                )

            shared = torch.where(keep)[0]
            rank = torch.argsort(score[ids[shared]], descending=True, stable=True)
            accepted = shared[rank[:POLICY["max_gaussian_rows"]]]
            accepted_rows = ids[accepted]
            masks, records = {}, {}
            for cam in cams:
                cid = exact.base.key(cam)
                w, h = cam.image_width, cam.image_height
                low, high, visible = boxes[cid]
                use = accepted[visible[accepted]]
                lo = low[use].to(torch.long).cpu().numpy()
                hi = high[use].to(torch.long).cpu().numpy()
                influence = np.zeros((h, w), dtype=bool)
                for (lx, ly), (hx, hy) in zip(lo, hi):
                    influence[ly:hy + 1, lx:hx + 1] = True
                masks[cid] = influence
                records.update({
                    f"{cid}_candidate_pixels_xy": pixels[cid],
                    f"{cid}_gaussian_rows": ids[use].cpu().numpy(),
                    f"{cid}_rectangle_lower": lo, f"{cid}_rectangle_upper": hi,
                    f"{cid}_input_influence_mask": influence,
                })
                by_camera[str(cid)]["influence_pixels"] = int(influence.sum())
            return accepted_rows, masks, records, dict(
                input_event_ids=tracks, native_positive_parent_rows=len(ids),
                approved_before_cap=len(shared), scoped_opacity_rows=len(accepted),
                by_input_camera=by_camera,
            )

    def prepare_projected_optimization(self, opt, first_iteration):
        require_fixed_topology(opt, first_iteration, opt.iterations)
        if self.gaussians.active_sh_degree < self.gaussians.max_sh_degree \
                and first_iteration // 1000 != opt.iterations // 1000:
            raise ValueError("The diagnostic cannot change the active renderer SH degree")
        self.ids, self.influence, records, receipt = self.scope()
        g = self.gaussians
        mip = g.mip_filter if g.use_mip_filter else None
        self.parent_mip = mip.detach().clone() if mip is not None else None
        self.projected = ProjectedAdamRows(g.optimizer, self.ids, groups=("opacity",), mip_filter=mip)
        self.opacity_parent = g._opacity.detach().index_select(0, self.ids)
        records["approved_opacity_rows"] = self.ids.cpu().numpy()
        self.stage.npz_atomic(self.out / "source-influence.npz", **records)
        self.applied = self.applied and bool(len(self.ids))
        with torch.no_grad():
            for cam in self.cameras:
                cid = exact.base.key(cam)
                pkg = self.raw_render(cam, g, self.pipe, self.bg)
                self.old_maps[cid] = snapshot_maps(pkg, ~self.influence[cid])
        self.stage.put(self.out / "localization-initial.json", dict(
            **receipt, schema=SCHEMA, plan_stage="cause ablation, opacity only",
            policy=POLICY, native_bbox_source_sha256=self.bbox_sha,
            source_influence_sha256=self.stage.sha(self.out / "source-influence.npz"),
            patched_trainer_sha256=self.trainer_hash[0],
            parent_event_sha256=self.stage.sha(self.fixed_events),
            reference_A3_event_sha256=self.stage.sha(self.reference_a3 / self.fixed_events.name)
            if self.reference_a3 else None,
            joint_solution_authorized=False,
        ))

    def native_mip_filter(self, gaussians, **kwargs):
        gaussians.compute_mip_filter(**kwargs)
        if getattr(self, "parent_mip", None) is not None:  # Geometry is fixed in every Gaussian row.
            with torch.no_grad():
                gaussians.mip_filter.copy_(self.parent_mip)

    @torch.no_grad()
    def projected_step(self, gaussians):
        self.projected.step(gaussians.optimizer)
        op = gaussians._opacity.index_select(0, self.ids)
        limit = POLICY["max_raw_opacity_change"]
        gaussians._opacity.index_copy_(
            0, self.ids, self.opacity_parent + (op - self.opacity_parent).clamp(-limit, limit),
        )

    def finish(self):
        super().finish()
        g = self.gaussians
        audit = self.projected.verify(g.optimizer, mip_filter=g.mip_filter if g.use_mip_filter else None)
        fixed = np.load(self.fixed_events, allow_pickle=False)
        final = np.load(self.out / "final-input-events.npz", allow_pickle=False)
        tol = POLICY["post_render_abs_tol"]
        post = {}
        with torch.no_grad():
            for cam in self.cameras:
                cid = exact.base.key(cam)
                pkg = self.raw_render(cam, g, self.pipe, self.bg)
                now = snapshot_maps(pkg, ~self.influence[cid])
                max_new = {k: float(np.max(np.abs(v - now[k]), initial=0.)) for k, v in self.old_maps[cid].items()}
                prot = f"{cid}_protected_"
                old_front = fixed[prot + "parent_lower_mass"]
                old_band = fixed[prot + "parent_upper_mass"] - old_front
                front = final[prot + "lower_mass"]
                band = final[prot + "upper_mass"] - front
                floor = fixed[prot + "band_floor"]
                old_ok = (old_front <= exact.POLICY["front_limit"] + tol) & (old_band >= floor - tol)
                worse = old_ok & ((front > exact.POLICY["front_limit"] + tol) | (band < floor - tol))
                post[str(cid)] = dict(outside_source_view_max_difference=max_new,
                                      before_eligible_protected_rays=int(old_ok.sum()),
                                      newly_violated_protected_rays=int(worse.sum()))
        fixed.close()
        final.close()
        source_checks_pass = all(
            s["newly_violated_protected_rays"] == 0
            and all(v <= tol for v in s["outside_source_view_max_difference"].values())
            for s in post.values()
        )
        self.stage.put(self.out / "localization-final.json", dict(
            schema=SCHEMA, source_only_checks_pass=source_checks_pass, input_view_post=post,
            projection_audit=audit, would_commit=False, official_A4=False,
            notes="Fixed-opacity-support diagnostic. Full outside-scene, mesh seam, and topology transactions not certified.",
        ))


class _TrainerOverlay:
    """Only patch the archived trainer source, never modify the official file."""

    def __init__(self):
        self.hash = [None]

    def __call__(self, source, filename, mode, *args, **kwargs):
        key = "_r4_prefix.prepare(viewpoint_cams,render,gaussians,pipe,background)"
        if isinstance(source, str) and key in source:
            for old, new, expected in (
                (key, key + "\n    _r4_prefix.prepare_projected_optimization(opt, first_iter + 1)", 1),
                ("gaussians.optimizer.step()", "_r4_prefix.projected_step(gaussians)", 1),
                ("gaussians.compute_mip_filter(cameras=",
                 "_r4_prefix.native_mip_filter(gaussians, cameras=", 3),
            ):
                if source.count(old) != expected:
                    raise ValueError(f"Native trainer source has unexpected anchor frequency: {old}")
                source = source.replace(old, new)
            self.hash[0] = hashlib.sha256(source.encode()).hexdigest()
        return builtins.compile(source, filename, mode, *args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--reference-a3-run", type=Path)
    parser.add_argument("--max-events", type=int, default=POLICY["max_events"])
    cfg, remaining = parser.parse_known_args()
    shared = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    shared.add_argument("--official", required=True, type=Path)
    shared.add_argument("--out", required=True, type=Path)
    side, _ = shared.parse_known_args(remaining)
    if any(x == "--arm" or x.startswith("--arm=") for x in remaining):
        parser.error("This runner opens only the bounded opacity diagnostic")
    if not 1 <= cfg.max_events <= POLICY["max_events"]:
        parser.error("Select between one and eight predeclared input-side events")
    ref_a3 = cfg.reference_a3_run.resolve(strict=True) if cfg.reference_a3_run else None
    if ref_a3 and a3.ROOT not in ref_a3.parents:
        parser.error("Use only paths inside VRLab")
    projector = _TrainerOverlay()
    bbox_sha = check_native_bbox_policy(side.official)
    trial = {}

    def construct(*args, **kwargs):
        run = OpacityDiagnostic(*args, **kwargs, reference=cfg.reference_run,
                               reference_a3=ref_a3, bbox_sha=bbox_sha, max_events=cfg.max_events,
                               trainer_hash=projector.hash)
        trial["run"] = run
        return run

    with patch.object(exact, "compile", projector, create=True), patch.object(exact, "PrefixRun", construct), \
            patch.object(sys, "argv", [sys.argv[0], *remaining, "--arm", "prefix"]):
        exact.main()
    run = trial["run"]
    final = run.stage.read(run.out / "events-result.json")
    final.update(arm=SCHEMA, n_nominal_update_calls=final["n_optimizer_steps"],
                 n_optimizer_steps=run.projected.updates)
    run.stage.put(run.out / "events-result.json", final)
    receipt = run.stage.read(run.out / "complete.json")
    receipt.update(results_sha256=run.stage.sha(run.out / "events-result.json"),
                   localization_initial_sha256=run.stage.sha(run.out / "localization-initial.json"),
                   localization_final_sha256=run.stage.sha(run.out / "localization-final.json"),
                   actual_optimizer_steps=run.projected.updates, official_A4=False, would_commit=False)
    run.stage.put(run.out / "complete.json", receipt)


if __name__ == "__main__":
    main()

