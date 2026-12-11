"""Inspect local, same-ray DA3 depth proposals while preserving real input anchors."""

import argparse
from pathlib import Path

import numpy as np


SCAN_IDS = (24, 37, 40, 106)
REFERENCE = 25
SHAPE = (256, 256)
RADIUS_PX = 12.
TAPER_PX = 5.
MIN_SUPPORT = .70
MAX_STENCIL_SPAN_M = .030
MAX_GAUSSIAN_SLOPE_M = .030
MIN_RESIDUAL_M = .005
EPS_M = 1e-10


def bilinear_guarded(depth, valid, uv):
    """Require four valid finite samples and reject discontinuous stencils."""
    h, w = depth.shape
    if h < 2 or w < 2 or valid.shape != depth.shape:
        raise ValueError("Invalid depth/valid raster")
    inside = np.isfinite(uv).all(1) & ((uv >= 0) & (uv <= [w - 1, h - 1])).all(1)
    ids = np.flatnonzero(inside)
    x, y = np.minimum(np.floor(uv[ids]).astype(int), [w - 2, h - 2]).T
    values = np.stack((depth[y, x], depth[y, x+1], depth[y+1, x], depth[y+1, x+1]), axis=1)
    valid = np.stack((valid[y, x], valid[y, x+1], valid[y+1, x], valid[y+1, x+1]), axis=1)
    good = valid.all(1) & np.isfinite(values).all(1) & np.all(values > 0, axis=1)
    safe_values = np.where(good[:, None], values, 0.)
    good &= np.ptp(safe_values, axis=1) <= MAX_STENCIL_SPAN_M
    dx, dy = (uv[ids] - np.column_stack((x, y))).T
    weights = np.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), axis=1)
    out = np.full(len(uv), np.nan)
    out[ids[good]] = (safe_values[good] * weights[good]).sum(1)
    return out


def smoothstep(x):
    t = np.clip(x, 0., 1.)
    return t**2 * (3. - 2.*t)


def taper(points, center, anchors):
    edge = np.maximum(0., RADIUS_PX - np.linalg.norm(points-center, axis=1))
    nearest = np.full(len(points), np.inf)
    for start in range(0, len(anchors), 128):
        block = anchors[start:start+128]
        distance = np.linalg.norm(points[:, None, :] - block[None, :, :], axis=2)
        nearest = np.minimum(nearest, distance.min(1))
    return smoothstep(edge/TAPER_PX) * smoothstep(nearest/TAPER_PX)


def bracket(uv, center, anchors, side_present, side_ids):
    delta = uv - center
    for axis in (0, 1):
        for j, cid in enumerate(side_ids):
            shared = anchors & side_present[:, j]
            low = np.flatnonzero(shared & (delta[:, axis] < -1.))
            high = np.flatnonzero(shared & (delta[:, axis] > 1.))
            if len(low) and len(high):
                closest = lambda idx: int(idx[np.argmin(np.sum(delta[idx]**2, axis=1))])
                return int(cid), "x" if axis == 0 else "y", [closest(low), closest(high)]
    return None


def report_depth_mm(x):
    if not len(x):
        return None
    return np.percentile(x * 1000, [0, 5, 50, 95, 100]).tolist()


def measure(model, historical, evidence, finite_state):
    view_idx = list(model["views"]).index(REFERENCE)
    np.testing.assert_allclose(historical["K"], model["K_work_256"][view_idx], atol=1e-4, rtol=0)
    np.testing.assert_allclose(historical["w2c"], model["w2c_input"][view_idx], atol=1e-6, rtol=0)
    transform = model["work_to_processed"][view_idx]
    np.testing.assert_allclose(transform @ historical["K"], model["K_processed"][view_idx], atol=2e-4, rtol=1e-6)
    uv, sides = evidence["anchor_uv"], evidence["anchor_sides"].astype(bool)
    for key in ("anchor_uv", "anchor_sides", "anchor_side_uv", "side_ids", "K", "w2c"):
        np.testing.assert_array_equal(evidence[key], historical[key])
    if (evidence["reference_camera"].shape != () or int(evidence["reference_camera"]) != REFERENCE
            or not np.array_equal(evidence["anchor_row_id"], np.arange(len(uv)))):
        raise ValueError("Unexpected I1/R3 reference anchor identities")
    lo, hi = evidence["lower_z_m"], evidence["upper_z_m"]
    reliable = (evidence["status"] == finite_state) & np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi >= lo)
    if not np.array_equal(evidence["status"] == finite_state, reliable):
        raise ValueError("Malformed finite I1 intervals")

    def da3(points):
        p = np.c_[points, np.ones(len(points))] @ transform.T
        return bilinear_guarded(model["depth_z"][view_idx], model["valid"][view_idx], p[:, :2] / p[:, 2, None])

    g_depth = historical["median_m"]
    if g_depth.shape != SHAPE:
        raise ValueError("Unexpected calibrated Gaussian raster size")
    g_valid = historical["mapped_valid"].astype(bool) & np.isfinite(g_depth) & (g_depth > 0) & (historical["alpha"] >= .5)
    all_xy = np.indices(SHAPE)[::-1].reshape(2, -1).T
    da3_grid = da3(all_xy).reshape(SHAPE)
    gaussian_grid = np.where(g_valid, g_depth, np.nan)
    g_anchors = bilinear_guarded(g_depth, g_valid, uv)
    with np.errstate(invalid="ignore"):
        baseline_anchor_ok = reliable & (g_anchors + EPS_M >= lo) & (g_anchors - EPS_M <= hi)

    attempts, footprints = [], []
    for idx in range(32):
        x, y = 32 * (idx % 8) + 16, 64 * (idx // 8) + 32
        center = np.array([x, y])
        in_patch = np.linalg.norm(all_xy-center, axis=1) < RADIUS_PX
        xy = all_xy[in_patch]
        xx, yy = xy.T
        gz, dz = gaussian_grid[yy, xx], da3_grid[yy, xx]
        common = np.isfinite(gz) & np.isfinite(dz)
        center_z = float(gaussian_grid[y, x])
        if np.isfinite(center_z):
            depth_close = np.isfinite(gz) & (np.abs(gz-center_z) <= MAX_GAUSSIAN_SLOPE_M)
        else:
            depth_close = np.zeros(len(xy), dtype=bool)
        support = common & depth_close
        anchor_distance = np.linalg.norm(uv-center, axis=1)
        within = reliable & (anchor_distance < RADIUS_PX)
        same_layer_proxy = within & baseline_anchor_ok & (np.abs(g_anchors-center_z) <= MAX_GAUSSIAN_SLOPE_M)
        witness = bracket(uv, center, same_layer_proxy, sides, evidence["side_ids"])
        nearby = reliable & (anchor_distance <= RADIUS_PX + TAPER_PX)
        weights = taper(xy, center, uv[nearby])
        # Formula has an exact zero at each protected anchor. Verify the archived
        # subpixel anchor locations separately from the discrete footprint raster.
        anchor_taper = taper(uv[within], center, uv[nearby])
        if np.any(anchor_taper != 0.):
            raise ValueError("Taper changed a reliable reference anchor")
        z_error = dz - gz
        raw = float(np.median(z_error[support])) if support.any() else None
        sampled_tapered = raw * weights[support] if raw is not None else np.empty(0)
        tapered_center = raw * float(taper(center[None, :], center, uv[nearby])[0]) if raw is not None else None
        updated = gz[support] + sampled_tapered
        constraints_pass = bool(baseline_anchor_ok[within].all())
        raw_interval_violations = None
        if raw is not None:
            raw_depth = g_anchors[within] + raw
            raw_interval_violations = int((~((lo[within] <= raw_depth + EPS_M) & (raw_depth - EPS_M <= hi[within]))).sum())

        reasons = []
        if not bool(np.isfinite(da3_grid[y, x]) and np.isfinite(center_z)) or support.mean() < MIN_SUPPORT:
            reasons.append("insufficient_valid_same_ray_model_support")
        if witness is None:
            reasons.append("no_measured_bracket_from_one_side_camera")
        if not constraints_pass:
            reasons.append("baseline_missing_or_outside_a_reliable_closed_interval")
        if tapered_center is None or abs(tapered_center) <= MIN_RESIDUAL_M:
            reasons.append("center_tapered_displacement_at_most_5mm_or_unmeasured")
        if np.any(updated <= 0.):
            reasons.append("nonpositive_sampled_proposal")
        attempt = dict(task_id=idx, center_uv=[x, y], modeled_footprint_pixels=len(xy),
                       common_model_pixels=int(common.sum()), supported_pixels=int(support.sum()),
                       reliable_anchor_count=int(within.sum()), prior_interval_violations=int((within & ~baseline_anchor_ok).sum()),
                       raw_constant_interval_violations=raw_interval_violations,
                       tapered_interval_violations=int((within & ~baseline_anchor_ok).sum()),
                       bracket=None if witness is None else dict(side_camera=witness[0], axis=witness[1],
                                                                 anchor_row_ids=witness[2]),
                       raw_da3_minus_gaussian_p0_p5_p50_p95_p100_mm=report_depth_mm(z_error[support]),
                       median_constant_residual_mm=None if raw is None else raw*1000,
                       tapered_center_residual_mm=None if tapered_center is None else tapered_center*1000,
                       tapered_sample_residual_p0_p5_p50_p95_p100_mm=report_depth_mm(sampled_tapered),
                       same_ray_proposal_valid=not reasons, rejected_for=reasons)
        attempts.append(attempt)
        if not reasons:
            footprints.append(np.column_stack((np.full(support.sum(), idx), xy[support], gz[support], dz[support],
                                               weights[support], sampled_tapered, updated)))
    return attempts, np.concatenate(footprints) if footprints else np.empty((0, 8), dtype=float)


def main():
    from experiments import real_anchor_surface as stage
    from experiments.r4_da3_pilot import ROOT, verify_path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("r3", "da3", "evidence", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--scan", type=int, nargs="+", choices=SCAN_IDS, default=SCAN_IDS)
    args = parser.parse_args()
    r3, da3, real = (verify_path(ROOT, path) for path in (args.r3, args.da3, args.evidence))
    out = verify_path(ROOT, args.out, strict=False)
    if any(out == src or src in out.parents for src in (r3, da3, real)):
        raise ValueError("Use a separate pilot output directory")
    evidence_summary_path = verify_path(real, real / "evidence_intervals.json")
    evidence_summary = stage.read(evidence_summary_path)
    summary = dict(stage="R4-A0/I2 same-ray proposal diagnosis", reference_camera=REFERENCE,
                   code_sha256=stage.sha(Path(__file__)), evidence_sha256=stage.sha(evidence_summary_path),
                   admissibility="Same-ray proposal validity only; latent visibility, cross-occlusion, virtual separation,"
                                 " execution, and G1 are unadjudicated.",
                   design="32 fixed nonoverlapping circular patches per scene; local residual is the median same-ray depth"
                          " difference on supported samples, tapered by crop radius and distance to the measured anchor"
                          " point set. The taper is zero by construction at every reliable reference anchor, and the"
                          " implementation verifies the archived subpixel anchors and the integer footprint samples."
                          " No continuous-surface or same-physical-layer guarantee follows from this check."
                          " Witnesses bracket the task on a reference-image axis and have matches in the same input side camera.",
                   thresholds=dict(radius_px=RADIUS_PX, taper_px=TAPER_PX, alpha_min=.5, min_common_support=MIN_SUPPORT,
                                   max_bilinear_stencil_span_m=MAX_STENCIL_SPAN_M,
                                   max_depth_change_from_center_m=MAX_GAUSSIAN_SLOPE_M, min_tapered_center_change_m=MIN_RESIDUAL_M),
                   scans={})
    for scan in dict.fromkeys(args.scan):
        name = f"scan{scan}"
        source = verify_path(r3, r3 / "inputs" / name)
        source_file = verify_path(source, source / "inputs.json")
        source_spec = stage.read(source_file)
        scene_input = verify_path(r3, r3 / "e2" / name / "input/input.json")
        da3_run = verify_path(da3, da3 / name)
        model_receipt = stage.read(verify_path(da3_run, da3_run / "primary.json"))
        model_file = verify_path(da3_run, da3_run / "primary.npz")
        evidence_spec = evidence_summary["scans"][str(scan)]
        evidence_receipt_path = verify_path(real, real / evidence_spec["file"])
        stage.verified(evidence_receipt_path, evidence_spec["sha256"])
        frozen_receipt = stage.read(evidence_receipt_path)
        if (model_receipt["identity"]["input_manifest_sha256"] != stage.sha(scene_input)
                or model_receipt["identity"]["scan"] != scan or model_receipt["scale_multiplier"] != 1
                or source_spec["identity"]["input_sha256"] != stage.sha(scene_input)
                or frozen_receipt["identity"]["manifest_sha256"] != stage.sha(source_file)):
            raise ValueError(f"Mismatch in the archived input manifests for {name}")
        r3_view = source_spec["views"][str(REFERENCE)]
        i1_view = frozen_receipt["views"][str(REFERENCE)]
        if frozen_receipt["identity"]["R3_view_hashes"][str(REFERENCE)] != r3_view["sha256"]:
            raise ValueError(f"I1 and R3 view provenance differs in {name}")
        r3_file = verify_path(source, source / r3_view["file"])
        i1_file = verify_path(real, evidence_receipt_path.parent / i1_view["file"])
        for path, digest in ((model_file, model_receipt["npz_sha256"]), (r3_file, r3_view["sha256"]), (i1_file, i1_view["sha256"])):
            stage.verified(path, digest)
        with np.load(model_file, allow_pickle=False) as model, np.load(r3_file, allow_pickle=False) as historical, np.load(i1_file, allow_pickle=False) as evidence:
            if tuple(model["views"]) != (22, 25, 28) or float(model["scale_multiplier"]) != 1:
                raise ValueError(f"Unexpected DA3 mode or view order for {name}")
            attempts, footprint = measure(model, historical, evidence, evidence_summary["status_codes"]["finite"])
        details = out / name / "attempts.json"
        proposals = out / name / "same_ray_proposals.npz"
        if proposals.exists():
            with np.load(proposals, allow_pickle=False) as before:
                np.testing.assert_array_equal(before["samples"], footprint)
        else:
            stage.npz_atomic(proposals, samples=footprint, columns=np.array([
                "task_id", "x", "y", "gaussian_optical_z_m", "da3_optical_z_m", "taper",
                "residual_z_m", "proposal_optical_z_m"]))
        record = dict(attempts=len(attempts), same_ray_proposals=sum(a["same_ray_proposal_valid"] for a in attempts),
                      rejected_for={reason: sum(reason in a["rejected_for"] for a in attempts)
                                    for reason in sorted({r for a in attempts for r in a["rejected_for"]})},
                      attempts_file=details.relative_to(out).as_posix(), proposal_file=proposals.relative_to(out).as_posix(),
                      proposal_sha256=stage.sha(proposals), primary_sha256=model_receipt["npz_sha256"],
                      r3_view_sha256=r3_view["sha256"], intervals_sha256=i1_view["sha256"])
        stage.put(details, dict(**record, tasks=attempts))
        summary["scans"][str(scan)] = dict(**record, attempts_sha256=stage.sha(details))
        print("I2 same-ray proposals", name, record["same_ray_proposals"], "/", record["attempts"],
              "rejections", record["rejected_for"], flush=True)
    stage.put(out / "summary.json", summary)


if __name__ == "__main__":
    main()

