"""Replay-driven P0 repair of sealed B3 PLY candidates on the same frozen inset."""

import argparse
from pathlib import Path

import numpy as np

from . import r5_b3_weak_shape as b3


b2, census, chart, surface = b3.b2, b3.census, b3.chart, b3.surface
MAX_REPAIRS = 2
MODES = (("plus", 1.), ("minus", -1.))


def violations(scene, guard, book, threads):
    """Identify original measured rays newly affected by the serialized candidate."""
    found = {}
    anchor_report = {}
    for cid, (rays, before, _) in book.items():
        after, _, _ = surface.cast(scene, rays, threads)
        live = np.isfinite(before) & np.isfinite(after)
        changed = np.isfinite(before) != np.isfinite(after)
        drift = np.zeros(len(before))
        drift[live] = np.abs(after[live] - before[live])
        moved = drift > b3.POLICY["anchor_depth_replay_tolerance_m"]
        anchor_report[str(cid)] = dict(measured_pixels=len(before), changed_hit_state=int(changed.sum()),
                                     moved_past_tolerance=int(moved.sum()), max_abs_drift_m=float(drift.max(initial=0.)))
        for i in np.flatnonzero(changed | moved):
            found[(cid, "measured", int(i))] = (rays[i], before[i], after[i])
    interval_report, hard_ok = b2.replay_guard(scene, guard, threads)
    if not hard_ok:
        toler = b2.HARD_REPLAY_TOL_M
        for cid, (rays, before, lo, hi) in guard.items():
            after, _, _ = surface.cast(scene, rays, threads)
            known_good = np.isfinite(before) & (before >= lo - toler) & (before <= hi + toler)
            loses = known_good & (~np.isfinite(after) | (after < lo - toler) | (after > hi + toler))
            earlier = np.isfinite(after) & (after < lo - toler) & (~np.isfinite(before) | (after < before - toler))
            old_error = np.maximum.reduce((lo-before, before-hi, np.zeros(len(lo))))
            new_error = np.maximum.reduce((lo-after, after-hi, np.zeros(len(lo))))
            worse = np.isfinite(before) & np.isfinite(after) & (new_error > old_error + toler)
            lost = np.isfinite(before) & ~np.isfinite(after)
            for i in np.flatnonzero(loses | earlier | worse | lost):
                found[(cid, "finite_interval", int(i))] = (rays[i], before[i], after[i])
    if not hard_ok and not found:
        raise ValueError("Hard interval replay and violation accounting disagree")
    return found, dict(hard_intervals=interval_report, all_original_anchor_pixels=anchor_report,
                       passes_replay=not found)


def plane_pin(ray, tri, axis):
    """Intersect the original calibrated ray with the frozen parent inset plane."""
    denominator = float(ray[3:] @ axis)
    if abs(denominator) < 1.e-9:
        return None, "affected_ray_parallel_to_old_plane"
    depth = float((tri[0] - ray[:3]) @ axis) / denominator
    if not np.isfinite(depth) or depth <= 0.:
        return None, "affected_ray_has_no_forward_old_plane_hit"
    world = ray[:3] + depth * ray[3:]
    weights = b3.barycentric(world[None], tri)
    if not (weights > 1.e-7).all():
        return None, "affected_ray_old_plane_hit_outside_inset"
    return (b3.triangle_uv(weights)[0], world), None


def recover_pins(by_mode, tri, axis, views, known_pins):
    """Map newly failing original rays to shared chart pins with position lineage."""
    out, audit = [], []
    empty = np.empty((0, 2))
    pins = known_pins.copy()
    for name, found in by_mode.items():
        for (cid, kind, index), (ray, before, after) in found.items():
            hit, problem = plane_pin(ray, tri, axis)
            entry = dict(mode=name, source_camera=cid, source_ray_set=kind, source_ray_index=index,
                         world_ray=ray.tolist(), before_m=float(before) if np.isfinite(before) else None,
                         after_m=float(after) if np.isfinite(after) else None)
            if problem:
                audit.append(dict(entry, reason=problem))
                continue
            uv, world = hit
            same = len(pins) and np.linalg.norm(pins - uv, axis=1).min() <= 1.e-8
            projections = {}
            for c, v in views.items():
                pixel, z = b3.project(v["w2c"], v["K"], world[None])
                in_view = bool(np.isfinite(pixel).all() and z[0] > 0.
                               and b2.old.inside(pixel)[0])
                projections[str(c)] = dict(pixel=pixel[0].tolist() if np.isfinite(pixel).all() else None,
                                           optical_depth_m=float(z[0]) if np.isfinite(z[0]) else None,
                                           inside=in_view)
            entry.update(chart_uv=uv.tolist(), world_m=world.tolist(), calibrated_projection=projections,
                         is_additional_measurement=False)
            audit.append(dict(entry, reason="existing_chart_pin" if same else "added_chart_pin"))
            if not same:
                out.append(uv)
                pins = np.concatenate((pins, uv[None]))
    return np.asarray(out) if out else empty, audit


def stable_coefficients(tri, pins, center, outer_ids, n_vertices):
    """Use the baseline 6 mm pivot, the frozen inset, and the original movement cap."""
    freedom = chart.pin_nullspace(pins)
    center_basis = chart.compact_basis(center[None])[0][0]
    candidate = freedom @ (freedom.T @ center_basis)
    gain = float(center_basis @ candidate)
    if gain <= 1.e-9:
        return None, "feedback_pins_exhaust_frozen_pivot"
    topology = b3.topology_for_inset(outer_ids, n_vertices, pins, center)
    if topology is None:
        return None, "feedback_pins_cannot_be_triangulated"
    uv, annulus, children = topology
    triangle_basis = chart.compact_basis(uv)[0]
    controls, method = b3.limit_vertex_motion(
        candidate * (b3.POLICY["target_center_motion_m"] / gain), freedom, center_basis, triangle_basis)
    if controls is None:
        return None, "feedback_infeasible_at_frozen_motion_bound"
    actual = triangle_basis @ controls
    if (abs(actual[3] - b3.POLICY["target_center_motion_m"]) > 1.e-9
            or abs(actual).max() > b3.POLICY["max_vertex_motion_m"] + 1.e-9
            or np.max(np.abs(chart.compact_basis(pins)[0] @ controls), initial=0.) > 1.e-12):
        return None, "feedback_solution_failed_measured_span_or_pin_check"
    return (uv, annulus, children, controls, method), None


def reference_replay(parent, candidate, ref, xyz, face, allowed_triangles, threads):
    px, target = b3.project(ref["w2c"], ref["K"], xyz[None])
    ray = surface.raw_rays(ref, px)
    z0, f0, _ = surface.cast(parent, ray, threads)
    z1, f1, _ = surface.cast(candidate, ray, threads)
    tol = b3.POLICY["probe_recast_tolerance_m"]
    delta = float(z1[0] - z0[0]) if np.isfinite(z0[0]) and np.isfinite(z1[0]) else None
    valid = (b2.old.inside(px)[0] and f0[0] == face
             and (allowed_triangles is None or np.isin(f1[0], allowed_triangles))
             and delta is not None and abs(z1[0] - target[0]) <= tol
             and abs(delta) >= b3.POLICY["minimum_replayed_depth_change_m"])
    return dict(pass_replay=bool(valid), optical_delta_m=delta)


def repair(task, baseline, baseline_folder, mesh, scene, views, guard, book, folder, threads):
    seals = {k: guard_path(baseline_folder / v["file"], v["sha256"]) for k, v in baseline["arms"].items()}
    chart_path = guard_path(baseline_folder / "chart.npz", baseline["chart_sha256"])
    with np.load(chart_path, allow_pickle=False) as archive:
        uv, parent_xyz = archive["uv"], archive["parent_xyz_m"]
        original_pins, axis, coefficients = archive["hard_pins"], archive["axis_world"], archive["positive_controls_m"]
    tri, center = parent_xyz[:3], uv[3]
    base = b3.triangular_chart(tri, uv)
    face = int(baseline["parent_face"])
    outer = np.asarray(mesh.triangles)[face]
    ref = views[int(task["camera"])]
    center_probe = surface.raw_rays(ref, np.asarray(task["uv"])[None])
    z, first, _ = surface.cast(scene, center_probe, threads)
    center_world = center_probe[0, :3] + z[0] * center_probe[0, 3:]
    if (first[0] != face or face != task["center_mesh_face"] or not np.isfinite(center_world).all()
            or np.linalg.norm(center_world - base.xyz[3]) > .0001
            or not np.allclose(base.xyz, parent_xyz, atol=1.e-12, rtol=0.)):
        raise ValueError("Archived B3 chart and the frozen parent no longer correspond")

    findings, meta = {}, dict(task_id=task["task_id"], baseline_chart_sha256=baseline["chart_sha256"],
                            original_pins=len(original_pins), feedback_steps=[])
    meta["frozen_candidate_checks"] = {}
    for name, sign in MODES:
        _, candidate = surface.mesh_scene(seals[name], threads)
        findings[name], seen = violations(candidate, guard, book, threads)
        pivot = chart.deform(base, uv, sign * coefficients, axis).xyz[3]
        seen.update(reference=reference_replay(scene, candidate, ref, pivot, face, None, threads),
                    ply_sha256=baseline["arms"][name]["sha256"], failing_ray_count=len(findings[name]))
        meta["frozen_candidate_checks"][name] = seen
    if not all(row["reference"]["pass_replay"] for row in meta["frozen_candidate_checks"].values()):
        return dict(meta, outcome="frozen_candidate_failed_reference_replay")
    if not any(findings.values()):
        return dict(meta, outcome="frozen_pair_already_passes")

    pins = original_pins.copy()
    for step in range(1, MAX_REPAIRS + 1):
        add, lineage = recover_pins(findings, tri, axis, views, pins)
        record = dict(step=step, added_pin_count=len(add), ray_feedback=lineage)
        meta["feedback_steps"].append(record)
        if any(row["reason"].startswith("affected_ray_") for row in lineage):
            return dict(meta, outcome="unrepresentable_affected_ray")
        if not len(add):
            return dict(meta, outcome="no_new_chart_pin_for_remaining_violation")
        pins = np.concatenate((pins, add))
        proposed, problem = stable_coefficients(tri, pins, center, outer, len(mesh.vertices))
        if problem:
            return dict(meta, outcome=problem)
        refined_uv, annulus, indices, refined_q, method = proposed
        base = b3.triangular_chart(tri, refined_uv)
        step_folder = folder / f"step{step}"
        record.update(control=method, chart_pin_count=len(pins), arms={})
        for name, sign in MODES:
            edited = chart.deform(base, refined_uv, sign * refined_q, axis)
            new_mesh, inner = b3.build_arm(mesh, face, edited.xyz, annulus, indices)
            ply, candidate = b2.write_and_replay(step_folder / name, new_mesh, threads)
            findings[name], state = violations(candidate, guard, book, threads)
            state.update(reference=reference_replay(scene, candidate, ref, edited.xyz[3], face, inner, threads),
                         file=str(ply.relative_to(folder)), sha256=surface.sha(ply),
                         failing_ray_count=len(findings[name]))
            record["arms"][name] = state
        chart_out = step_folder / "chart.npz"
        surface.npz_atomic(chart_out, hard_pins=pins, uv=refined_uv, parent_xyz_m=base.xyz,
                           axis_world=axis, positive_controls_m=refined_q)
        record["chart_sha256"] = surface.sha(chart_out)
        if not all(state["reference"]["pass_replay"] for state in record["arms"].values()):
            return dict(meta, outcome="feedback_pair_failed_reference_replay")
        if not any(findings.values()):
            return dict(meta, outcome="symmetric_measured_mesh_pair_after_feedback")
    return dict(meta, outcome="feedback_budget_exhausted")


def guard_path(path, digest=None):
    checked = census.verify_path(census.ROOT, path)
    return surface.verified(checked, digest) if digest is not None else checked


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("r3", "evidence", "census", "baseline", "out"):
        p.add_argument("--" + x, type=Path, required=True)
    p.add_argument("--scan", type=int, nargs="+", choices=census.SCANS, default=census.SCANS)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    r3, ev, census_root, baseline = map(guard_path, (a.r3, a.evidence, a.census, a.baseline))
    out = census.verify_path(census.ROOT, a.out, strict=False)
    if out.exists() or a.threads < 1 or any(src == out or src in out.parents for src in (r3, ev, census_root, baseline)):
        p.error("Use a fresh independent output folder and positive threads")
    census_manifest = surface.read(guard_path(census_root / "summary.json"))
    out.mkdir(parents=True)
    summary = dict(scope="P0 mesh-only feedback on sealed B3 pairs. Same parent and pivot; original inputs only.",
                   max_feedback_steps=MAX_REPAIRS, baseline_scope=str(baseline), scans={})
    for scan in dict.fromkeys(a.scan):
        mesh_path, views, source_sha = surface.load_input(r3, scan)
        mesh_path = guard_path(mesh_path)
        intervals, finite, evidence_sha = census.read_evidence(ev, scan, source_sha)
        task_record = census_manifest["scans"][str(scan)]
        tasks = surface.read(guard_path(census_root / task_record["path"], task_record["sha256"]))
        archived = surface.read(guard_path(baseline / f"scan{scan}" / "results.json"))
        mesh_sha = surface.sha(mesh_path)
        expected = dict(source_sha256=source_sha, evidence_sha256=evidence_sha, parent_ply_sha256=mesh_sha)
        if (any(record[k] != v for record in (tasks, archived) for k, v in expected.items())
                or archived["task_manifest_sha256"] != task_record["sha256"]):
            raise ValueError("Census, baseline and exact input identities are incompatible")
        lookup = {row["task_id"]: row for row in tasks["strata"]["inter_anchor_shape"]["tasks"]}
        if set(lookup) != {row["task_id"] for row in archived["rows"]}:
            raise ValueError("The recorded B3 rows do not cover the same census tasks")
        eligible = [row for row in archived["rows"] if "arms" in row]
        rows = []
        if eligible:
            mesh, scene = surface.mesh_scene(mesh_path, a.threads)
            guard = b2.captured_guard(scene, intervals, views, finite, a.threads)
            book = b3.collect_anchors(scene, views, intervals, a.threads)
            for row in eligible:
                task = lookup[row["task_id"]]
                identifier = row["task_id"]
                if not identifier.startswith(f"{scan}-inter_anchor_shape-") or not identifier.rsplit("-", 1)[1].isdigit():
                    raise ValueError("Unexpected task identifier")
                folder = out / f"scan{scan}" / identifier
                previous = baseline / f"scan{scan}" / identifier
                result = repair(task, row, previous, mesh, scene, views, guard, book, folder, a.threads)
                surface.put(folder / "result.json", result)
                rows.append(result)
        result_count = sum(row["outcome"] == "symmetric_measured_mesh_pair_after_feedback" for row in rows)
        summary["scans"][str(scan)] = dict(census_shape_tasks=len(lookup), previously_serialized_pairs=len(eligible),
                                           newly_guard_passing_pairs=result_count, outcomes=[r["outcome"] for r in rows])
        surface.put(out / "summary.json", summary)
        print("R5-B3 measured-ray feedback", scan, summary["scans"][str(scan)], flush=True)


if __name__ == "__main__":
    main()

