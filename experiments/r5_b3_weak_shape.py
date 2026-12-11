"""P0 B3 inter-anchor shape pilot on one measured parent face per census task.

Construct two symmetric, actual PLY alternatives. The shape is a sampled shared
chart with a compact analytic seam, frozen measured anchor pins and unchanged
original triangle edges. This experiment touches only the mesh representation.
"""

import argparse
from pathlib import Path

import numpy as np

from . import r5_b2_alternative_mesh as b2
from . import r5_b_census as census
from . import r5_shared_chart as chart


surface = census.surface
project = b2.old.project
POLICY = dict(target_center_motion_m=.006, minimum_replayed_depth_change_m=.005,
              max_vertex_motion_m=.010, anchor_depth_replay_tolerance_m=.0002,
              probe_recast_tolerance_m=.0002, support_grid_side=9,
              reference_plane_tolerance_m=.00005, max_projection_sensitivity=1.e-8)


def barycentric(points, tri):
    delta = np.asarray(points) - tri[0]
    weights = np.linalg.lstsq((tri[1:] - tri[0]).T, delta.T, rcond=None)[0].T
    return np.column_stack((1. - weights.sum(1), weights))


def triangle_uv(weights):
    """Inverse Duffy map on the interior of the triangular inset."""
    u = weights[:, 1]
    return np.column_stack((u, weights[:, 2] / (1. - u)))


def triangular_chart(tri, uv):
    u, v = uv.T
    a, b, c = tri
    xyz = a + u[:, None] * (b - a) + ((1. - u) * v)[:, None] * (c - a)
    du = (b - a) - v[:, None] * (c - a)
    dv = (1. - u)[:, None] * (c - a)
    return chart.SurfaceDifferential(xyz, du, dv)


def collect_anchors(scene, views, intervals, threads):
    """Use each exact measured pixel, including declared side observations."""
    points = {c: [d["anchor_uv"]] for c, d in intervals.items()}
    for data in intervals.values():
        for idx, cid in enumerate(map(int, data["side_ids"])):
            points[cid].append(data["anchor_side_uv"][data["anchor_sides"][:, idx], idx])
    book = {}
    for cid, parts in points.items():
        uv = np.unique(np.concatenate(parts), axis=0)
        if not np.isfinite(uv).all():
            raise ValueError("Invalid sealed anchor coordinates")
        rays = surface.raw_rays(views[cid], uv)
        depth, faces, _ = surface.cast(scene, rays, threads)
        book[cid] = (rays, depth, faces)
    return book


def pins_on_inset(book, face, triangle):
    pins_uvw, cameras = [], []
    for cid, (rays, depth, faces) in book.items():
        take = (faces == face) & np.isfinite(depth)
        xyz = rays[take, :3] + depth[take, None] * rays[take, 3:]
        weights = barycentric(xyz, triangle)
        # Perimeter pins are already guaranteed by the seam. Only strict interior
        # sites add hard rows and vertices; no perimeter subdivision is allowed.
        interior = (weights > 1.e-7).all(axis=1)
        uv = triangle_uv(weights[interior])
        pins_uvw.extend(uv)
        cameras.extend([cid] * len(uv))
    return np.asarray(pins_uvw, dtype=float).reshape(-1, 2), cameras


def physical_support(scene, view, triangle, axis, face, threads):
    t = np.linspace(.08, .92, POLICY["support_grid_side"])
    u, v = np.meshgrid(t, t)
    built = triangular_chart(triangle, np.column_stack((u.ravel(), v.ravel()))).xyz
    pixels, depth = project(view["w2c"], view["K"], built)
    z, first_face, _ = surface.cast(scene, surface.raw_rays(view, pixels), threads)
    if (not b2.old.inside(pixels).all() or not np.all(first_face == face)
            or not np.allclose(z, depth, atol=POLICY["probe_recast_tolerance_m"], rtol=0.)):
        return False
    extent = POLICY["max_vertex_motion_m"] + .001
    for side in (-1., 1.):
        directions = np.broadcast_to(-side * axis, built.shape)
        rays = np.ascontiguousarray(np.c_[built + side * extent * axis, directions], dtype=np.float32)
        hit_t, first_face, _ = surface.cast(scene, rays, threads)
        if not np.all(first_face == face) or not np.allclose(hit_t, extent, atol=.0002, rtol=0.):
            return False
    return True


def add_uv(points, existing):
    """Add samples without introducing coincident vertices in the planar mesh."""
    for uv in points:
        if np.min(np.linalg.norm(np.asarray(existing) - uv, axis=1)) > 1.e-8:
            existing.append(uv)


def topology_for_inset(outer_ids, offset, pinned_uv, center):
    from scipy.spatial import Delaunay, QhullError

    t = np.linspace(.08, .92, POLICY["support_grid_side"])
    iu, iv = np.meshgrid(t, t)
    samples = [np.array(x, dtype=float) for x in ((0., 0.), (1., 0.), (0., 1.), center)]
    add_uv(pinned_uv, samples)
    add_uv(np.c_[iu.ravel(), iv.ravel()], samples)
    uv = np.asarray(samples)
    plane = np.column_stack((uv[:, 0], (1. - uv[:, 0]) * uv[:, 1]))
    try:
        inner = Delaunay(plane).simplices.copy()
    except QhullError:
        return None
    if len(np.unique(inner)) != len(uv):
        return None
    a = plane[inner[:, 1]] - plane[inner[:, 0]]
    b = plane[inner[:, 2]] - plane[inner[:, 0]]
    signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    if np.any(abs(signed) < 1.e-13) or not np.isclose(np.abs(signed).sum(), 1., atol=1.e-9, rtol=0.):
        return None
    reverse = signed < 0.
    inner[reverse] = inner[reverse][:, [0, 2, 1]]
    annulus, _ = b2.arm_topology(outer_ids, tuple(offset + np.arange(3)), offset + 3)
    return uv, annulus, inner + offset


def limit_vertex_motion(coefficient, free, basis_center, vertex_basis):
    """Try the minimum-peak feasible deformation if the L2 control is too large."""
    bound = POLICY["max_vertex_motion_m"]
    if np.max(np.abs(vertex_basis @ coefficient)) <= bound:
        return coefficient, "minimum_l2"
    from scipy.optimize import linprog

    measured = vertex_basis @ free
    count, count_free = measured.shape
    objective = np.r_[np.zeros(count_free), 1.]
    inequalities = np.column_stack((np.concatenate((measured, -measured)), -np.ones(2 * count)))
    equality = np.r_[basis_center @ free, 0.][None]
    result = linprog(objective, A_ub=inequalities, b_ub=np.zeros(2 * count),
                     A_eq=equality, b_eq=[POLICY["target_center_motion_m"]],
                     bounds=[(None, None)] * count_free + [(0., bound)], method="highs")
    if not result.success:
        return None, "minimax_infeasible"
    return free @ result.x[:-1], "minimum_peak_vertex_motion"


def build_arm(mesh, face, inner_xyz, annulus, inner_faces):
    import open3d as o3d

    original_xyz, original_faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    kept = np.ones(len(original_faces), dtype=bool)
    kept[face] = False
    topology = np.concatenate((original_faces[kept], annulus, inner_faces))
    result = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.concatenate((original_xyz, inner_xyz))),
        o3d.utility.Vector3iVector(np.ascontiguousarray(topology, dtype=np.int32)),
    )
    colors = np.asarray(mesh.vertex_colors)
    if len(colors) == len(original_xyz):
        outer = original_faces[face]
        result.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(
            (colors, np.clip(barycentric(inner_xyz, original_xyz[outer]) @ colors[outer], 0., 1.))))
    return result, np.arange(len(inner_faces)) + kept.sum() + len(annulus)


def anchor_depth_replay(scene, book, threads):
    metrics = {}
    ok = True
    for camera, (rays, before, _) in book.items():
        after, _, _ = surface.cast(scene, rays, threads)
        matching = np.isfinite(before) & np.isfinite(after)
        changed = np.isfinite(before) != np.isfinite(after)
        drift = np.abs(after[matching] - before[matching])
        moved = int((drift > POLICY["anchor_depth_replay_tolerance_m"]).sum())
        metrics[str(camera)] = dict(measured_pixels=len(before), changed_hit_state=int(changed.sum()),
                                    moved_past_tolerance=moved, max_abs_drift_m=float(drift.max(initial=0.)))
        ok &= not (changed.any() or moved)
    return metrics, ok


def attempt(task, mesh, scene, views, guard, book, path, threads):
    meta = dict(task_id=task["task_id"], source_camera=int(task["camera"]), census_uv=task["uv"])
    ref = views[meta["source_camera"]]
    center_uv = np.asarray(task["uv"], dtype=float)
    ray = surface.raw_rays(ref, center_uv[None])
    z, face_ids, _ = surface.cast(scene, ray, threads)
    face = int(face_ids[0])
    if not np.isfinite(z[0]) or face < 0 or face != task["center_mesh_face"]:
        return dict(meta, outcome="parent_face_unavailable_or_changed")
    center = (ray[0, :3] + z[0] * ray[0, 3:]).astype(float)
    outer_ids = np.asarray(mesh.triangles)[face]
    outer = np.asarray(mesh.vertices)[outer_ids]
    axis = np.cross(outer[1] - outer[0], outer[2] - outer[0])
    norm = np.linalg.norm(axis)
    if norm < 1.e-12:
        return dict(meta, outcome="degenerate_parent_face")
    axis /= norm
    if abs((center - outer[0]) @ axis) > POLICY["reference_plane_tolerance_m"]:
        return dict(meta, outcome="reference_plane_mismatch")
    initial = b2.inset(outer, center, center, ref, center_uv, center_uv, np.inf)
    if initial is None:
        return dict(meta, outcome="no_conforming_single_face_inset")
    patch = initial[0][:3]
    basis_center = triangle_uv(barycentric(center[None], patch))[0]
    if not physical_support(scene, ref, patch, axis, face, threads):
        return dict(meta, outcome="insufficient_same_face_support_or_depth_clearance")
    pins, cameras = pins_on_inset(book, face, patch)
    free = chart.pin_nullspace(pins)
    measured_chart = triangular_chart(patch, pins)
    ks = np.asarray([views[c]["K"] for c in cameras]).reshape(-1, 3, 3)
    poses = np.asarray([views[c]["w2c"] for c in cameras]).reshape(-1, 4, 4)
    _, j = chart.projection_and_jacobian(measured_chart.xyz, pins, ks, poses, axis)
    weak = chart.weak_directions(j, free, maximum_singular_value=POLICY["max_projection_sensitivity"])
    meta.update(parent_face=face, hard_pin_observations=len(pins), pin_nullity=free.shape[1],
                input_pixel_jacobian_rank_at_declared_tolerance=int((weak.singular_values > POLICY["max_projection_sensitivity"]).sum()),
                max_pinned_projection_response=float(weak.singular_values.max(initial=0.)))
    if meta["max_pinned_projection_response"] > POLICY["max_projection_sensitivity"]:
        return dict(meta, outcome="input_projection_weakness_not_certified")
    center_basis = chart.compact_basis(basis_center[None])[0][0]
    possible = free @ (free.T @ center_basis)
    gain = center_basis @ possible
    if gain <= 1.e-9:
        return dict(meta, outcome="hard_pins_exhaust_center_motion")
    controls = possible * (POLICY["target_center_motion_m"] / gain)
    topology = topology_for_inset(outer_ids, len(mesh.vertices), pins, basis_center)
    if topology is None:
        return dict(meta, outcome="no_conforming_nonzero_area_triangulation")
    uv, annulus, inner_faces = topology
    base = triangular_chart(patch, uv)
    vertex_basis = chart.compact_basis(uv)[0]
    controls, mode = limit_vertex_motion(controls, free, center_basis, vertex_basis)
    meta["shape_control"] = mode
    if controls is None:
        return dict(meta, outcome="candidate_exceeds_declared_motion_bound")
    delta = vertex_basis @ controls
    if (abs(delta).max() > POLICY["max_vertex_motion_m"] + 1.e-9
            or abs(delta[3] - POLICY["target_center_motion_m"]) > 1.e-9):
        return dict(meta, outcome="constrained_shape_solution_failed_check")
    if np.max(np.abs(chart.compact_basis(pins)[0] @ controls), initial=0.) > 1.e-12:
        raise ValueError("Frozen pins no longer constrain the proposed coefficient vector")
    arms = {}
    for label, sign in (("plus", 1.), ("minus", -1.)):
        edited = chart.deform(base, uv, sign * controls, axis)
        new_mesh, children = build_arm(mesh, face, edited.xyz, annulus, inner_faces)
        ply, new_scene = b2.write_and_replay(path / label, new_mesh, threads)
        check, interval_ok = b2.replay_guard(new_scene, guard, threads)
        anchor, pin_ok = anchor_depth_replay(new_scene, book, threads)
        pix, expected = project(ref["w2c"], ref["K"], edited.xyz[[3]])
        probe = surface.raw_rays(ref, pix)
        actual, hits, _ = surface.cast(new_scene, probe, threads)
        before, original_hit, _ = surface.cast(scene, probe, threads)
        valid = (b2.old.inside(pix)[0] and np.isfinite(actual[0]) and np.isfinite(before[0])
                 and original_hit[0] == face and np.isin(hits[0], children)
                 and abs(actual[0] - expected[0]) <= POLICY["probe_recast_tolerance_m"]
                 and abs(actual[0] - before[0]) >= POLICY["minimum_replayed_depth_change_m"])
        arms[label] = dict(file=str(ply.relative_to(path)), sha256=surface.sha(ply),
                           hard_intervals=check, all_original_anchor_pixels=anchor,
                           real_intervals_pass=bool(interval_ok), anchor_replay_pass=bool(pin_ok),
                           reference_probe_pass=bool(valid),
                           reference_optical_depth_change_m=float(actual[0] - before[0])
                           if np.isfinite(actual[0]) and np.isfinite(before[0]) else None)
    accepted = all(row["real_intervals_pass"] and row["anchor_replay_pass"]
                   and row["reference_probe_pass"] for row in arms.values())
    surface.npz_atomic(path / "chart.npz", uv=uv, hard_pins=pins, pin_cameras=np.asarray(cameras),
                       parent_xyz_m=base.xyz, axis_world=axis, positive_controls_m=controls)
    return dict(meta, outcome="symmetric_measured_mesh_pair" if accepted else "serialized_pair_failed_replay",
                arms=arms, chart_sha256=surface.sha(path / "chart.npz"), max_motion_m=float(abs(delta).max()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("r3", "evidence", "census", "out"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--scan", type=int, nargs="+", choices=census.SCANS, default=census.SCANS)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    r3, evidence, census_root = (
        census.verify_path(census.ROOT, path) for path in (a.r3, a.evidence, a.census))
    out = census.verify_path(census.ROOT, a.out, strict=False)
    if out.exists() or a.threads < 1 or any(d in out.parents or d == out for d in (r3, evidence, census_root)):
        p.error("Choose a fresh independent output directory and positive thread count")
    out.mkdir(parents=True)
    manifest = surface.read(census_root / "summary.json")
    summary = dict(policy=POLICY, scope="Single-face fixed-topology mesh-only weak-shape pilot; three inputs, no DA3, no heldout, no P1.", scans={})
    for scan in dict.fromkeys(a.scan):
        parent, views, source_sha = surface.load_input(r3, scan)
        census.verify_path(census.ROOT, parent)
        intervals, finite, evidence_sha = census.read_evidence(evidence, scan, source_sha)
        rec = manifest["scans"][str(scan)]
        task_file = census.verify_path(census.ROOT, census_root / rec["path"])
        frozen = surface.read(surface.verified(task_file, rec["sha256"]))
        if (frozen["source_sha256"], frozen["evidence_sha256"], frozen["parent_ply_sha256"]) != (
                source_sha, evidence_sha, surface.sha(parent)):
            raise ValueError("Census source and mesh do not match the sealed scan")
        tasks = frozen["strata"]["inter_anchor_shape"]["tasks"]
        if len(tasks) > 8:
            raise ValueError("Too many inter-anchor shape tasks for this census stratum")
        mesh, scene = surface.mesh_scene(parent, a.threads)
        guard = b2.captured_guard(scene, intervals, views, finite, a.threads)
        book = collect_anchors(scene, views, intervals, a.threads)
        folder = out / f"scan{scan}"
        rows = []
        for task in tasks:
            task_id = task["task_id"]
            if not task_id.startswith(f"{scan}-inter_anchor_shape-") or not task_id.rsplit("-", 1)[1].isdigit():
                raise ValueError("Unexpected registered task identifier")
            target = folder / task_id
            row = attempt(task, mesh, scene, views, guard, book, target, a.threads)
            surface.put(target / "result.json", row)
            rows.append(row)
        surface.put(folder / "results.json", dict(source_sha256=source_sha, evidence_sha256=evidence_sha,
                    parent_ply_sha256=frozen["parent_ply_sha256"], task_manifest_sha256=rec["sha256"], rows=rows))
        summary["scans"][str(scan)] = dict(tasks=len(rows), serialized_pairs=sum("arms" in row for row in rows),
                    paired_guard_pass=sum(row["outcome"] == "symmetric_measured_mesh_pair" for row in rows))
        surface.put(out / "summary.json", summary)
        print("R5-B3 shape pilot", scan, summary["scans"][str(scan)], flush=True)


if __name__ == "__main__":
    main()

