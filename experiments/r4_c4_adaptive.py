"""C4 ablation with witness-centred tessellation and frozen v2 acceptance rules."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from . import real_anchor_surface as surface
from . import r4_c4_connected_patch as v2
from . import r4_c4_local_mesh as local
from .r4_evidence_intervals import SERVER_ROOT, inside


POLICY = dict(v2.POLICY,
              adaptive_grid='Witness-centred planar rings, Delaunay interior and original three perimeter vertices',
              adaptive_rings=[[.18, 3], [.43, 6], [.70, 12], [.95, 18]],
              grid_plane_tolerance_m=5.e-5,
              grid_min_ring_radius_m=.0001,
              grid_quantisation_m=1.e-7)


def adaptive_grid(triangle, rays, views):
    """Only generate points supported by a real witness and the parent plane."""
    edges = np.linalg.norm(triangle - np.roll(triangle, 1, axis=0), axis=1)
    divisions = max(4, int(np.ceil(edges.max() / POLICY['target_grid_edge_m'])))
    if divisions > POLICY['max_grid_divisions']:
        return None, dict(skipped_grid_cap=1)
    u, w = triangle[1:] - triangle[0]
    normal = np.cross(u, w)
    area2 = np.linalg.norm(normal)
    if area2 <= 1.e-10:
        return None, dict(degenerate_parent=1)
    unit_u = u / np.linalg.norm(u)
    axis = np.stack((unit_u, np.cross(normal / area2, unit_u)))
    boundary = (triangle - triangle[0]) @ axis.T
    convert = np.linalg.inv(boundary[1:])
    altitudes = area2 / np.roll(edges, 1)
    offsets = np.asarray([ray[3] for ray in rays]) - triangle[0]
    centers = offsets @ axis.T
    coefficients = centers @ convert
    bary = np.c_[1. - coefficients.sum(1), coefficients]
    plane_error = np.abs(offsets @ (normal / area2))
    in_radius = (bary * altitudes).min(axis=1)
    permitted = (in_radius > POLICY['grid_min_ring_radius_m']) & (plane_error <= POLICY['grid_plane_tolerance_m'])
    counters = dict(witnesses_on_interior=int(permitted.sum()), witnesses_at_edge_or_off_plane=int((~permitted).sum()))
    points = []
    for index in np.flatnonzero(permitted):
        cid, track, pixel, parent_hit = rays[index]
        center = centers[index]
        radius = min(.95 * in_radius[index], .95 * POLICY['footprint_m'])
        phase = (float((cid * 7 + track * 3) % 11) + .5) * np.pi / 37.
        # Do not use the witness as a triangulation vertex. A ray on the
        # resulting vertex could still hit a retained neighbouring triangle.
        pieces = []
        for fraction, n in POLICY['adaptive_rings']:
            angle = phase + np.arange(n) * (2. * np.pi / n)
            direction = np.column_stack((np.cos(angle), np.sin(angle)))
            pieces.append(fraction * direction)
        ring = np.concatenate(pieces)
        while radius >= POLICY['grid_min_ring_radius_m']:
            samples = center + radius * ring
            world = triangle[0] + samples @ axis
            in_front = (local.camera_points(views[cid], world)[:, 2] > 0).all()
            physical = np.linalg.norm(world - parent_hit, axis=1).max() <= POLICY['footprint_m']
            if (in_front and physical and np.linalg.norm(local.projected(views[cid], world) - pixel, axis=1).max()
                    <= POLICY['footprint_px']):
                points.append(samples)
                break
            radius *= .5
    counters['witnesses_with_stencil'] = len(points)
    if not points:
        return None, counters
    samples = np.concatenate(points)
    quantum = POLICY['grid_quantisation_m']
    valid = cKDTree(centers[permitted]).query(samples)[0] > quantum
    sites = samples[valid]
    _, indices = np.unique(np.rint(sites / quantum).astype(np.int64), axis=0, return_index=True)
    sites = sites[np.sort(indices)]
    # Match the maximum number of points possible under the v2 cap.
    n = POLICY['max_grid_divisions']
    if len(sites) > (n - 1) * (n - 2) // 2:
        return None, dict(**counters, skipped_site_cap=1)
    counters['added_stencil_vertices'] = len(sites)
    uv = np.concatenate((boundary, sites))
    uv_weights = sites @ convert
    weights = np.concatenate((np.eye(3), np.c_[1. - uv_weights.sum(1), uv_weights]))
    if (weights[3:] <= 0).any() or len(uv) == 3:
        return None, dict(**counters, invalid_interior_sites=1)
    try:
        child = Delaunay(uv).simplices.copy()
    except QhullError:
        return None, dict(**counters, delaunay_failure=1)
    cells = uv[child]
    ab, ac = cells[:, 1] - cells[:, 0], cells[:, 2] - cells[:, 0]
    cross = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    child[cross < 0] = child[cross < 0][:, [0, 2, 1]]
    edges = np.sort(np.concatenate((child[:, (0, 1)], child[:, (1, 2)], child[:, (0, 2)])), axis=1)
    edge, times = np.unique(edges, axis=0, return_counts=True)
    actual_boundary = {tuple(x) for x in edge[times == 1].tolist()}
    if (not (times <= 2).all() or actual_boundary != {(0, 1), (0, 2), (1, 2)}
            or len(np.unique(child)) != len(uv) or np.any(abs(cross) <= 1.e-15 * area2)
            or not np.isclose(abs(cross).sum(), area2, rtol=1.e-9, atol=1.e-12)):
        return None, dict(**counters, cavity_geometry_check_failed=1)
    return (weights, child), counters


def propose(mesh, views, witnesses, locks, original_area):
    vertices, triangles = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    per_face, protected = defaultdict(list), defaultdict(list)
    for face, cid, track, uv, hit in witnesses:
        per_face[face].append((cid, track, uv, hit))
    for ray, depth, faces, _, _ in locks.values():
        for face, hit in zip(faces, ray[:, :3] + depth[:, None] * ray[:, 3:]):
            if face in per_face:
                protected[int(face)].append(hit)
    counts = Counter(parent_faces_with_witness=len(per_face))
    grids, patches = {}, []
    for face, rays in sorted(per_face.items()):
        if not v2.enough({(cid, track) for cid, track, _, _ in rays}):
            continue
        counts['parent_faces_multiview_multitrack'] += 1
        original = vertices[triangles[face]]
        grid, events = adaptive_grid(original, rays, views)
        counts.update(events)
        if grid is None:
            continue
        weights, children = grid
        points = weights @ original
        supported, stats = v2.eligible_cells(points, children, rays, np.asarray(protected[face]), views)
        counts.update(stats)
        for comp in v2.connected_components(children, supported):
            counts['connected_footprints'] += 1
            actual = frozenset().union(*(supported[k] for k in comp))
            if not v2.enough(actual):
                continue
            counts['components_with_two_views_and_tracks'] += 1
            patches.append(v2.Patch(face, comp, actual, float(local.areas(points[children[comp]]).sum()), supported))
            grids[face] = weights, points, children
    budget = min(v2.POLICY['max_edit_area_m2'], original_area * v2.POLICY['max_edit_surface_fraction'])
    chosen, spent = [], 0.
    for patch in sorted(patches, key=lambda x: (-len(x.rays), x.area, x.parent, int(x.cells[0]))):
        _, points, children = grids[patch.parent]
        fit = v2.compact_patch(patch, points, children, budget - spent) if patch.area > 0 else None
        if fit is None:
            counts['components_above_remaining_area_budget'] += 1
            continue
        counts['components_trimmed_to_area_budget'] += len(fit.cells) < len(patch.cells)
        chosen.append(fit)
        spent += fit.area
    counts['components_eligible_before_posterior'] = len(chosen)
    return grids, chosen, dict(counts), budget


def run(r3, evidence, out, scan, allowed, threads):
    import open3d as o3d

    started = time.monotonic()
    mesh_path, mesh_sha, views, intervals, source, interval_sha = local.load_frozen(r3, evidence, scan, allowed)
    folder = (out / f'scan{scan}').resolve()
    if out not in folder.parents:
        raise ValueError('Scene directory escapes experiment output')
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(input_manifest_sha256=source, evidence_sha256=interval_sha,
                    script_sha256=surface.sha(Path(__file__)), v1_sha256=surface.sha(Path(local.__file__)),
                    v2_sha256=surface.sha(Path(v2.__file__)), policy=POLICY)
    manifest = folder / 'manifest.json'
    if manifest.exists():
        saved = surface.read(inside(manifest, allowed))
        if saved['identity'] != identity or saved['parent_mesh_sha256'] != mesh_sha:
            raise ValueError('Output already belongs to another protocol or input')
        surface.verified(inside(folder / 'mesh.ply', allowed), saved['edited_mesh_sha256'])
        surface.verified(inside(folder / 'face_provenance.npz', allowed), saved['provenance_sha256'])
        return saved
    mesh, scene = surface.mesh_scene(mesh_path, threads)
    n = len(mesh.triangles)
    origins, vertices = np.asarray(mesh.triangles), np.asarray(mesh.vertices)
    original_area = float(sum(local.areas(vertices[origins[z:z+65536]]).sum() for z in range(0, n, 65536)))
    witnesses, brackets, locks, observations = local.observe(scene, views, intervals, threads)
    grids, patches, funnel, budget = propose(mesh, views, witnesses, locks, original_area)
    trial, accepted, review = v2.reviewed_geometry(mesh, grids, patches, brackets, locks, threads)
    if trial is None:
        edited_sha = surface.write_arm(mesh, mesh_path, folder, np.zeros(n, dtype=bool))
        parent = np.arange(n, dtype=np.int64)
        removed, removed_parent = np.empty((0, 3, 3)), np.empty(0, dtype=np.int64)
    else:
        edited, parent, removed, removed_parent = trial
        part = folder / 'mesh.partial.ply'
        part.unlink(missing_ok=True)
        if not o3d.io.write_triangle_mesh(str(part), edited):
            raise RuntimeError('Failed to write adaptive crop')
        check = o3d.io.read_triangle_mesh(str(part))
        if (not np.array_equal(np.asarray(check.vertices), np.asarray(edited.vertices))
                or not np.array_equal(np.asarray(check.triangles), np.asarray(edited.triangles))):
            raise ValueError('PLY roundtrip changed geometry or face order')
        part.replace(folder / 'mesh.ply')
        edited_sha = surface.sha(folder / 'mesh.ply')
    provenance = folder / 'face_provenance.npz'
    surface.npz_atomic(provenance, parent_triangle_id=parent, removed_child_xyz_m=removed,
                       removed_child_parent_triangle_id=removed_parent)
    saved = dict(scan=scan, identity=identity, parent_mesh_path=str(mesh_path), parent_mesh_sha256=mesh_sha,
                 edited_mesh_sha256=edited_sha, provenance_sha256=surface.sha(provenance),
                 action='edit' if accepted else 'rollback' if patches else 'abstain', original_area_m2=original_area,
                 edit_area_cap_m2=budget, removed_area_m2=float(local.areas(removed).sum()), removed_children=len(removed),
                 source_triangles=n, output_triangles=len(parent), accepted_components=len(accepted),
                 observations=observations, funnel=funnel, trial_review=review, elapsed_seconds=time.monotonic()-started)
    surface.put(manifest, saved)
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('r3', 'evidence', 'out'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--allowed-root', type=Path, default=SERVER_ROOT)
    p.add_argument('--scan', nargs='+', choices=surface.DEV, type=int, default=surface.DEV)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    allowed = a.allowed_root.resolve(strict=True)
    r3, e = inside(a.r3, allowed), inside(a.evidence, allowed)
    out = a.out.resolve()
    if (allowed not in out.parents or any(x == out or x in out.parents for x in (r3, e))
            or a.threads < 1 or len(set(a.scan)) != len(a.scan)):
        p.error('Use a separate output directory, unique scans and positive threads')
    for scan in a.scan:
        x = run(r3, e, out, scan, allowed, a.threads)
        print(f'C4 adaptive scan{scan} {x["action"]}: components={x["accepted_components"]} '
              f'children={x["removed_children"]} area_m2={x["removed_area_m2"]:.8g}; {x["funnel"]}', flush=True)


if __name__ == '__main__':
    main()

