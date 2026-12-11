"""C4 v2: combine certified local child footprints into reversible connected patches."""

import argparse
import heapq
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import real_anchor_surface as surface
from . import r4_c4_local_mesh as local
from .r4_evidence_intervals import SERVER_ROOT, inside


POLICY = dict(**local.POLICY, max_edit_surface_fraction=0.005, max_edit_area_m2=0.005,
              max_posterior_rounds=3, max_trim_seeds=12,
              component='Shared child-edge connectivity within the same original triangle',
              component_evidence='A child is inside one certified footprint. Multiple camera and track witnesses must fall on the removed component itself.',
              original_child_voxel_footprint='Test the physical and projected distance of all three vertices',
              patch_boundary_membership_tolerance=1.e-5)


@dataclass
class Patch:
    parent: int
    cells: np.ndarray
    rays: frozenset
    area: float
    support: dict


def eligible_cells(points, child, witnesses, protected, views):
    triangles = points[child]
    centers = triangles.mean(1)
    distance_from_center = np.linalg.norm(triangles - centers[:, None], axis=2).max(1)
    largest_edge = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(1)
    eligible = (child >= 3).all(1) & (largest_edge <= POLICY['max_child_edge_m'])
    candidates = np.flatnonzero(eligible)
    if len(protected):
        distance = cKDTree(protected).query(centers[candidates])[0]
        candidates = candidates[distance > distance_from_center[candidates] + POLICY['protection_radius_m']]

    hit_positions = np.asarray([w[3] for w in witnesses])
    nearby = cKDTree(hit_positions).query_ball_point(centers[candidates], POLICY['footprint_m'])
    supported = {}
    for k, neighborhood in zip(candidates, nearby):
        if not neighborhood:
            continue
        tri = triangles[k]
        projections = {}
        covered = False
        for i in neighborhood:
            cid, _, uv, xyz = witnesses[i]
            if np.max(np.linalg.norm(tri - xyz, axis=1)) > POLICY['footprint_m']:
                continue
            if cid not in projections:
                xyz_cam = local.camera_points(views[cid], tri)
                pxw = xyz_cam @ views[cid]['K'].T
                projections[cid] = pxw[:, :2] / pxw[:, 2:3] if np.all(pxw[:, 2] > 0) else None
            pixels = projections[cid]
            if pixels is not None and np.max(np.linalg.norm(pixels - uv, axis=1)) <= POLICY['footprint_px']:
                covered = True
                break
        if not covered:
            continue
        basis = tri[1:] - tri[0]
        offsets = hit_positions[neighborhood] - tri[0]
        coords = offsets @ basis.T @ np.linalg.inv(basis @ basis.T)
        bary = np.c_[1. - coords.sum(1), coords]
        located = (bary >= -POLICY['patch_boundary_membership_tolerance']).all(1)
        supported[int(k)] = {(witnesses[i][0], witnesses[i][1]) for i, yes in zip(neighborhood, located) if yes}
    return supported, dict(interior_small=int(eligible.sum()), after_protection=len(candidates),
                           inside_certified_footprint=len(supported), contains_actual_ray=sum(bool(v) for v in supported.values()))


def adjacency(children, cells):
    edges = defaultdict(list)
    for cid in cells:
        a, b, c = children[cid]
        for s, t in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted((int(s), int(t))))].append(cid)
    neighbors = defaultdict(list)
    for pair in edges.values():
        if len(pair) == 2:
            a, b = pair
            neighbors[a].append(b)
            neighbors[b].append(a)
    return neighbors


def connected_components(children, cells):
    neighbors = adjacency(children, cells)
    unseen = set(cells)
    for first in sorted(cells):
        if first not in unseen:
            continue
        unseen.remove(first)
        visit = [first]
        component = []
        while visit:
            cid = visit.pop()
            component.append(cid)
            for other in neighbors[cid]:
                if other in unseen:
                    unseen.remove(other)
                    visit.append(other)
        yield np.asarray(sorted(component), dtype=np.int64)


def enough(rays):
    return (len({c for c, _ in rays}) >= POLICY['min_views']
            and len({j for _, j in rays}) >= POLICY['min_tracks'])


def compact_patch(patch, points, children, area_cap):
    """Grow from witness cells by spatial distance and never step beyond the area cap."""
    if patch.area <= area_cap:
        return patch
    neighbors = adjacency(children, patch.cells)
    ids = patch.cells.tolist()
    faces = points[children[ids]]
    centroids = dict(zip(ids, faces.mean(1)))
    size = dict(zip(ids, local.areas(faces)))
    seeds = sorted((i for i in ids if patch.support[i]), key=lambda i: (-len(patch.support[i]), size[i], i))
    winners = []
    for seed in seeds[:POLICY['max_trim_seeds']]:
        frontier = [(0.0, seed)]
        queued = {seed}
        kept, rays, spent = [], set(), 0.0
        while frontier:
            _, cell = heapq.heappop(frontier)
            if spent + size[cell] > area_cap:
                continue
            kept.append(cell)
            rays.update(patch.support[cell])
            spent += size[cell]
            for other in neighbors[cell]:
                if other in queued:
                    continue
                queued.add(other)
                delta = centroids[other] - centroids[seed]
                heapq.heappush(frontier, (float(delta @ delta), other))
        if enough(rays):
            winners.append(Patch(patch.parent, np.asarray(sorted(kept)), frozenset(rays), float(spent), patch.support))
    return min(winners, key=lambda p: (-len(p.rays), p.area, tuple(p.cells))) if winners else None


def propose(mesh, views, witnesses, locks, original_area):
    vertices, triangles = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    per_face, protection = defaultdict(list), defaultdict(list)
    for face, cid, track, uv, hit in witnesses:
        per_face[face].append((cid, track, uv, hit))
    for ray, z, faces, _, _ in locks.values():
        for face, hit in zip(faces, ray[:, :3] + z[:, None] * ray[:, 3:]):
            if face in per_face:
                protection[int(face)].append(hit)
    counts = defaultdict(int)
    counts['parent_faces_with_witness'] = len(per_face)
    grids, patches = {}, []
    for face, rays in sorted(per_face.items()):
        if not enough({(cid, track) for cid, track, _, _ in rays}):
            continue
        counts['parent_faces_multiview_multitrack'] += 1
        grid = local.interior_grid(vertices[triangles[face]])
        if grid is None:
            counts['skipped_grid_cap'] += 1
            continue
        weights, children = grid
        points = weights @ vertices[triangles[face]]
        supported, stats = eligible_cells(points, children, rays, np.asarray(protection[face]), views)
        for k, v in stats.items():
            counts[k] += v
        for comp in connected_components(children, supported):
            counts['connected_footprints'] += 1
            actual_rays = frozenset().union(*(supported[k] for k in comp))
            if not enough(actual_rays):
                continue
            counts['components_with_two_views_and_tracks'] += 1
            area = float(local.areas(points[children[comp]]).sum())
            patches.append(Patch(face, comp, actual_rays, area, supported))
            grids[face] = weights, points, children
    budget = min(POLICY['max_edit_area_m2'], original_area * POLICY['max_edit_surface_fraction'])
    chosen, spent = [], 0.0
    for p in sorted(patches, key=lambda p: (-len(p.rays), p.area, p.parent, int(p.cells[0]))):
        _, points, children = grids[p.parent]
        fitted = compact_patch(p, points, children, budget - spent) if p.area > 0.0 else None
        if fitted is None:
            counts['components_above_remaining_area_budget'] += 1
            continue
        if len(fitted.cells) < len(p.cells):
            counts['components_trimmed_to_area_budget'] += 1
        chosen.append(fitted)
        spent += fitted.area
    counts['components_eligible_before_posterior'] = len(chosen)
    return grids, chosen, dict(counts), budget


def reviewed_geometry(mesh, grids, patches, brackets, locks, threads):
    import open3d as o3d

    rays_by_cam = {cid: {int(track): row for row, track in enumerate(brackets[cid][3])}
                   for cid in local.surface.VIEWS}
    review = []
    for _ in range(POLICY['max_posterior_rounds']):
        if not patches:
            break
        selected = defaultdict(list)
        for p in patches:
            selected[p.parent].extend(p.cells.tolist())
        decisions = {}
        for parent, cells in selected.items():
            weights, points, child = grids[parent]
            keep = np.ones(len(child), dtype=bool)
            keep[cells] = False
            decisions[parent] = weights, points, child, keep
        trial = local.compose(mesh, decisions)
        scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(trial[0]))
        checked = {}
        for cid in local.surface.VIEWS:
            ray, _, _, lo, hi = locks[cid]
            z, _, _ = surface.cast(scene, ray, threads)
            checked[str(cid)] = dict(protected=len(ray), violated=int((~local.in_interval(z, lo, hi)).sum()))
        if any(row['violated'] for row in checked.values()):
            review.append(dict(protected=checked, action='rollback_all_protection_violation'))
            break
        good, outcomes = [], []
        for p in patches:
            resolved = set()
            for cid in local.surface.VIEWS:
                rows = [rays_by_cam[cid][j] for cam, j in sorted(p.rays) if cam == cid]
                ray, lo, hi, tracks, orig = brackets[cid]
                z, _, _ = surface.cast(scene, ray[rows], threads)
                for row in np.asarray(rows, dtype=int)[local.in_interval(z, lo[rows], hi[rows])]:
                    if orig[row] != p.parent:
                        raise ValueError('Component ray came from a different parent triangle')
                    resolved.add((cid, int(tracks[row])))
            accepted = enough(resolved)
            outcomes.append(dict(parent_triangle=p.parent, removed_area_m2=p.area, child_count=len(p.cells),
                                 tested_rays=[list(pair) for pair in sorted(p.rays)],
                                 interval_hits=[list(pair) for pair in sorted(resolved)], accepted=accepted))
            if accepted:
                good.append(p)
        review.append(dict(protected=checked, patches=outcomes))
        if len(good) == len(patches):
            return trial, patches, review
        patches = good
    return None, [], review


def run(r3, evidence, out, scan, allowed, threads):
    import open3d as o3d

    started = time.monotonic()
    mesh_path, mesh_sha, views, intervals, source, interval_sha = local.load_frozen(r3, evidence, scan, allowed)
    folder = (out / f'scan{scan}').resolve()
    if out not in folder.parents:
        raise ValueError('Scene directory escapes experiment output')
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(input_manifest_sha256=source, evidence_sha256=interval_sha,
                    script_sha256=surface.sha(Path(__file__)), v1_sha256=surface.sha(Path(local.__file__)), policy=POLICY)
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
    trial, accepted, review = reviewed_geometry(mesh, grids, patches, brackets, locks, threads)
    if trial is None:
        edited_sha = surface.write_arm(mesh, mesh_path, folder, np.zeros(n, dtype=bool))
        parent = np.arange(n, dtype=np.int64)
        removed, removed_parent = np.empty((0, 3, 3)), np.empty(0, dtype=np.int64)
    else:
        edited, parent, removed, removed_parent = trial
        part = folder / 'mesh.partial.ply'
        part.unlink(missing_ok=True)
        if not o3d.io.write_triangle_mesh(str(part), edited):
            raise RuntimeError('Failed to write mesh')
        check = o3d.io.read_triangle_mesh(str(part))
        if (not np.array_equal(np.asarray(check.vertices), np.asarray(edited.vertices))
                or not np.array_equal(np.asarray(check.triangles), np.asarray(edited.triangles))):
            raise ValueError('PLY roundtrip changed geometry or face order')
        part.replace(folder / 'mesh.ply')
        edited_sha = surface.sha(folder / 'mesh.ply')
    provenance = folder / 'face_provenance.npz'
    surface.npz_atomic(provenance, parent_triangle_id=parent, removed_child_xyz_m=removed,
                       removed_child_parent_triangle_id=removed_parent)
    result = dict(scan=scan, identity=identity, parent_mesh_path=str(mesh_path), parent_mesh_sha256=mesh_sha,
                  edited_mesh_sha256=edited_sha, provenance_sha256=surface.sha(provenance),
                  action='edit' if accepted else 'rollback' if patches else 'abstain', original_area_m2=original_area,
                  edit_area_cap_m2=budget, removed_area_m2=float(local.areas(removed).sum()), removed_children=len(removed),
                  source_triangles=n, output_triangles=len(parent), accepted_components=len(accepted),
                  observations=observations, funnel=funnel, trial_review=review,
                  elapsed_seconds=time.monotonic()-started)
    surface.put(manifest, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('r3', 'evidence', 'out'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--allowed-root', type=Path, default=SERVER_ROOT)
    p.add_argument('--scan', type=int, nargs='+', choices=surface.DEV, default=surface.DEV)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    allowed = a.allowed_root.resolve(strict=True)
    r3, e = inside(a.r3, allowed), inside(a.evidence, allowed)
    out = a.out.resolve()
    if (allowed not in out.parents or any(x == out or x in out.parents for x in (r3,e))
            or a.threads < 1 or len(set(a.scan)) != len(a.scan)):
        p.error('Use a distinct directory inside the experiment root, distinct scans, and positive threads')
    for n in a.scan:
        x = run(r3, e, out, n, allowed, a.threads)
        print(f'C4-v2 scan{n} {x["action"]}: components={x["accepted_components"]} '
              f'children={x["removed_children"]} area_m2={x["removed_area_m2"]:.8g}; {x["funnel"]}', flush=True)


if __name__ == '__main__':
    main()

