"""C4 pilot: remove only witnessed interior microtriangles of an existing occluder."""

import argparse
import time
from pathlib import Path

import numpy as np

from . import real_anchor_surface as surface
from .r4_evidence_intervals import SERVER_ROOT, STATUS, camera_ray_intervals, inside


REFERENCE = 25
POLICY = dict(
    views=list(surface.VIEWS), reference=REFERENCE, required_track_sides=2,
    min_gap_m=0.020, depth_tolerance_m=0.005, duplicate_layer_tolerance_m=0.0001,
    min_alpha=0.5, raster_projection_tolerance_px=1.25, footprint_px=3.0,
    footprint_m=0.012, max_child_edge_m=0.010, target_grid_edge_m=0.006,
    max_grid_divisions=180, protection_radius_m=0.002, min_tracks=2, min_views=2,
    source='Three sealed input views and their fitted Gaussian renders. No held-out data.',
    geometry='Existing second mesh hit only; split with no new boundary vertices; remove supported interior children.',
)


def load_frozen(r3, evidence, scan, allowed):
    folder = r3 / 'inputs' / f'scan{scan}'
    raw = surface.read(inside(folder / 'inputs.json', allowed))
    if raw['scan'] != scan or tuple(sorted(map(int, raw['views']))) != surface.VIEWS:
        raise ValueError('Wrong frozen R3 input identity')
    for path in [raw['mesh'], *(f['file'] for f in raw['views'].values())]:
        inside(surface.source_path(folder, path), allowed)
    mesh, gviews, digest = surface.load_input(r3, scan)
    summary_path = inside(evidence / 'evidence_intervals.json', allowed)
    index = surface.read(summary_path)
    rec = index['scans'][str(scan)]
    path = surface.verified(inside(evidence / rec['file'], allowed), rec['sha256'])
    sealed = surface.read(path)
    expected_hashes = {key: entry['sha256'] for key, entry in raw['views'].items()}
    if (sealed['identity']['manifest_sha256'] != digest
            or sealed['identity']['R3_view_hashes'] != expected_hashes or index['status_codes'] != STATUS):
        raise ValueError('Intervals do not trace to the sealed R3 camera and mesh input')
    slices = {}
    for cid, view in gviews.items():
        item = sealed['views'][str(cid)]
        data_path = surface.verified(inside(path.parent / item['file'], allowed), item['sha256'])
        with np.load(data_path, allow_pickle=False) as f:
            arr = {key: f[key] for key in f.files}
        for key in ('K', 'w2c', 'anchor_uv', 'anchor_z_m', 'anchor_xyz_world_m', 'anchor_sides',
                    'side_ids', 'anchor_side_uv'):
            if not np.array_equal(arr[key], view[key], equal_nan=True):
                raise ValueError(f'Sealed interval archived a different {key}')
        nrows = len(view['anchor_uv'])
        if (int(arr['reference_camera']) != cid
                or not np.array_equal(arr['anchor_row_id'], np.arange(nrows))
                or any(arr[k].shape != (nrows,) for k in ('status', 'lower_z_m', 'upper_z_m'))):
            raise ValueError('Unexpected real interval dimensions or row IDs')
        finite = arr['status'] == STATUS['finite']
        if np.any(~np.isfinite(arr['lower_z_m'][finite]) | ~np.isfinite(arr['upper_z_m'][finite])
                  | (arr['lower_z_m'][finite] > arr['upper_z_m'][finite])):
            raise ValueError('Invalid finite interval')
        slices[cid] = arr
    return mesh, raw['mesh_sha256'], gviews, slices, digest, rec['sha256']


def in_interval(z, lo, hi):
    tol = POLICY['depth_tolerance_m']
    return np.isfinite(z) & (z > 0) & (z >= lo - tol) & (z <= hi + tol)


def subsequent_depth(scene, rays, front, threads):
    import open3d as o3d

    second = np.full(len(rays), np.inf)
    if len(rays):
        intersections = scene.list_intersections(o3d.core.Tensor(rays), nthreads=threads)
        hits = intersections['t_hit'].numpy()
        groups = intersections['ray_ids'].numpy().astype(np.int64)
        gap = POLICY['duplicate_layer_tolerance_m']
        use = np.isfinite(hits) & (hits > front[groups] + gap)
        np.minimum.at(second, groups[use], hits[use])
    return second


def camera_points(view, xyz):
    return xyz @ view['w2c'][:3, :3].T + view['w2c'][:3, 3]


def projected(view, xyz):
    plane = camera_points(view, xyz) @ view['K'].T
    with np.errstate(divide='ignore', invalid='ignore'):
        return plane[..., :2] / plane[..., 2:3]


def check_gaussian(scene, view, uv, face, z, lo, hi, threads):
    allowed = np.zeros(len(uv), dtype=bool)
    px = np.rint(uv).astype(np.int64)
    inside = np.flatnonzero((px >= 0).all(1) & (px < 256).all(1))
    x, y = px[inside].T
    alpha, median, rr = view['alpha'][y, x], view['median_m'][y, x], view['raster_rays'][y, x]
    good = (view['mapped_valid'][y, x] & np.isfinite(alpha) & (alpha >= POLICY['min_alpha'])
            & (alpha <= 1.00001) & in_interval(median, lo[inside], hi[inside])
            & np.isfinite(rr).all(1))
    target = inside[good]
    rr, median = rr[good], median[good]
    hit, same, _ = surface.cast(scene, rr, threads)
    e = view['w2c'][2]
    frac = rr[:, 3:] @ e[:3]
    origin = rr[:, :3] @ e[:3] + e[3]
    zhit = hit * frac + origin
    with np.errstate(divide='ignore', invalid='ignore'):
        xyz = rr[:, :3] + ((median - origin) / frac)[:, None] * rr[:, 3:]
    delta = np.linalg.norm(projected(view, xyz) - uv[target], axis=1)
    allowed[target] = ((frac > 0) & (same == face[target]) & np.isfinite(delta)
                       & (delta <= POLICY['raster_projection_tolerance_px'])
                       & (np.abs(zhit - z[target]) <= POLICY['depth_tolerance_m'])
                       & (median - zhit >= POLICY['min_gap_m']))
    return allowed


def observe(scene, views, sealed, threads):
    witnesses, brackets, locks, counts = [], {}, {}, {}
    anchor = sealed[REFERENCE]
    eligible = ((anchor['status'] == STATUS['finite']) & anchor['anchor_sides'].all(1))
    rows = anchor['anchor_row_id'][eligible]
    pixels = {REFERENCE: anchor['anchor_uv'][eligible]}
    pixels.update({int(cid): anchor['anchor_side_uv'][eligible, i] for i, cid in enumerate(anchor['side_ids'])})
    for cid, view in views.items():
        src = sealed[cid]
        rays = surface.raw_rays(view, src['anchor_uv'])
        z, ids, _ = surface.cast(scene, rays, threads)
        protects = ((src['status'] == STATUS['finite']) & (ids >= 0)
                    & in_interval(z, src['lower_z_m'], src['upper_z_m']))
        locks[cid] = (rays[protects], z[protects], ids[protects],
                      src['lower_z_m'][protects], src['upper_z_m'][protects])
        uv = pixels[cid]
        if cid == REFERENCE:
            lo, hi = anchor['lower_z_m'][eligible], anchor['upper_z_m'][eligible]
        else:
            sides = [i for i in surface.VIEWS if i != cid]
            side_uv = np.stack([pixels[i] for i in sides], axis=1)
            record = dict(K=view['K'], w2c=view['w2c'], anchor_uv=uv,
                          anchor_sides=np.ones((len(uv), 2), dtype=bool), anchor_side_uv=side_uv,
                          anchor_xyz_world_m=anchor['anchor_xyz_world_m'][eligible])
            extent = camera_ray_intervals(record, [views[i] for i in sides])
            lo, hi = extent['lower_z_m'], extent['upper_z_m']
        ray = surface.raw_rays(view, uv)
        z, face, _ = surface.cast(scene, ray, threads)
        nearer = (face >= 0) & np.isfinite(lo) & np.isfinite(hi) & (lo - z >= POLICY['min_gap_m'])
        j = np.flatnonzero(nearer)
        back = subsequent_depth(scene, ray[j], z[j], threads)
        k = j[in_interval(back, lo[j], hi[j])]
        okay = check_gaussian(scene, view, uv[k], face[k], z[k], lo[k], hi[k], threads)
        k = k[okay]
        xyz = ray[k, :3] + z[k, None] * ray[k, 3:]
        witnesses.extend((int(face[t]), cid, int(rows[t]), uv[t], point) for t, point in zip(k, xyz))
        brackets[cid] = (ray[k], lo[k], hi[k], rows[k], face[k])
        counts[str(cid)] = dict(both_side_tracks=len(rows), mesh_nearer=int(nearer.sum()),
                                second_layer_agrees=int(in_interval(back, lo[j], hi[j]).sum()),
                                gaussian_corroborated=len(k), protected=len(locks[cid][0]))
    return witnesses, brackets, locks, counts


def interior_grid(triangle):
    from scipy.spatial import Delaunay

    edges = np.linalg.norm(triangle - np.roll(triangle, -1, axis=0), axis=1)
    divisions = max(4, int(np.ceil(edges.max() / POLICY['target_grid_edge_m'])))
    if divisions > POLICY['max_grid_divisions']:
        return None
    uv = np.array([(0., 0.), (1., 0.), (0., 1.)]
                  + [(i / divisions, j / divisions) for i in range(1, divisions - 1)
                     for j in range(1, divisions - i)])
    weights = np.c_[1. - uv.sum(1), uv]
    faces = Delaunay(uv).simplices.copy()
    points = uv[faces]
    ab, ac = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    flipped = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0] < 0
    faces[flipped] = faces[flipped][:, [0, 2, 1]]
    return weights, faces


def choose_children(xyz, child, witnesses, protected, views):
    """Keep the original perimeter and protect observed subareas of the face."""
    from scipy.spatial import cKDTree

    tri = xyz[child]
    edge = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2).max(1)
    interior = (child >= 3).all(1) & (edge <= POLICY['max_child_edge_m'])
    centers = tri.mean(1)
    radius = np.linalg.norm(tri - centers[:, None, :], axis=2).max(1)
    keep = np.ones(len(child), dtype=bool)
    candidate = np.flatnonzero(interior)
    if len(protected):
        distance = cKDTree(protected).query(centers[candidate])[0]
        candidate = candidate[distance > radius[candidate] + POLICY['protection_radius_m']]
    hit_cloud = cKDTree([w[3] for w in witnesses])
    neighborhoods = hit_cloud.query_ball_point(centers[candidate], POLICY['footprint_m'])
    for k, neighborhood in zip(candidate, neighborhoods):
        if len(neighborhood) < POLICY['min_tracks']:
            continue
        camera_ids, track_ids = set(), set()
        for idx in neighborhood:
            cid, track, uv, hit = witnesses[idx]
            if np.linalg.norm(tri[k] - hit, axis=1).max() > POLICY['footprint_m']:
                continue
            if np.any(camera_points(views[cid], tri[k])[:, 2] <= 0):
                continue
            if np.linalg.norm(projected(views[cid], tri[k]) - uv, axis=1).max() <= POLICY['footprint_px']:
                camera_ids.add(cid)
                track_ids.add(track)
        keep[k] = len(camera_ids) < POLICY['min_views'] or len(track_ids) < POLICY['min_tracks']
    return keep


def areas(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def propose(mesh, views, witnesses, locks):
    vertices, triangles = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    per_face = {}
    for face, cid, track, uv, hit in witnesses:
        per_face.setdefault(face, []).append((cid, track, uv, hit))
    protections = {}
    for ray, z, ids, _, _ in locks.values():
        hits = ray[:, :3] + z[:, None] * ray[:, 3:]
        for face, hit in zip(ids, hits):
            if face in per_face:
                protections.setdefault(int(face), []).append(hit)
    decisions = {}
    counts = dict(parent_faces_with_witness=len(per_face), parent_faces_multiview_multitrack=0,
                  skipped_grid_cap=0, changed_parent_faces=0)
    for face, local in sorted(per_face.items()):
        if (len({t[0] for t in local}) < POLICY['min_views']
                or len({t[1] for t in local}) < POLICY['min_tracks']):
            continue
        counts['parent_faces_multiview_multitrack'] += 1
        grid = interior_grid(vertices[triangles[face]])
        if grid is None:
            counts['skipped_grid_cap'] += 1
            continue
        weight, child = grid
        xyz = weight @ vertices[triangles[face]]
        keep = choose_children(xyz, child, local, np.asarray(protections.get(face, [])), views)
        if not keep.all():
            decisions[face] = (weight, xyz, child, keep)
    counts['changed_parent_faces'] = len(decisions)
    return decisions, counts


def compose(mesh, decisions):
    import open3d as o3d

    original_vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    selected = np.ones(len(faces), dtype=bool)
    selected[list(decisions)] = False
    v, t, parents = [original_vertices], [faces[selected]], [np.flatnonzero(selected)]
    colors, normals, removed, removed_parent = [], [], [], []
    mc, mn = np.asarray(mesh.vertex_colors), np.asarray(mesh.vertex_normals)
    if mesh.has_vertex_colors():
        colors.append(mc)
    if mesh.has_vertex_normals():
        normals.append(mn)
    vertex_count = len(original_vertices)
    for face, (weights, points, child, retain) in sorted(decisions.items()):
        reference = faces[face]
        mapping = np.r_[reference, np.arange(vertex_count, vertex_count + len(points) - 3)]
        vertex_count += len(points) - 3
        v.append(points[3:])
        t.append(mapping[child[retain]])
        parents.append(np.full(int(retain.sum()), face, dtype=np.int64))
        removed.append(points[child[~retain]])
        removed_parent.append(np.full(int((~retain).sum()), face, dtype=np.int64))
        if len(colors):
            colors.append(weights[3:] @ mc[reference])
        if len(normals):
            ns = weights[3:] @ mn[reference]
            normals.append(ns / np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-12))
    result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate(v)),
                                       o3d.utility.Vector3iVector(np.concatenate(t).astype(np.int32)))
    if len(colors):
        result.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(colors))
    if len(normals):
        result.vertex_normals = o3d.utility.Vector3dVector(np.concatenate(normals))
    return result, np.concatenate(parents), np.concatenate(removed), np.concatenate(removed_parent)


def check_trial(mesh, locks, witnesses, edited_faces, threads):
    import open3d as o3d

    ray_cast = o3d.t.geometry.RaycastingScene(nthreads=threads)
    ray_cast.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    damaged, retained = 0, {}
    distinct_ids, distinct_views = set(), set()
    for cid in surface.VIEWS:
        ray, old, _, lo, hi = locks[cid]
        z, _, _ = surface.cast(ray_cast, ray, threads)
        retained[str(cid)] = dict(protected=len(z), missing=int((~np.isfinite(z)).sum()),
                                  changed=int((~in_interval(z, lo, hi)).sum()))
        damaged += retained[str(cid)]['changed']
        ray, lo, hi, j, ids = witnesses[cid]
        keep = np.isin(ids, edited_faces)
        z, _, _ = surface.cast(ray_cast, ray[keep], threads)
        good = in_interval(z, lo[keep], hi[keep])
        retained[str(cid)]['new_interval_hits'] = int(good.sum())
        retained[str(cid)]['tested_conflicts'] = int(keep.sum())
        distinct_ids.update(j[keep][good].tolist())
        if good.any():
            distinct_views.add(cid)
    return dict(protected_damaged=damaged, per_view=retained, resolved_tracks=len(distinct_ids),
                resolved_views=len(distinct_views))


def run(r3, evidence, out, scan, allowed, threads):
    import open3d as o3d

    started = time.monotonic()
    mesh_path, mesh_sha, views, intervals, source, interval_sha = load_frozen(r3, evidence, scan, allowed)
    folder = (out / f'scan{scan}').resolve()
    if out not in folder.parents:
        raise ValueError('Scene output resolves outside the experiment output root')
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(input_manifest_sha256=source, evidence_sha256=interval_sha,
                    script_sha256=surface.sha(Path(__file__)), policy=POLICY)
    manifest = folder / 'manifest.json'
    if manifest.exists():
        saved = surface.read(inside(manifest, allowed))
        if saved['identity'] != identity or saved['parent_mesh_sha256'] != mesh_sha:
            raise ValueError('Existing result differs from requested frozen inputs')
        surface.verified(inside(folder / 'mesh.ply', allowed), saved['edited_mesh_sha256'])
        surface.verified(inside(folder / 'face_provenance.npz', allowed), saved['provenance_sha256'])
        return saved
    mesh, scene = surface.mesh_scene(mesh_path, threads)
    nt = len(mesh.triangles)
    triangles, xyz = np.asarray(mesh.triangles), np.asarray(mesh.vertices)
    original_area = float(sum(areas(xyz[triangles[z:z + 65536]]).sum() for z in range(0, nt, 65536)))
    hits, checks, locks, observations = observe(scene, views, intervals, threads)
    trial, funnel = propose(mesh, views, hits, locks)
    report = None
    accepted = False
    if trial:
        edited, parent, removed, removed_parent = compose(mesh, trial)
        report = check_trial(edited, locks, checks, list(trial), threads)
        accepted = (report['protected_damaged'] == 0 and report['resolved_tracks'] >= POLICY['min_tracks']
                    and report['resolved_views'] >= POLICY['min_views'])
    if accepted:
        part = folder / 'mesh.partial.ply'
        part.unlink(missing_ok=True)
        if not o3d.io.write_triangle_mesh(str(part), edited):
            raise RuntimeError('Failed to write the C4 geometric output')
        roundtrip = o3d.io.read_triangle_mesh(str(part))
        if (not np.array_equal(np.asarray(roundtrip.triangles), np.asarray(edited.triangles))
                or not np.array_equal(np.asarray(roundtrip.vertices), np.asarray(edited.vertices))):
            raise ValueError('PLY roundtrip changed stored geometry or face order')
        part.replace(folder / 'mesh.ply')
        mesh_result_sha = surface.sha(folder / 'mesh.ply')
    else:
        mesh_result_sha = surface.write_arm(mesh, mesh_path, folder, np.zeros(nt, dtype=bool))
        parent = np.arange(nt, dtype=np.int64)
        removed, removed_parent = np.empty((0, 3, 3), dtype=np.float64), np.empty(0, dtype=np.int64)
    provenance = folder / 'face_provenance.npz'
    surface.npz_atomic(provenance, parent_triangle_id=parent, removed_child_xyz_m=removed,
                       removed_child_parent_triangle_id=removed_parent)
    result = dict(scan=scan, identity=identity, parent_mesh_sha256=mesh_sha, parent_mesh_path=str(mesh_path),
                  edited_mesh_sha256=mesh_result_sha, provenance_sha256=surface.sha(provenance),
                  original_area_m2=original_area, removed_area_m2=float(areas(removed).sum()),
                  removed_children=len(removed), source_triangles=nt, output_triangles=len(parent),
                  action='edit' if accepted else 'rollback' if trial else 'abstain',
                  observations=observations, funnel=funnel, trial_review=report,
                  elapsed_seconds=time.monotonic() - started)
    surface.put(manifest, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('r3', 'evidence', 'out'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--allowed-root', type=Path, default=SERVER_ROOT)
    parser.add_argument('--scan', type=int, nargs='+', choices=surface.DEV, default=surface.DEV)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or len(set(args.scan)) != len(args.scan):
        parser.error('Positive threads and distinct scans are required')
    allowed = args.allowed_root.resolve(strict=True)
    r3, evidence = inside(args.r3, allowed), inside(args.evidence, allowed)
    out = args.out.resolve()
    if allowed not in out.parents or any(p == out or p in out.parents for p in (r3, evidence)):
        parser.error('Use a separate output directory inside the permitted root')
    for scan in args.scan:
        s = run(r3, evidence, out, scan, allowed, args.threads)
        print(f'C4 scan{scan} {s["action"]}: removed_children={s["removed_children"]} '
              f'area_m2={s["removed_area_m2"]:.8g}; mesh={s["edited_mesh_sha256"]}', flush=True)


if __name__ == '__main__':
    main()

