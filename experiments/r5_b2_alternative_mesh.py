"""R5-B2 PLY-only diagnostic for the sealed R4-B1 DA3 proposals."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import r4_b_real_viability as old
from . import real_anchor_surface as surface


MAX_PARENTS = 8
MAX_PATCH_RADIUS_PX = 10.0
MIN_PATCH_RADIUS_PX = 0.15
MAX_PARENT_PLANE_ERROR_M = 0.00005
HARD_REPLAY_TOL_M = 0.00005
REF_IDENTITY_TOL_M = 0.00010
TRIANGLE_EDGES = ((0, 1), (1, 2), (2, 0))


def registered_hypotheses(scene, views, intervals, finite, model, threads):
    """Reconstruct the unchanged B1 sampling and inequality checks."""
    ref = views[old.VIEW]
    obs = intervals[old.VIEW]
    uv = np.indices((256, 256))[::-1].reshape(2, -1).T.astype(float)
    rays = surface.raw_rays(ref, uv)
    z0, face, _ = surface.cast(scene, rays, threads)
    prior = old.depth_on_ref(model, ref, uv)
    gaussian = np.asarray(ref['median_m']).ravel()
    common = ((ref['alpha'].ravel() >= .5) & ref['mapped_valid'].ravel().astype(bool)
              & np.isfinite(gaussian) & (abs(gaussian - z0) <= old.MAX_ANCHOR_DIVERGENCE_M))

    anchors = obs['anchor_uv']
    old_hit, _, _ = surface.cast(scene, surface.raw_rays(ref, anchors), threads)
    verified = obs['status'] == finite
    parent_pass = (verified & np.isfinite(old_hit) & (old_hit + 1e-8 >= obs['lower_z_m'])
                   & (old_hit - 1e-8 <= obs['upper_z_m']))
    projected = [anchors[verified]]
    for camera, data in intervals.items():
        if camera != old.VIEW:
            xy, _ = old.project(ref['w2c'], ref['K'], data['anchor_xyz_world_m'][data['status'] == finite])
            projected.append(xy[old.inside(xy)])
    projected = np.concatenate(projected)
    distance = cKDTree(projected).query(uv)[0] if len(projected) else np.full(len(uv), np.inf)

    for task in range(32):
        center = np.array([16 + 32 * (task % 8), 32 + 64 * (task // 8)])
        radial = np.linalg.norm(uv - center, axis=1)
        reference_z = z0[int(center[1] * 256 + center[0])]
        tile = radial < old.RADIUS
        support = tile & common & np.isfinite(prior) & np.isfinite(reference_z) & (
            abs(z0 - reference_z) <= old.MAX_LAYER_SPAN_M)
        selected = parent_pass & (np.linalg.norm(anchors - center, axis=1) < old.RADIUS) & (
            abs(old_hit - reference_z) <= old.MAX_LAYER_SPAN_M)
        witness = old.i2.bracket(anchors, center, selected, obs['anchor_sides'], obs['side_ids'])
        ids = np.flatnonzero(support)
        weight = old.i2.smoothstep((old.RADIUS - radial[ids]) / 5.) * old.i2.smoothstep(
            (distance[ids] - old.PIN_RADIUS) / 4.)
        target = z0[ids] + weight * (prior[ids] - z0[ids])
        eligible = (np.isfinite(target) & (target > 0) & (abs(target - z0[ids]) > old.MIN_DEPTH_GAP_M)
                    & (distance[ids] > old.PIN_RADIUS))
        reasons = []
        if support.sum() < old.MIN_PATCH_SUPPORT * tile.sum():
            reasons.append('insufficient_common_same_layer_model_support')
        if witness is None:
            reasons.append('no_same_side_real_bracket_compatible_with_original_mesh')
        if not eligible.any():
            reasons.append('no_unpinned_DA3_displacement_above_5mm')
        ids, target = ids[eligible], target[eligible]
        original = rays[ids, :3] + rays[ids, 3:] * z0[ids, None]
        alternate = rays[ids, :3] + rays[ids, 3:] * target[:, None]
        meta = dict(task=task, center_uv=center.tolist(), target_pixels=int(tile.sum()),
                    valid_same_layer_pixels=int(support.sum()), anchor_witness=witness,
                    unpinned_depth_alternatives=len(ids), rejected_by_b1_prequery=reasons)
        yield meta, uv[ids], z0[ids], target, face[ids], original, alternate, distance[ids]


def arm_topology(outer, inner, center):
    """Replace one triangle, leaving its three original boundary edges intact."""
    annulus, core = [], []
    for i, j in TRIANGLE_EDGES:
        annulus.extend(([outer[i], outer[j], inner[j]], [outer[i], inner[j], inner[i]]))
        core.append([inner[i], inner[j], center])
    return np.asarray(annulus, dtype=np.int64), np.asarray(core, dtype=np.int64)


def inset(tri, original, candidate, ref, center_uv, sample_uv, pin_distance):
    """Return three original-plane ring points and one moved interior point."""
    edge = tri[1:] - tri[0]
    normal = np.cross(edge[0], edge[1])
    norm = np.linalg.norm(normal)
    if norm <= 1.e-12:
        return None
    residual = (original - tri[0]) @ (normal / norm)
    if abs(residual) > MAX_PARENT_PLANE_ERROR_M:
        return None
    on_plane = original - residual * normal / norm
    coefficient, _, _, _ = np.linalg.lstsq(edge.T, on_plane - tri[0], rcond=None)
    bary = np.r_[1. - coefficient.sum(), coefficient]
    if not (bary > 1.e-4).all():
        return None
    ring_limit = min(MAX_PATCH_RADIUS_PX, (old.RADIUS - np.linalg.norm(sample_uv - center_uv)) * .95,
                     (pin_distance - old.PIN_RADIUS) * .95)
    if ring_limit < MIN_PATCH_RADIUS_PX:
        return None
    for fraction in (.875, .75, .625, .5, .4375, .375, .3125, .25, .1875, .125, .0625, .03125, .015625, .0078125):
        ring = on_plane + fraction * (tri - on_plane)
        pixels, z = old.project(ref['w2c'], ref['K'], ring)
        r = np.linalg.norm(pixels - sample_uv, axis=1)
        moved = np.concatenate((ring, candidate[None]), axis=0)
        if (not (z > 0).all() or not np.isfinite(r).all()
                or not (r.min() >= MIN_PATCH_RADIUS_PX and r.max() <= ring_limit)):
            continue
        # All inner faces keep the projected winding. This is a 3D
        # nondegeneracy check, not a substitute for the input-camera replay.
        core = moved[np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]])]
        area2 = np.linalg.norm(np.cross(core[:, 1] - core[:, 0], core[:, 2] - core[:, 0]), axis=1)
        if (area2 > 1.e-12).all():
            return moved, bary, fraction
    return None


def mesh_with_insets(mesh, face_ids, original, alternate, sample_uv, pin_distance, center_uv, ref):
    import open3d as o3d

    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)
    has_colors = len(colors) == len(vertices)
    extra_xyz, extra_rgb, edited, new_faces, cores, chosen, seam_radii = [], [], [], [], [], [], []
    # At most one displacement sample per original triangle. Larger frozen
    # residuals get the slot, with an explicit stable tie order.
    ranked = np.argsort(-np.linalg.norm(alternate - original, axis=1), kind='stable')
    for sample in ranked:
        face = int(face_ids[sample])
        if face < 0 or face in edited or len(edited) >= MAX_PARENTS:
            continue
        indices = faces[face]
        proposal = inset(vertices[indices], original[sample], alternate[sample], ref,
                         center_uv, sample_uv[sample], pin_distance[sample])
        if proposal is None:
            continue
        points, weights, fraction = proposal
        start = len(vertices) + 4 * len(edited)
        annulus, inner = arm_topology(indices, (start, start + 1, start + 2), start + 3)
        new_faces.append(np.concatenate((annulus, inner)))
        cores.append(np.arange(6, 9) + 9 * len(edited))
        edited.append(face)
        chosen.append(int(sample))
        extra_xyz.append(points)
        seam_radii.append(fraction)
        if has_colors:
            rgb = colors[indices]
            center_rgb = weights @ rgb
            extra_rgb.append(np.r_[center_rgb + fraction * (rgb - center_rgb), center_rgb[None]])
    if not edited:
        return None
    keep = np.ones(len(faces), dtype=bool)
    keep[edited] = False
    xyz = np.concatenate((vertices, *extra_xyz))
    topology = np.concatenate((faces[keep], *new_faces))
    result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(xyz),
                                       o3d.utility.Vector3iVector(np.ascontiguousarray(topology, dtype=np.int32)))
    if has_colors:
        result.vertex_colors = o3d.utility.Vector3dVector(np.concatenate((colors, *extra_rgb)))
    return result, np.asarray(chosen), np.asarray(edited), np.stack(cores) + keep.sum(), seam_radii


def captured_guard(scene, intervals, views, finite, threads):
    guard = {}
    for camera, data in intervals.items():
        live = data['status'] == finite
        rays = surface.raw_rays(views[camera], data['anchor_uv'][live])
        before, _, _ = surface.cast(scene, rays, threads)
        guard[camera] = (rays, before, data['lower_z_m'][live], data['upper_z_m'][live])
    return guard


def replay_guard(scene, guard, threads):
    """Audit every frozen finite real interval and the certified free prefix."""
    audit = {}
    for camera, (rays, before, lower, upper) in guard.items():
        after, _, _ = surface.cast(scene, rays, threads)
        tol = HARD_REPLAY_TOL_M
        good = np.isfinite(before) & (before >= lower - tol) & (before <= upper + tol)
        loses_good = good & (~np.isfinite(after) | (after < lower - tol) | (after > upper + tol))
        new_early = np.isfinite(after) & (after < lower - tol) & (~np.isfinite(before) | (after < before - tol))
        old_distance = np.maximum.reduce((lower - before, before - upper, np.zeros(len(before))))
        new_distance = np.maximum.reduce((lower - after, after - upper, np.zeros(len(after))))
        worsens = (np.isfinite(before) & np.isfinite(after) & (new_distance > old_distance + tol))
        lost_any = np.isfinite(before) & ~np.isfinite(after)
        audit[str(camera)] = dict(n=len(before), original_certified=int(good.sum()),
                                  newly_invalid=int(loses_good.sum()), new_earlier_free_space=int(new_early.sum()),
                                  increased_interval_violation=int(worsens.sum()), lost_any_original_hit=int(lost_any.sum()))
    return audit, not any(any(r[key] for key in ('newly_invalid','new_earlier_free_space',
                                                'increased_interval_violation','lost_any_original_hit'))
                          for r in audit.values())


def inserted_visibility(original_scene, inserted_scene, cam, old_xyz, new_xyz, cores, faces, threads):
    """A probe must hit the moved patch; an unrelated earlier face is still an occluder."""
    frozen, stats = old.real_visibility(original_scene, cam, old_xyz, new_xyz, threads)
    ua, za = old.project(cam['w2c'], cam['K'], old_xyz)
    ub, zb = old.project(cam['w2c'], cam['K'], new_xyz)
    tested = np.flatnonzero(old.inside(ua) & old.inside(ub) & (
        np.linalg.norm(ua - ub, axis=1) >= old.MIN_VIEW_GAP_PX))
    ta, _, _ = surface.cast(original_scene, surface.raw_rays(cam, ua[tested]), threads)
    tb, hitface, _ = surface.cast(inserted_scene, surface.raw_rays(cam, ub[tested]), threads)
    old_t, old_face, _ = surface.cast(original_scene, surface.raw_rays(cam, ub[tested]), threads)
    visible_old = np.isfinite(ta) & (abs(ta - za[tested]) <= old.MIN_DEPTH_GAP_M)
    visible_new = np.isfinite(tb) & (abs(tb - zb[tested]) <= old.MIN_DEPTH_GAP_M) & (hitface[:, None] == cores[tested]).any(axis=1)
    was_blocked = np.isfinite(old_t) & (old_t < zb[tested] - old.MIN_DEPTH_GAP_M)
    changed = np.zeros(len(old_xyz), dtype=bool)
    changed[tested] = visible_old & visible_new
    stats.update(inserted_clear_on_both_rays=int(changed.sum()),
                 recovered_after_replacement=int((changed & ~frozen).sum()),
                 lost_after_replacement=int((~changed & frozen).sum()),
                 earlier_frozen_hit_of_replaced_face=int((visible_old & was_blocked & np.isin(old_face, faces)).sum()),
                 earlier_frozen_hit_of_other_face=int((visible_old & was_blocked & ~np.isin(old_face, faces)).sum()))
    return frozen, changed, stats


def write_and_replay(folder, candidate, threads):
    import open3d as o3d

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'alternative.ply'
    part = folder / 'alternative.partial.ply'
    if path.exists() or part.exists():
        raise FileExistsError(folder)
    if not o3d.io.write_triangle_mesh(str(part), candidate):
        raise RuntimeError(f'Could not serialize {part}')
    reopened, scene = surface.mesh_scene(part, threads)
    for attr in ('vertices', 'triangles'):
        np.testing.assert_array_equal(np.asarray(getattr(reopened, attr)), np.asarray(getattr(candidate, attr)))
    part.replace(path)
    return path, scene


def run_scan(r3, evidence, da3, out, scan, threads, repaired):
    parent, views, intervals, finite, da3_path, identity = old.inputs(r3, evidence, da3, scan)
    if repaired:
        parent, identity = old.c4_parent(repaired, scan, identity)
    mesh, scene = surface.mesh_scene(parent, threads)
    guard = captured_guard(scene, intervals, views, finite, threads)
    motions = list(old.fixed_trajectories(views))
    root = out / f'scan{scan}'
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    summary = []
    with np.load(da3_path, allow_pickle=False) as model:
        for meta, uv, z0, z1, faces, a, b, d in registered_hypotheses(scene, views, intervals, finite, model, threads):
            center = np.asarray(meta['center_uv'])
            meta.update(action='no_candidate', before_readable=0, after_readable=0, passes_real_guard=False)
            if not meta['rejected_by_b1_prequery']:
                # Whole B1 result separately from pair restricted to actual matched proposals.
                evaluated = [old.real_visibility(scene, cam, a, b, threads)[0] for _, cam, _ in motions]
                meta['b1_whole_readable'] = int((np.sum(evaluated, axis=0) >= old.MIN_READABLE_VIEWS).sum())
                package = mesh_with_insets(mesh, faces, a, b, uv, d, center, views[old.VIEW])
                if package:
                    candidate, chosen, edited, cores, radii = package
                    task_dir = root / f'task{meta["task"]:02d}'
                    path, inserted = write_and_replay(task_dir, candidate, threads)
                    check, passes = replay_guard(inserted, guard, threads)
                    new_z, new_face, _ = surface.cast(inserted, surface.raw_rays(views[old.VIEW], uv[chosen]), threads)
                    # Reject if the serialized intervention cannot be recovered on the very
                    # reference rays defining its proposed depth, even if the guard passed.
                    reflexive = (np.isfinite(new_z) & (abs(new_z - z1[chosen]) <= REF_IDENTITY_TOL_M)
                                 & (abs(new_z - z0[chosen]) > old.MIN_DEPTH_GAP_M)
                                 & (new_face[:, None] == cores).any(axis=1))
                    matched = reflexive.all()
                    before_views, after_views, recorded = [], [], {}
                    for name, cam, baseline in motions:
                        first, second, info = inserted_visibility(scene, inserted, cam, a[chosen], b[chosen],
                                                                 cores, edited, threads)
                        before_views.append(first)
                        after_views.append(second)
                        recorded[name] = dict(info, baseline_m=baseline)
                    p = task_dir / 'probe-pairs.npz'
                    surface.npz_atomic(p, uv=uv[chosen], parent_first_hit_m=z0[chosen], requested_first_hit_m=z1[chosen],
                                       actual_first_hit_m=new_z, source_face_id=faces[chosen],
                                       unchanged_perimeter_parent_ids=edited, child_core_face_ids=cores,
                                       inset_fraction=np.asarray(radii), fixed_camera_labels=np.asarray(list(recorded)),
                                       frozen_visible=np.asarray(before_views), replaced_visible=np.asarray(after_views))
                    meta.update(action='accepted_diagnostic' if passes and matched else 'rejected_diagnostic',
                                matched_probes=len(chosen), reference_recovered_probes=int(reflexive.sum()),
                                before_readable=int((np.sum(before_views, axis=0) >= old.MIN_READABLE_VIEWS).sum()),
                                after_readable=int((np.sum(after_views, axis=0) >= old.MIN_READABLE_VIEWS).sum()),
                                passes_real_guard=passes, preserves_candidate_identity=bool(matched),
                                guard=check, virtual_readouts=recorded,
                                alternative_file=str(path.relative_to(root)), alternative_ply_sha256=surface.sha(path),
                                probes_sha256=surface.sha(p), selected_faces=edited.tolist())
                else:
                    meta['action'] = 'no_safe_conforming_inset'
            surface.put(root / f'task{meta["task"]:02d}' / 'attempt.json', meta)
            summary.append(meta)
        surface.put(root / 'attempts.json', dict(input_identity=identity, scan=scan, parent=str(parent), tasks=summary))
    return dict(tasks=len(summary), b1_prequery_passed=sum(not x['rejected_by_b1_prequery'] for x in summary),
                b1_whole_readable_tasks=sum(x.get('b1_whole_readable', 0)>0 for x in summary),
                actual_ply=sum('alternative_file' in x for x in summary),
                guard_passed=sum(x['action']=='accepted_diagnostic' for x in summary),
                paired_frozen_readable=sum(x['before_readable']>0 and x['action']=='accepted_diagnostic' for x in summary),
                paired_replaced_readable=sum(x['after_readable']>0 and x['action']=='accepted_diagnostic' for x in summary),
                input_identity=identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('r3','evidence','da3','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--c4-parent', type=Path)
    parser.add_argument('--scan', type=int, nargs='+', choices=old.i2.SCAN_IDS, default=old.i2.SCAN_IDS)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    r3, evidence, da3 = (old.verify_path(old.ROOT, path) for path in (args.r3,args.evidence,args.da3))
    repaired = old.verify_path(old.ROOT,args.c4_parent) if args.c4_parent else None
    out = old.verify_path(old.ROOT,args.out,strict=False)
    sources = [x for x in (r3,evidence,da3,repaired) if x is not None]
    if (not args.threads > 0 or len(set(args.scan)) != len(args.scan) or out.exists()
            or any(out == x or x in out.parents for x in sources)):
        parser.error('Use positive threads, unique scans, and an unused separate output folder')
    out.mkdir(parents=True)
    summary = dict(scope='Matched reference-ray PLY-only candidate diagnostic. No G update, no P1 credit, no heldout input.',
                   method='B1 prequery guards + frozen-vs-real-replacement visibility, matched feasible probes only.',
                   policy=dict(anchor_replay_tolerance_m=HARD_REPLAY_TOL_M, old_region_radius_px=old.RADIUS,
                               ref_candidate_depth_tolerance_m=REF_IDENTITY_TOL_M,
                               max_original_triangles_per_task=MAX_PARENTS, max_inset_radius_px=MAX_PATCH_RADIUS_PX,
                               minimum_inset_radius_px=MIN_PATCH_RADIUS_PX,
                               allowed_parent_plane_error_m=MAX_PARENT_PLANE_ERROR_M,
                               virtual_endpoints=['left','right','up','down']),
                   source_sha256=surface.sha(Path(__file__)), b1_sha256=surface.sha(Path(old.__file__)), scans={})
    surface.put(out / 'summary.json', summary)
    for scan in args.scan:
        stats = run_scan(r3,evidence,da3,out,scan,args.threads,repaired)
        summary['scans'][str(scan)] = stats
        surface.put(out / 'summary.json', summary)
        print('R5-B2', scan, stats, flush=True)


if __name__ == '__main__':
    main()

