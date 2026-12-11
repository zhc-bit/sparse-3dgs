"""R5-B4 audit of DA3 center measurements on sealed, unchanged B3 candidate slots."""

import argparse
from pathlib import Path

import numpy as np

from . import r4_b_real_viability as prior
from . import r4_da3_pilot as da3_pilot
from . import r5_b_census as census
from . import r5_b3_weak_shape as b3


surface = census.surface
MIN_DISPLACEMENT_M = .005
HIT_DEPTH_TOL_M = .0002
B3_TARGET_M = b3.POLICY['target_center_motion_m']
B3_MAX_M = b3.POLICY['max_vertex_motion_m']


def verify_native(r3, scan, receipt, bundle, views):
    ident = receipt['identity']
    if (ident['input_mode'] != 'native_rectified' or tuple(ident['views']) != census.VIEWS
            or ident['upstream_sha'] != da3_pilot.UPSTREAM_SHA or ident['model_revision'] != da3_pilot.MODEL_REV
            or ident['model_files'] != da3_pilot.FILES or not ident['align_to_input_ext_scale']
            or int(receipt['scale_multiplier']) != 1 or float(bundle['scale_multiplier']) != 1.
            or tuple(int(x) for x in bundle['views']) != census.VIEWS):
        raise ValueError('Unpinned native DA3 configuration or incompatible camera order')
    native = r3 / 'e2' / f'scan{scan}' / 'native'
    native_receipt = surface.verified(census.verify_path(census.ROOT, native / 'round2-sfm.json'),
                                      ident['native_sfm_receipt_sha256'])
    native_record = surface.read(native_receipt)
    width, height = ident['input_wh']
    if not (width > 0 and height > 0):
        raise ValueError('Invalid native raster shape')
    depth = bundle['depth_z']
    if depth.ndim != 3 or depth.shape[0] != len(census.VIEWS) or bundle['valid'].shape != depth.shape:
        raise ValueError('Invalid archived DA3 depth or validity shape')
    height_p, width_p = depth.shape[1:]
    scale = np.diag([width_p / width, height_p / height, 1.])
    for index, cam in enumerate(census.VIEWS):
        name = f'images/{cam:06d}.png'
        digest = ident['image_sha256'][index]
        note = ident['native_rectification'][str(cam)]
        if (native_record['artifacts'][name] != digest or note['rgb_sha256'] != digest
                or note['size_wh'] != ident['input_wh'] or note['replay_rgb_mae_255'] > .10):
            raise ValueError(f'Native RGB provenance mismatch in view {cam}')
        surface.verified(census.verify_path(census.ROOT, native / name), digest)
        k_work = views[cam]['K']
        k_input, k_processed = bundle['K_input'][index], bundle['K_processed'][index]
        np.testing.assert_allclose(bundle['K_work_256'][index], k_work, atol=1e-4, rtol=0)
        np.testing.assert_allclose(k_input, note['rectified_K'], atol=2e-4, rtol=1e-6)
        np.testing.assert_allclose(k_processed, scale @ k_input, atol=2e-4, rtol=1e-6)
        np.testing.assert_allclose(bundle['w2c_input'][index], views[cam]['w2c'], atol=1e-6, rtol=0)
        np.testing.assert_allclose(bundle['w2c_returned'][index], views[cam]['w2c'][:3], atol=1e-6, rtol=0)
        np.testing.assert_allclose(bundle['input_to_processed'][index] @ k_input, k_processed, atol=2e-4, rtol=1e-6)
        np.testing.assert_allclose(bundle['work_to_processed'][index] @ k_work, k_processed, atol=2e-4, rtol=1e-6)
        transform = bundle['work_to_processed'][index]
        if (not np.isfinite(transform).all() or not np.allclose(transform[2], [0., 0., 1.], atol=1e-6)
                or np.linalg.det(transform[:2,:2]) <= 0):
            raise ValueError(f'Unsupported work-to-processed crop in view {cam}')


def classify(normal):
    slot_delta = [abs(normal + B3_TARGET_M), abs(normal - B3_TARGET_M)]
    clipped = float(np.clip(normal, -B3_MAX_M, B3_MAX_M))
    return dict(normal_candidate_mm=1000. * normal, min_raw_gap_to_b3_slot_mm=1000. * min(slot_delta),
                raw_distinct_from_parent=abs(normal) > MIN_DISPLACEMENT_M,
                raw_distinct_from_parent_and_both_slots=abs(normal) > MIN_DISPLACEMENT_M
                and min(slot_delta) > MIN_DISPLACEMENT_M,
                within_b3_center_bound=abs(normal) <= B3_MAX_M,
                projected_bounded_mm=1000. * clipped,
                bounded_distinct_from_parent_and_both_slots=abs(clipped) > MIN_DISPLACEMENT_M
                and min(abs(clipped - B3_TARGET_M), abs(clipped + B3_TARGET_M)) > MIN_DISPLACEMENT_M,
                comparable_side='plus' if normal > MIN_DISPLACEMENT_M else
                'minus' if normal < -MIN_DISPLACEMENT_M else 'parent_band')


def measure_view(scene, center, face, normal, view, index, bundle, threads):
    uv, optical_parent = prior.project(view['w2c'], view['K'], center[None])
    if not prior.inside(uv)[0]:
        return dict(outcome='target_outside_input_work_crop')
    rays = surface.raw_rays(view, uv)
    z, hits, _ = surface.cast(scene, rays, threads)
    base = dict(uv_work_px=uv[0].tolist(), parent_target_optical_z_m=float(optical_parent[0]),
                parent_first_hit_m=float(z[0]) if np.isfinite(z[0]) else None, parent_first_hit_face=int(hits[0]))
    if not (np.isfinite(z[0]) and abs(z[0] - optical_parent[0]) <= HIT_DEPTH_TOL_M and hits[0] == face):
        return dict(base, outcome='target_not_same_first_hit_face_in_this_input')
    point = np.r_[uv[0], 1.] @ bundle['work_to_processed'][index].T
    xy = point[:2] / point[2]
    base['uv_da3_processed_px'] = xy.tolist()
    depth = prior.i2.bilinear_guarded(bundle['depth_z'][index], bundle['valid'][index], xy[None])[0]
    if not np.isfinite(depth):
        return dict(base, outcome='missing_or_discontinuous_native_da3_stencil')
    difference = float(depth - optical_parent[0])
    shift = difference * rays[0, 3:]
    along = float(shift @ normal)
    return dict(base, outcome='valid_read_only', da3_optical_z_m=float(depth), da3_optical_delta_mm=1000. * difference,
                da3_optical_gap_over_5mm=abs(difference) > MIN_DISPLACEMENT_M,
                same_pixel_world_shift_mm=1000. * float(np.linalg.norm(shift)),
                off_b3_axis_mm=1000. * float(np.linalg.norm(shift - along * normal)),
                **classify(along))


def verify_b3_file(root, scan, tasks, provenance):
    data = surface.read(census.verify_path(root, root / f'scan{scan}' / 'results.json'))
    if any(data[key] != value for key, value in provenance.items()):
        raise ValueError('Optional B3 result does not match this census, parent, and evidence')
    rows = data['rows']
    if [row['task_id'] for row in rows] != [task['task_id'] for task in tasks]:
        raise ValueError('Optional B3 result used different candidate locations')
    return {row['task_id']: row['outcome'] for row in rows}


def measure_task(task, scene, mesh, views, bundle, statuses, threads):
    ref = int(task['camera'])
    label = task['task_id']
    base = dict(task_id=label, reference_camera=ref, uv_work_px=task['uv'], b3_outcome=statuses.get(label),
                slots_checked=2, extra_slots_created=0)
    ray = surface.raw_rays(views[ref], np.asarray([task['uv']], dtype=float))
    z, hits, _ = surface.cast(scene, ray, threads)
    face = int(hits[0])
    if not (np.isfinite(z[0]) and face >= 0 and face == task['center_mesh_face']):
        return dict(base, outcome='parent_face_unavailable_or_changed', views={})
    center = (ray[0, :3] + z[0] * ray[0, 3:]).astype(float)
    if not np.allclose(center, task['world_m'], rtol=0, atol=HIT_DEPTH_TOL_M):
        raise ValueError('Census target differs from its sealed source')
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)[face]]
    axis = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    if np.linalg.norm(axis) < 1e-12:
        return dict(base, outcome='degenerate_parent_face', views={})
    axis /= np.linalg.norm(axis)
    results = {str(cam): measure_view(scene, center, face, axis, views[cam], i, bundle, threads)
               for i, cam in enumerate(census.VIEWS)}
    observed = [r for r in results.values() if r['outcome'] == 'valid_read_only']
    sides = {side: sum(row['comparable_side'] == side for row in observed) for side in ('plus','minus','parent_band')}
    return dict(base, outcome='read_only_audit', parent_face=face, target_xyz_m=center.tolist(),
                hypothesis_axis_world=axis.tolist(), views=results,
                valid_views=len(observed), views_per_side=sides,
                sign_supported_by_two_input_views='plus' if sides['plus'] >= 2 else
                'minus' if sides['minus'] >= 2 else None)


def run_scan(r3, evidence, da3, census_root, b3_root, out, manifest, scan, threads):
    mesh_path, views, _, _, prior_path, identity = prior.inputs(r3, evidence, da3, scan)
    note = surface.read(census.verify_path(da3, prior_path.with_name('primary.json')))
    rec = manifest['scans'][str(scan)]
    frozen = surface.read(surface.verified(census.verify_path(census_root, census_root / rec['path']),
                                          rec['sha256']))
    provenance = dict(source_sha256=identity['R3_inputs_sha256'], evidence_sha256=identity['intervals_sha256'],
                      parent_ply_sha256=identity['parent_mesh_sha256'], task_manifest_sha256=rec['sha256'])
    if any(frozen[k] != provenance[k] for k in ('source_sha256','evidence_sha256','parent_ply_sha256')):
        raise ValueError('B4 proposal audit must use the frozen census source')
    tasks = frozen['strata']['inter_anchor_shape']['tasks']
    if len(tasks) > 8 or any(not t['task_id'].startswith(f'{scan}-inter_anchor_shape-') for t in tasks):
        raise ValueError('Wrong census stratum or too many tasks')
    statuses = verify_b3_file(b3_root, scan, tasks, provenance) if b3_root else {}
    mesh, scene = surface.mesh_scene(mesh_path, threads)
    with np.load(prior_path, allow_pickle=False) as a:
        needed = ('views','depth_z','valid','scale_multiplier','K_work_256','K_input','K_processed','w2c_input',
                  'w2c_returned','input_to_processed','work_to_processed')
        arrays = {key: a[key] for key in needed}
    verify_native(r3,scan,note,arrays,views)
    rows = [measure_task(t,scene,mesh,views,arrays,statuses,threads) for t in tasks]
    valid = [view for task in rows for view in task['views'].values() if view['outcome']=='valid_read_only']
    summary = dict(tasks=len(tasks), possible_input_projections=3*len(tasks),
                   validated_native_samples=len(valid),
                   optical_gt5=sum(x['da3_optical_gap_over_5mm'] for x in valid),
                   normal_gt5=sum(x['raw_distinct_from_parent'] for x in valid),
                   raw_distinct_from_current_slots=sum(x['raw_distinct_from_parent_and_both_slots'] for x in valid),
                   bounded_distinct_from_current_slots=sum(x['bounded_distinct_from_parent_and_both_slots'] for x in valid),
                   tasks_with_two_view_same_side=sum(bool(t.get('sign_supported_by_two_input_views')) for t in rows),
                   tasks_with_optical_gap_over_5mm=sum(
                       any(v.get('da3_optical_gap_over_5mm', False) for v in t['views'].values()) for t in rows),
                   tasks_with_raw_new_slot=sum(
                       any(v.get('raw_distinct_from_parent_and_both_slots',False) for v in t['views'].values()) for t in rows),
                   tasks_with_opposite_sides=sum(
                       t.get('views_per_side', {}).get('plus', 0) > 0
                       and t.get('views_per_side', {}).get('minus', 0) > 0 for t in rows),
                   tasks_with_new_bounded_slot=sum(
                       any(v.get('bounded_distinct_from_parent_and_both_slots',False)
                           for v in t['views'].values()) for t in rows))
    surface.put(out / f'scan{scan}' / 'results.json',
                dict(provenance, native_da3_sha256=identity['DA3_primary_sha256'],
                     native_da3_receipt_sha256=surface.sha(prior_path.with_name('primary.json')),
                     summary=summary, rows=rows))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('r3','evidence','da3','census','out'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--b3', type=Path)
    p.add_argument('--scan', nargs='+', type=int, choices=census.SCANS, default=census.SCANS)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    r3,evidence,da3,census_root = (census.verify_path(census.ROOT, x) for x in (a.r3,a.evidence,a.da3,a.census))
    b3_root = census.verify_path(census.ROOT,a.b3) if a.b3 else None
    sources = [x for x in (r3,evidence,da3,census_root,b3_root) if x]
    out = census.verify_path(census.ROOT,a.out,strict=False)
    if a.threads < 1 or out.exists() or len(set(a.scan)) != len(a.scan) or any(x==out or x in out.parents for x in sources):
        p.error('Use a fresh output directory, unique scans, and positive threads')
    out.mkdir(parents=True)
    manifest = surface.read(census.verify_path(census_root,census_root/'summary.json'))
    result = dict(scope='Read-only native DA3 proposal audit at fixed B3 tasks; no extra slots, PLY/G action, or P1 credit.',
                  policy=dict(min_displacement_m=MIN_DISPLACEMENT_M, b3_nominal_centers_m=[-B3_TARGET_M,B3_TARGET_M],
                              b3_normal_bound_m=B3_MAX_M, same_first_hit_depth_tolerance_m=HIT_DEPTH_TOL_M),
                  source_sha256=surface.sha(Path(__file__)), scans={})
    for scan in a.scan:
        summary = run_scan(r3,evidence,da3,census_root,b3_root,out,manifest,scan,a.threads)
        result['scans'][str(scan)] = summary
        surface.put(out/'summary.json',result)
        print('R5-B4 read-only', scan, summary, flush=True)


if __name__ == '__main__':
    main()

