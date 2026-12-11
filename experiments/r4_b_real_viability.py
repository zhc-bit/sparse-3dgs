"""Filter real DA3 residual samples using archived matches and virtual first hits."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import real_anchor_surface as surface
from . import r4_i2_pilot as i2
from .r4_da3_pilot import ROOT, verify_path


VIEW = 25
RADIUS = 12.0
PIN_RADIUS = 2.0
MAX_LAYER_SPAN_M = .030
MIN_DEPTH_GAP_M = .005
MAX_ANCHOR_DIVERGENCE_M = .020
MIN_VIEW_GAP_PX = 4.0
MIN_PATCH_SUPPORT = .70
VIRTUAL_MAX_M = .25
MIN_READABLE_VIEWS = 2


def project(w2c, k, xyz):
    local = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    z = local[:, 2]
    coords = np.full((len(local), 2), np.nan)
    positive = np.isfinite(local).all(1) & (z > 0)
    out = local[positive] @ k.T
    coords[positive] = out[:, :2] / out[:, 2, None]
    return coords, z


def inside(uv):
    return (uv >= 0).all(1) & (uv <= 255).all(1)


def fixed_trajectories(views):
    center = lambda e: -e[:3, :3].T @ e[:3, 3]
    span = max(np.linalg.norm(center(views[VIEW]['w2c']) - center(d['w2c'])) for d in views.values())
    baseline = min(VIRTUAL_MAX_M, float(span) / 2.)
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError('Invalid measured camera span')
    ref = views[VIEW]
    for name, offset in (('left', [-1, 0, 0]), ('right', [1, 0, 0]),
                         ('up', [0, -1, 0]), ('down', [0, 1, 0])):
        # Fixed orientation and optics, with translation in the reference camera frame.
        ext = ref['w2c'].copy()
        ext[:3, 3] -= np.asarray(offset) * baseline
        yield name, dict(K=ref['K'], w2c=ext), baseline


def real_visibility(scene, cam, a, b, threads):
    ua, za = project(cam['w2c'], cam['K'], a)
    ub, zb = project(cam['w2c'], cam['K'], b)
    indices = np.flatnonzero(inside(ua) & inside(ub))
    gap = np.zeros(len(a), dtype=float)
    gap[indices] = np.linalg.norm(ua[indices] - ub[indices], axis=1)
    considered = indices[gap[indices] >= MIN_VIEW_GAP_PX]
    ta, _, _ = surface.cast(scene, surface.raw_rays(cam, ua[considered]), threads)
    tb, _, _ = surface.cast(scene, surface.raw_rays(cam, ub[considered]), threads)
    # A must actually be visible on the frozen source mesh. A frozen earlier hit
    # on B's ray is kept unresolved because the alternative has not been inserted.
    parent_visible = np.isfinite(ta) & (abs(ta - za[considered]) <= MIN_DEPTH_GAP_M)
    alt_clear = ~np.isfinite(tb) | (tb >= zb[considered] - MIN_DEPTH_GAP_M)
    clear = np.zeros(len(a), dtype=bool)
    clear[considered] = parent_visible & alt_clear
    return clear, dict(projected_4px=len(considered), clear_on_both_rays=int(clear.sum()),
                       parent_occluded=int((~parent_visible).sum()),
                       alt_earlier_frozen_hit=int((parent_visible & ~alt_clear).sum()),
                       maximum_gap_px=float(gap.max(initial=0.)))


def depth_on_ref(model, ref, uv):
    idx = list(model['views']).index(VIEW)
    np.testing.assert_allclose(model['K_work_256'][idx], ref['K'], atol=1.e-4, rtol=0)
    np.testing.assert_allclose(model['w2c_input'][idx], ref['w2c'], atol=1.e-6, rtol=0)
    xform = model['work_to_processed'][idx]
    np.testing.assert_allclose(model['K_processed'][idx], xform @ ref['K'], atol=2.e-4, rtol=1.e-6)
    tmp = np.c_[uv, np.ones(len(uv))] @ xform.T
    return i2.bilinear_guarded(model['depth_z'][idx], model['valid'][idx], tmp[:, :2] / tmp[:, 2,None])


def scene_attempts(scene, views, intervals, finite, model, threads):
    ref = views[VIEW]
    frozen = intervals[VIEW]
    wide_uv = np.indices((256, 256))[::-1].reshape(2, -1).T.astype(float)
    rays = surface.raw_rays(ref, wide_uv)
    z0, _, _ = surface.cast(scene, rays, threads)
    prior = depth_on_ref(model, ref, wide_uv)
    gp = np.asarray(ref['median_m']).ravel()
    gs = ((ref['alpha'].ravel() >= .5) & ref['mapped_valid'].ravel().astype(bool)
          & np.isfinite(gp) & (abs(gp - z0) <= MAX_ANCHOR_DIVERGENCE_M))

    anchors = frozen['anchor_uv']
    observed, _, _ = surface.cast(scene, surface.raw_rays(ref, anchors), threads)
    valid_anchor = frozen['status'] == finite
    parent_pass = (valid_anchor & np.isfinite(observed) & (observed + 1.e-8 >= frozen['lower_z_m'])
                   & (observed - 1.e-8 <= frozen['upper_z_m']))
    # Project actual observed world points from every input view. This is a
    # conservative image-space pin, even for pre-existing parent disagreements.
    projected_anchors = [anchors[valid_anchor]]
    for cid, data in intervals.items():
        if cid != VIEW:
            xyz = data['anchor_xyz_world_m'][data['status'] == finite]
            xy, _ = project(ref['w2c'], ref['K'], xyz)
            projected_anchors.append(xy[inside(xy)])
    protected = np.concatenate(projected_anchors)
    if len(protected):
        distance, _ = cKDTree(protected).query(wide_uv)
    else:
        distance = np.full(len(wide_uv), np.inf)
    motion = list(fixed_trajectories(views))
    attempts, samples = [], []
    for task in range(32):
        center = np.array([16 + 32 * (task % 8), 32 + 64 * (task // 8)])
        radial = np.linalg.norm(wide_uv - center, axis=1)
        center_id = int(center[1] * 256 + center[0])
        tile = radial < RADIUS
        support = (tile & gs & np.isfinite(prior) & np.isfinite(z0[center_id])
                   & (abs(z0 - z0[center_id]) <= MAX_LAYER_SPAN_M))
        anchor_selection = (parent_pass & (np.linalg.norm(anchors - center, axis=1) < RADIUS)
                            & (abs(observed - z0[center_id]) <= MAX_LAYER_SPAN_M))
        witness = i2.bracket(anchors, center, anchor_selection, frozen['anchor_sides'], frozen['side_ids'])
        ids = np.flatnonzero(support)
        weights = (i2.smoothstep((RADIUS - radial[ids]) / 5.)
                   * i2.smoothstep((distance[ids] - PIN_RADIUS) / 4.))
        z1 = z0[ids] + weights * (prior[ids] - z0[ids])
        eligible = (np.isfinite(z1) & (z1 > 0) & (abs(z1 - z0[ids]) > MIN_DEPTH_GAP_M)
                    & (distance[ids] > PIN_RADIUS))
        query = ids[eligible]
        reasons, v_stats, readable = [], {}, 0
        if support.sum() < MIN_PATCH_SUPPORT * tile.sum():
            reasons.append('insufficient_common_same_layer_model_support')
        if witness is None:
            reasons.append('no_same_side_real_bracket_compatible_with_original_mesh')
        if not len(query):
            reasons.append('no_unpinned_DA3_displacement_above_5mm')
        if not reasons:
            orig = rays[query, :3] + rays[query, 3:] * z0[query, None]
            alt = rays[query, :3] + rays[query, 3:] * z1[eligible, None]
            seen = np.zeros(len(query), dtype=np.uint8)
            for name, camera, baseline in motion:
                take, counts = real_visibility(scene, camera, orig, alt, threads)
                seen += take
                v_stats[name] = dict(baseline_m=baseline, **counts)
            readable = int(np.count_nonzero(seen >= MIN_READABLE_VIEWS))
            if readable:
                keep = seen >= MIN_READABLE_VIEWS
                samples.append(np.column_stack((np.full(int(keep.sum()), task), wide_uv[query[keep]],
                                                z0[query[keep]], z1[eligible][keep], seen[keep])))
            elif not any(row['projected_4px'] for row in v_stats.values()):
                reasons.append('no_physical_parallax_at_registered_translations')
            else:
                reasons.append('no_sample_confirmed_clear_in_two_virtual_views')
        attempts.append(dict(task=task, center_uv=center.tolist(), target_pixels=int(tile.sum()),
                             valid_same_layer_pixels=int(support.sum()), unpinned_depth_alternatives=len(query),
                             nearby_parent_conflicts=int(np.count_nonzero(valid_anchor & ~parent_pass
                                                                         & (np.linalg.norm(anchors-center, axis=1) < RADIUS))),
                             anchor_witness=witness, samples_clear_in_two_virtual_views=readable,
                             virtual_readouts=v_stats, rejected_for=reasons))
    return attempts, np.concatenate(samples) if samples else np.empty((0, 6))


def inputs(r3, evidence, da3, scan):
    mesh, views, source_sha = surface.load_input(r3, scan)
    # A sealed R3 source may link to a reused R2 cache, still under VRLab.
    verify_path(ROOT, mesh)
    summary = surface.read(evidence / 'evidence_intervals.json')
    run = summary['scans'][str(scan)]
    receipt = surface.verified(verify_path(evidence, evidence / run['file']), run['sha256'])
    if run['identity']['manifest_sha256'] != source_sha:
        raise ValueError('Frozen side-view intervals point to a different source')
    intervals = {}
    for cid, loc in surface.read(receipt)['views'].items():
        source = surface.verified(verify_path(evidence, receipt.parent / loc['file']), loc['sha256'])
        with np.load(source, allow_pickle=False) as values:
            intervals[int(cid)] = {k: values[k] for k in values.files}
        for name in ('K','w2c','anchor_uv','anchor_xyz_world_m','anchor_sides','side_ids'):
            np.testing.assert_array_equal(intervals[int(cid)][name], views[int(cid)][name])
    work = verify_path(da3, da3 / f'scan{scan}')
    prior = surface.read(verify_path(work, work/'primary.json'))
    model_path = surface.verified(verify_path(work, work/'primary.npz'), prior['npz_sha256'])
    original_input = verify_path(ROOT, r3 / 'e2' / f'scan{scan}' / 'input/input.json')
    if (prior['identity']['scan'] != scan or prior['scale_multiplier'] != 1
            or prior['identity']['input_manifest_sha256'] != surface.sha(original_input)):
        raise ValueError('DA3 projection does not trace to the frozen real inputs')
    return mesh, views, intervals, summary['status_codes']['finite'], model_path, dict(
        parent_mesh_sha256=surface.sha(mesh), R3_inputs_sha256=source_sha,
        intervals_sha256=run['sha256'], DA3_primary_sha256=prior['npz_sha256'])


def c4_parent(root, scan, original):
    folder = root / f'scan{scan}'
    receipt = verify_path(root, folder / 'manifest.json')
    doc = surface.read(receipt)
    source = doc['identity']
    if (doc['scan'] != scan or doc['parent_mesh_sha256'] != original['parent_mesh_sha256']
            or source['input_manifest_sha256'] != original['R3_inputs_sha256']
            or source['evidence_sha256'] != original['intervals_sha256']):
        raise ValueError(f'C4 scan{scan} does not trace to the same original and real evidence')
    changed = surface.verified(verify_path(root, folder / 'mesh.ply'), doc['edited_mesh_sha256'])
    meta = dict(original, original_parent_mesh_sha256=original['parent_mesh_sha256'],
                parent_mesh_sha256=doc['edited_mesh_sha256'], c4_parent_manifest_sha256=surface.sha(receipt),
                c4_parent_action=doc['action'])
    return changed, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('r3','evidence','da3','out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--c4-parent', type=Path,
                        help='Optional verified C4 scanN/manifest.json and mesh.ply parent; unchanged source evidence')
    parser.add_argument('--scan', type=int, nargs='+', choices=i2.SCAN_IDS, default=i2.SCAN_IDS)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    r3, evidence, da3 = [verify_path(ROOT, path) for path in (args.r3,args.evidence,args.da3)]
    edited = verify_path(ROOT, args.c4_parent) if args.c4_parent else None
    out = verify_path(ROOT, args.out, strict=False)
    roots = (r3, evidence, da3, edited) if edited else (r3, evidence, da3)
    if any(out == p or p in out.parents for p in roots) or args.threads <= 0:
        parser.error('Use a separate diagnostic directory and positive threads')
    summary = dict(stage='R4-B sampled real viability diagnostic', source='only cameras 22, 25, 28, frozen MAtCha PLY, DA3 prior',
                   qualification='No actual alternative PLY, action execution, extra real image, scan, PFM or video. '
                                 'Visibility uses frozen-scene first hits, and ambiguous alternate-layer occlusion is unresolved. '
                                 'These are potential readouts, not G1-qualifying tasks.',
                   policy=dict(reference=VIEW, tiles=32, radius_px=RADIUS, measured_anchor_pin_px=PIN_RADIUS,
                               max_camera_translation_m=VIRTUAL_MAX_M, min_model_fraction=MIN_PATCH_SUPPORT,
                               min_depth_gap_m=MIN_DEPTH_GAP_M, min_px_gap=MIN_VIEW_GAP_PX,
                               required_virtual_views=MIN_READABLE_VIEWS), scans={})
    if edited:
        summary['source'] = 'only cameras 22, 25, 28, sealed C4 child of frozen MAtCha PLY, unchanged DA3 prior'
    for scan in dict.fromkeys(args.scan):
        mesh, views, evidence_views, finite, path, meta = inputs(r3, evidence, da3, scan)
        if edited:
            mesh, meta = c4_parent(edited, scan, meta)
        _, scene = surface.mesh_scene(mesh, args.threads)
        with np.load(path, allow_pickle=False) as model:
            tasks, samples = scene_attempts(scene, views, evidence_views, finite, model, args.threads)
        d = out / f'scan{scan}'
        values = dict(attempts=len(tasks), potential_readout_tasks=sum(x['samples_clear_in_two_virtual_views'] > 0 for x in tasks),
                      rejected_for={r:sum(r in row['rejected_for'] for row in tasks)
                                    for r in sorted({r for row in tasks for r in row['rejected_for']})}, **meta)
        surface.npz_atomic(d / 'samples.npz', columns=np.array(['tile','x','y','mesh_z_m','alternative_z_m','virtual_views']), samples=samples)
        surface.put(d / 'attempts.json', dict(**values, tasks=tasks, samples_sha256=surface.sha(d / 'samples.npz')))
        summary['scans'][str(scan)] = values
        print('R4-B real', scan, values, flush=True)
    surface.put(out / 'summary.json', summary)


if __name__ == '__main__':
    main()

