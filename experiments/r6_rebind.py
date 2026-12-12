"""Re-intersect the unchanged R5 census and rerun 6D/6E after one sealed A0 mesh deletion.

No scores, evaluation masks, held-out views or generated observations are used.
Only the A0 mesh changes. The 7000-step native Gaussian parent does not.
"""
import argparse
import collections
import copy
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from . import r6_candidate_volume as v, r6_candidate_surface as d
from .r4_a1_face_baselines import verify_geometry

s, root, write = v.surface, v.root, v.write
EPS = .0002
UV = np.indices((256, 256))[::-1].reshape(2, -1).T


def audit_child(a, first):
    tag = f'scan{first.scan}'
    stage = root(a.r6/'6A'/tag/'local/staging'/tag)
    raw = root(stage/'derived-r3')
    control = root(a.r6/'controls'/tag)
    manifest = raw/'inputs'/tag
    spec = s.read(root(manifest/'inputs.json'))
    for path in (spec['mesh'], *(r['file'] for r in spec['views'].values())):
        root(s.source_path(manifest, path))
    path, views, digest = s.load_input(raw, first.scan)
    seal = s.verify_seal(control, digest)
    if not s.sha(path) == seal['mesh'] == first.identity['parent_ply_sha256']:
        raise ValueError('Sealed deletion and 6DE do not have the same A0 parent')
    for c in v.VIEWS:
        for k in ('K','w2c','anchor_uv','anchor_xyz_world_m','anchor_sides','side_ids','anchor_side_uv'):
            np.testing.assert_array_equal(views[c][k], first.views[c][k], err_msg=f'Different input {c} {k}')
    child = root(control/'gaussian/mesh.ply')
    with np.load(root(control/'votes.npz'), allow_pickle=False) as z:
        mask = np.isin(z['gaussian_view_bits'], [3, 5, 6, 7]) & ~z['gaussian_protected']
    if mask.shape != (len(first.faces),) or mask.dtype != bool:
        raise ValueError('Invalid deletion mask')
    with np.load(root(control/'gaussian/removed_face_ids.npz'), allow_pickle=False) as z:
        np.testing.assert_array_equal(np.flatnonzero(mask), z['original_triangle_ids'])
    verify_geometry(child, first.verts, first.faces, mask)
    info = dict(input_6A=digest, seal_sha256=s.sha(root(control/'sealed.json')),
                selection='gaussian', original_mesh_sha256=seal['mesh'],
                child_mesh_sha256=seal['arms']['gaussian']['mesh_sha256'],
                removed_ids_sha256=seal['arms']['gaussian']['face_ids_sha256'],
                removed=int(mask.sum()), survivors=int((~mask).sum()))
    return child, np.flatnonzero(~mask), info


def compare_hits(z0, f0, z1, f1, retained):
    # First use the fresh local IDs, and only then translate to physical parent triangles for reporting.
    old, new = f0 >= 0, f1 >= 0
    if not np.array_equal(old, np.isfinite(z0)) or not np.array_equal(new, np.isfinite(z1)):
        raise ValueError('Depth and face masks disagree')
    mapped = np.full_like(f1, -1)
    mapped[new] = retained[f1[new]]
    both = old & new
    same = both & (mapped == f0)
    return dict(rays=int(f0.size), both_missing=(~old & ~new).sum(), lost=(old & ~new).sum(),
                gained=(~old & new).sum(), same_triangle=same.sum(),
                index_only=(same & (f1 != f0)).sum(), switched_triangle=(both & ~same).sum(),
                shifted_depth=(both & (np.abs(z1-z0) > EPS)).sum(),
                changed_depth_or_hit=((old != new) | (np.abs(z1-z0) > EPS)).sum())


def bind(first, child, retained, folder, info):
    out = copy.copy(first)
    out.folder, out.ply = folder, child
    folder.mkdir(parents=True)
    out.identity = dict(first.identity, parent_ply=str(child), parent_ply_sha256=info['child_mesh_sha256'],
                        same_parent_mesh=first.identity['old_ply_sha256'] == info['child_mesh_sha256'],
                        change=info, gaussian_parent='unchanged_native_A0_7000',
                        mesh_parent='sealed_gaussian_deletion', phase='post_deletion')
    out.mesh, out.scene = s.mesh_scene(child, out.threads)
    out.verts, out.faces = np.asarray(out.mesh.vertices), np.asarray(out.mesh.triangles)
    out.book = v.b3.collect_anchors(out.scene, out.views, out.obs, out.threads)
    out.M, out.recast, out.tasks = {}, {}, []
    report = dict(grid={}, anchors={}, tasks=[], depth_guard_m=EPS)
    for c in v.VIEWS:
        rays = s.raw_rays(out.views[c], UV)
        z, f, _ = s.cast(out.scene, rays, out.threads)
        out.M[c] = dict(z=z.reshape(256, 256), face=f.reshape(256, 256))
        old = first.M[c]
        report['grid'][c] = compare_hits(old['z'].ravel(), old['face'].ravel(), z, f, retained)
        np.testing.assert_array_equal(first.book[c][0], out.book[c][0])
        report['anchors'][c] = compare_hits(*first.book[c][1:], *out.book[c][1:], retained)
    for t in first.tasks:
        tid, c, uv = t['task_id'], t['camera'], t['uv']
        x, y = uv
        z = out.M[c]['z'][y, x]
        fid = int(out.M[c]['face'][y, x])
        ray = s.raw_rays(out.views[c], np.array([uv]))[0]
        world = ray[:3] + ray[3:] * z
        # The original census world coordinate is only a fixed 6E exclusion anchor.
        # 6D uses the current first hit and the exact original measured observations.
        out.tasks.append(dict(t, center_mesh_face=fid))
        out.recast[tid] = dict(camera=c, uv=uv, old_center=t['world_m'], world_m=world, new_face=fid,
                               depth_m=z, shift_m=np.linalg.norm(world-t['world_m']))
        before = first.recast[tid]
        oldid = before['new_face']
        mapped = int(retained[fid]) if fid >= 0 else -1
        distance = np.linalg.norm(world-before['world_m'])
        if oldid < 0 or fid < 0:
            status = 'both_missing' if oldid == fid else 'gained' if oldid < 0 else 'lost'
        elif mapped != oldid:
            status = 'switched_triangle'
        else:
            status = 'index_only' if oldid != fid else 'same'
        report['tasks'].append(dict(task_id=tid, stratum=t['stratum'], camera=c, uv=uv,
            before_face=oldid, child_local_face=fid, child_face_in_A0=mapped,
            before_world_m=before['world_m'], child_world_m=world, shift_m=distance, status=status,
            center_moved=bool((oldid < 0) != (fid < 0) or distance > EPS)))
    report['counts'] = dict(registered=len(out.tasks), states=collections.Counter(t['status'] for t in report['tasks']),
                            center_moved=sum(t['center_moved'] for t in report['tasks']),
                            grid_changed=sum(r['changed_depth_or_hit'] for r in report['grid'].values()),
                            anchor_changed=sum(r['changed_depth_or_hit'] for r in report['anchors'].values()))
    write(folder/'identity.json', out.identity)
    write(folder/'recast.json', out.recast)
    write(folder/'address-delta.json', report)
    s.npz_atomic(folder/'parent-work.npz', **{f'{c}_{key}': val for c in v.VIEWS
                for key, val in dict(m_depth=out.M[c]['z'], face=out.M[c]['face'],
                                     g_depth=out.G.parent[c]['z'], alpha=out.G.parent[c]['alpha']).items()})
    return out, report['counts']


def cone_delta(before, after):
    # Rank is not an address. Compare ray, 3D center, actual sampled planes and angular support.
    def key(t):
        return (int(t['camera']), *map(int, t['uv']))
    pairs = []
    used = set()
    for t in before:
        options = [(np.linalg.norm(np.subtract(t['xyz'], r['xyz'])), i)
                   for i, r in enumerate(after) if i not in used and key(t) == key(r)]
        if not options:
            pairs.append(dict(before=t['task_id'], after=None, state='dropped'))
            continue
        delta, i = min(options)
        used.add(i)
        r = after[i]
        z, zz = np.asarray(t['depths']), np.asarray(r['depths'])
        same = delta <= EPS and z.shape == zz.shape and np.all(np.abs(z-zz) <= EPS)
        metadata = all(np.array_equal(t[k], r[k]) for k in ('axis', 'edge', 'empty', 'witness'))
        pairs.append(dict(before=t['task_id'], after=r['task_id'], state='same' if same else 'moved',
                          support_changed=not metadata, shift_m=delta,
                          rank_changed=t['task_id'] != r['task_id']))
    for i, t in enumerate(after):
        if i not in used:
            pairs.append(dict(before=None, after=t['task_id'], state='new'))
    counts = dict(before=len(before), after=len(after), states=collections.Counter(t['state'] for t in pairs),
                  rank_changed=sum(t.get('rank_changed', False) for t in pairs),
                  support_changed=sum(t.get('support_changed', False) for t in pairs))
    return dict(counts=counts, pairs=pairs, before=before, after=after, tolerance_m=EPS)


def original(a, scan):
    tag = f'scan{scan}'
    old = root(a.base/tag/tag if (a.base/tag/tag).is_dir() else a.base/tag)
    maps = root(old/'parent-work.npz')
    identity = s.read(root(old/'identity.json'))
    cones = s.read(root(old/'registered.json'))
    if cones['policy'] != v.clean(v.POLICY):
        raise ValueError('Earlier 6E policy differs')
    if not (identity['source_only'] and identity['zero_action']['rays'] > 0 and
            identity['native_audit']['max_prefix_replay_error'] <= 5e-6):
        raise ValueError('Earlier A0 failed input identity')
    args = copy.copy(a)
    args.out = a.out/'A0'
    args.out.mkdir(exist_ok=True)
    if a.mode == 'addresses':
        class Cache:
            def __init__(self, args, ckpt, views, obs, scan):
                s.verified(ckpt, identity['checkpoint_sha256'])
                self.library = identity['working_prefix_library_sha']
                self.zero, self.native_audit = identity['zero_action'], identity['native_audit']
                self.centers = range(identity['n_gaussians'])
                with np.load(maps, allow_pickle=False) as m:
                    self.parent = {c:dict(z=m[f'{c}_g_depth'], alpha=m[f'{c}_alpha']) for c in v.VIEWS}
        with patch.object(v, 'Gaussian', Cache):
            first = v.Source(args, scan)
    else:
        first = v.Source(args, scan)
    for k in ('scan', 'old_task_sha256', 'checkpoint_sha256', 'inputs_sha256', 'evidence_sha256',
              'parent_ply_sha256', 'registered', 'n_gaussians', 'work_grid', 'views'):
        if identity[k] != v.clean(first.identity[k]):
            raise ValueError(f'Different A0 baseline: {k}')
    replay = dict(identity_sha256=s.sha(old/'identity.json'), map_sha256=s.sha(maps),
                  registered_sha256=s.sha(old/'registered.json'), old_root=str(old),
                  G_rerendered=a.mode != 'addresses', map_replay={})
    with np.load(maps, allow_pickle=False) as m:
        for c in v.VIEWS:
            vals = {}
            for key, x in [('m_depth', first.M[c]['z']), ('g_depth', first.G.parent[c]['z']),
                           ('alpha', first.G.parent[c]['alpha'])]:
                y = m[f'{c}_{key}']
                if x.shape != (256, 256) or y.shape != x.shape:
                    raise ValueError('Grid shape mismatch')
                vals[key+'_diff_gt_5e6'] = int((~np.isclose(x, y, atol=5.e-6, rtol=0, equal_nan=True)).sum())
            vals['face_diff'] = int(np.count_nonzero(m[f'{c}_face'] != first.M[c]['face']))
            replay['map_replay'][c] = vals
    before, stats = v.enumerate_cones(first)
    replay['matches_saved_exactly'] = v.clean(before) == cones['tasks']
    replay['saved_to_current_A0'] = cone_delta(cones['tasks'], before)
    write(first.folder/'registered.json', dict(tasks=before, stats=stats, policy=v.POLICY))
    write(first.folder/'a0-replay.json', replay)
    if any(t['state'] != 'same' for t in replay['saved_to_current_A0']['pairs']):
        raise ValueError('Original 6E registration could not be reproduced. See A0/a0-replay.json')
    return first, before, replay


def surface_run(a, scene):
    start = time.monotonic()
    d.prepare(a, scene)
    rows = []
    for t in scene.tasks:
        if time.monotonic()-start > d.POLICY['scene_budget_s']:
            raise TimeoutError('6D budget reached. Per-task files preserved.')
        row = d.attempt(scene, t)
        if 'abort' in row['plan']:
            row['plan']['abort'] = row['plan']['abort'].replace('_on_A0', '_on_deleted_parent')
        rows.append(row)
        write(scene.folder/t['task_id']/'result.json', row)
        print('post-6D', t['task_id'], row['plan'].get('abort', row['plan'].get('action')), flush=True)
    summary = d.summary(rows)
    summary['seconds'] = time.monotonic()-start
    write(scene.folder/'surface-results.json', dict(identity=scene.identity, summary=summary, rows=rows))
    return summary


def volume_run(scene, tasks, stats):
    start = time.monotonic()
    rows = []
    for t in tasks:
        if time.monotonic()-start > v.POLICY['timeout_s_per_scene']:
            raise TimeoutError('6E budget reached. Per-task files preserved.')
        row = v.check_cone(scene, t)
        row['empty'] = 'unchanged_post_deletion'
        rows.append(row)
        write(scene.folder/t['task_id']/'result.json', row)
        print('post-6E', t['task_id'], row['failures'], row.get('ideal_routes', []), flush=True)
    summary = dict(registered=len(tasks), center_without_M_or_G=sum(t['empty'] for t in tasks),
        free_space_pass=sum('plane_index' in r for r in rows),
        work_G_guard_pass=sum(r.get('guard', {}).get('pass_work_prefix', False) for r in rows),
        ideal_two_frame=sum(r.get('candidate_readable', False) for r in rows),
        joint_preliminary=sum(r.get('preliminary_pass', False) for r in rows),
        query=sum(r['query'] for r in rows), failures=collections.Counter(f for r in rows for f in r['failures']),
        scene_seconds=time.monotonic()-start)
    write(scene.folder/'volume-results.json', dict(identity=scene.identity, summary=summary, rows=rows, stats=stats))
    return summary


def run(a, scan, summary):
    first, before, replay = original(a, scan)
    path, retained, info = audit_child(a, first)
    child, delta = bind(first, path, retained, a.out/f'scan{scan}', info)
    del first
    after, stats = v.enumerate_cones(child)
    volume = cone_delta(before, after)
    write(child.folder/'registered.json', dict(tasks=after, stats=stats, policy=v.POLICY))
    write(child.folder/'cone-delta.json', volume)
    record = dict(binding=delta, cones=volume['counts'], removed=info['removed'],
                  A0_registration_exact=replay['matches_saved_exactly'], A0_maps=replay['map_replay'])
    summary['scans'][scan] = record
    write(a.out/'summary.json', summary)
    print('post-deletion', scan, v.clean(record), flush=True)
    if a.mode in ('full', 'volume'):
        record['volume'] = volume_run(child, after, stats)
        write(a.out/'summary.json', summary)
        print('post-6E', scan, v.clean(record['volume']), flush=True)
    if a.mode in ('full', 'surface'):
        record['surface'] = surface_run(a, child)
        write(a.out/'summary.json', summary)
        print('post-6D', scan, v.clean(record['surface']), flush=True)
    record['complete'] = True
    write(a.out/'summary.json', summary)


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument('--base', type=Path, help='Earlier 6E volume root, default R6/6DEv2/volume')
    p.add_argument('--mode', choices=['addresses','full','surface','volume'], default='addresses')
    x, rest = p.parse_known_args()
    r6 = root(Path(os.environ['R6']))
    base = root(x.base or r6/'6DEv2/volume')
    a = v.begin(rest)
    a.r6, a.base, a.mode = r6, base, x.mode
    if r6 not in a.out.parents or any(p == a.out or p in a.out.parents for p in (base, r6/'controls', r6/'6A')):
        raise ValueError('Use a new independent output in R6')
    summary = dict(scope='First deletion changes only the mesh; real inputs only. No query, generation or commit.',
                   mode=a.mode, surface_policy=d.POLICY, volume_policy=v.POLICY, scans={},
                   code_sha256={Path(f).name:s.sha(Path(f)) for f in (__file__, v.__file__, d.__file__)})
    write(a.out/'summary.json', summary)
    for scan in a.scan:
        run(a, scan, summary)
    if set(a.scan) == set(v.census.SCANS) and sum(r['binding']['registered'] for r in summary['scans'].values()) != 104:
        raise ValueError('Incomplete 104-task census')


if __name__ == '__main__':
    main()
