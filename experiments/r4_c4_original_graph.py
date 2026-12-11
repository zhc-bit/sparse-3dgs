"""C4 coarse-unit control using the original shared-edge triangle graph."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import r4_c4_adaptive as adaptive
from . import r4_c4_connected_patch as v2
from . import r4_c4_local_mesh as local
from . import real_anchor_surface as surface
from .r4_evidence_intervals import SERVER_ROOT, inside


RULE = dict(v2.POLICY, component='Original triangles linked only across a common original edge',
            component_evidence='Whole original triangle must fit in one certified footprint. Connected components require two cameras and two distinct tracks.',
            geometry='Remove intact original triangles only. An intact face with a protected hit cannot be removed.',
            cap_handling='Skip original components too large for the remaining area; never split an original graph unit')


def face_witness_fit(triangle, view, measured, old_point):
    if np.linalg.norm(triangle - old_point, axis=1).max() > RULE['footprint_m']:
        return False
    if np.any(local.camera_points(view, triangle)[:, 2] <= 0):
        return False
    px = local.projected(view, triangle)
    return np.isfinite(px).all() and np.linalg.norm(px - measured, axis=1).max() <= RULE['footprint_px']


def propose(mesh, views, witness, locks, area):
    faces, xyz = np.asarray(mesh.triangles), np.asarray(mesh.vertices)
    grouped = defaultdict(list)
    for face, cam, track, uv, hit in witness:
        grouped[face].append((cam, track, uv, hit))
    protected = {int(face) for _, _, indices, _, _ in locks.values() for face in indices}
    eligible = {}
    counts = dict(original_faces_with_witness=len(grouped), original_faces_after_max_edge=0,
                  original_faces_after_protection=0, original_faces_inside_footprint=0,
                  original_graph_components=0, supported_components=0, over_remaining_area_cap=0)
    for face, events in sorted(grouped.items()):
        tri = xyz[faces[face]]
        if np.linalg.norm(tri - np.roll(tri, 1, axis=0), axis=1).max() > RULE['max_child_edge_m']:
            continue
        counts['original_faces_after_max_edge'] += 1
        if face in protected:
            continue
        counts['original_faces_after_protection'] += 1
        if any(face_witness_fit(tri, views[cam], uv, hit) for cam, _, uv, hit in events):
            # Every listed ray originally intersects this intact face. The same
            # rule as adaptive C4 permits an extra ray inside a supported cell
            # to qualify the component even when it was not the covering ray.
            eligible[face] = {(cam, row) for cam, row, _, _ in events}
    counts['original_faces_inside_footprint'] = len(eligible)
    components = []
    for comp in v2.connected_components(faces, eligible):
        counts['original_graph_components'] += 1
        support = frozenset().union(*(eligible[i] for i in comp))
        if not v2.enough(support):
            continue
        counts['supported_components'] += 1
        components.append((comp, support, float(local.areas(xyz[faces[comp]]).sum())))
    cap = min(RULE['max_edit_area_m2'], RULE['max_edit_surface_fraction'] * area)
    selected, spent = [], 0.0
    for comp, support, budget in sorted(components, key=lambda x: (-len(x[1]), x[2], int(x[0][0]))):
        if not 0 < budget <= cap - spent:
            counts['over_remaining_area_cap'] += 1
            continue
        selected.append((comp, support, budget))
        spent += budget
    return selected, counts, cap


def inspect_components(mesh, selected, brackets, locks, threads):
    import open3d as o3d

    reviewed = []
    by_cam = {cid: {int(j): i for i, j in enumerate(brackets[cid][3])} for cid in surface.VIEWS}
    n = len(mesh.triangles)
    for _ in range(RULE['max_posterior_rounds']):
        if not selected:
            break
        mask = np.zeros(n, dtype=bool)
        mask[np.concatenate([c[0] for c in selected])] = True
        if mask.all():
            reviewed.append(dict(action='rollback_empty_mesh'))
            break
        trial = o3d.geometry.TriangleMesh(mesh)
        trial.remove_triangles_by_mask(mask)
        scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(trial))
        protected = {}
        for cid, (ray, _, _, lo, hi) in locks.items():
            z, _, _ = surface.cast(scene, ray, threads)
            protected[str(cid)] = dict(protected=len(z), violated=int((~local.in_interval(z, lo, hi)).sum()))
        if any(i['violated'] for i in protected.values()):
            reviewed.append(dict(protected=protected, action='rollback_all_protection_violation'))
            break
        results, kept = [], []
        for comp, support, area in selected:
            resolved = set()
            for cid in surface.VIEWS:
                ray, lo, hi, rows, original = brackets[cid]
                take = np.array([by_cam[cid][j] for c, j in sorted(support) if c == cid], dtype=np.int64)
                if not np.isin(original[take], comp).all():
                    raise ValueError('Witness belongs to a different original component')
                z, _, _ = surface.cast(scene, ray[take], threads)
                for i in take[local.in_interval(z, lo[take], hi[take])]:
                    resolved.add((cid, int(rows[i])))
            accepted = v2.enough(resolved)
            results.append(dict(original_face_ids=comp.tolist(), area_m2=area,
                                tested_rays=[list(r) for r in sorted(support)],
                                interval_hits=[list(r) for r in sorted(resolved)], accepted=accepted))
            if accepted:
                kept.append((comp, support, area))
        reviewed.append(dict(protected=protected, components=results))
        if len(kept) == len(selected):
            return mask, len(kept), reviewed
        selected = kept
    return np.zeros(n, dtype=bool), 0, reviewed


def run(r3, evidence, out, scan, allowed, threads):
    path, parent_sha, view, intervals, source, measured = local.load_frozen(r3, evidence, scan, allowed)
    folder = (out / f'scan{scan}').resolve()
    if out not in folder.parents:
        raise ValueError('Scene directory escapes experiment output')
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'manifest.json'
    identity = dict(input_manifest_sha256=source, evidence_sha256=measured,
                    script_sha256=surface.sha(Path(__file__)), adaptive_comparator_sha256=surface.sha(Path(adaptive.__file__)),
                    v2_sha256=surface.sha(Path(v2.__file__)), v1_sha256=surface.sha(Path(local.__file__)), policy=RULE)
    provenance = folder / 'face_provenance.npz'
    if receipt.exists():
        done = surface.read(inside(receipt, allowed))
        if done['identity'] != identity or done['parent_mesh_sha256'] != parent_sha:
            raise ValueError('Existing control output has a different parent or protocol')
        surface.verified(inside(folder / 'mesh.ply', allowed), done['edited_mesh_sha256'])
        surface.verified(inside(provenance, allowed), done['provenance_sha256'])
        return done
    started = time.monotonic()
    mesh, scene = surface.mesh_scene(path, threads)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    n = len(faces)
    area = float(sum(local.areas(vertices[faces[j:j+65536]]).sum() for j in range(0, n, 65536)))
    witness, tracks, locks, seen = local.observe(scene, view, intervals, threads)
    components, funnel, cap = propose(mesh, view, witness, locks, area)
    remove, accepted, review = inspect_components(mesh, components, tracks, locks, threads)
    digest = surface.write_arm(mesh, path, folder, remove)
    surface.npz_atomic(provenance, parent_triangle_id=np.flatnonzero(~remove),
                       removed_child_xyz_m=vertices[faces[remove]], removed_child_parent_triangle_id=np.flatnonzero(remove))
    result = dict(scan=scan, identity=identity, parent_mesh_path=str(path), parent_mesh_sha256=parent_sha,
                  edited_mesh_sha256=digest, provenance_sha256=surface.sha(provenance),
                  original_area_m2=area, removed_area_m2=float(local.areas(vertices[faces[remove]]).sum()),
                  edit_area_cap_m2=cap, removed_children=int(remove.sum()), source_triangles=n,
                  output_triangles=n-int(remove.sum()), accepted_components=accepted, observations=seen,
                  funnel=funnel, trial_review=review, action='edit' if accepted else 'rollback' if components else 'abstain',
                  elapsed_seconds=time.monotonic()-started,
                  interpretation='Original-face/shared-edge and tessellation-unit control. Adaptive C4 itself uses within-parent connectivity; this control does not isolate topology-independent association.')
    surface.put(receipt, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('r3', 'evidence', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--scan', nargs='+', type=int, choices=surface.DEV, default=surface.DEV)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--allowed-root', type=Path, default=SERVER_ROOT)
    a = p.parse_args()
    allowed = a.allowed_root.resolve(strict=True)
    r3, e = inside(a.r3, allowed), inside(a.evidence, allowed)
    out = a.out.resolve()
    if (allowed not in out.parents or any(x == out or x in out.parents for x in (r3,e))
            or a.threads < 1 or len(set(a.scan)) != len(a.scan)):
        p.error('Use an isolated directory, positive threads and distinct scenes')
    for scan in a.scan:
        result = run(r3, e, out, scan, allowed, a.threads)
        print(f'C4-original-graph scan{scan}: {result["action"]}, {result["funnel"]}', flush=True)


if __name__ == '__main__':
    main()
