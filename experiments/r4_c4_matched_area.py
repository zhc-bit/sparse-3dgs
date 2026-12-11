"""Export frozen area and coverage rankings at the area C4 actually removed."""

import argparse
from pathlib import Path

import numpy as np

from . import r4_a1_face_baselines as baseline
from . import real_anchor_surface as surface


def run(root, scan, action_path, out):
    import open3d as o3d

    source, seal, evidence, _, orderings, hashes = baseline.load_inputs(root, scan)
    actions = surface.read(action_path)
    if actions['scan'] != scan or actions['parent_mesh_sha256'] != hashes['mesh_sha256']:
        raise ValueError('C4 removal budget came from a different scene or original mesh')
    edited = actions.get('edited_mesh_sha256', actions.get('output_mesh_sha256'))
    surface.verified(action_path.parent / 'mesh.ply', edited)
    cap = float(actions['removed_area_m2'])
    area = float(seal['source_area_m2'])
    if not np.isclose(area, actions['original_area_m2'], atol=1e-10, rtol=1e-6):
        raise ValueError('C4 and the archived rankings disagree on original physical area')
    if not 0 <= cap <= area:
        raise ValueError('Invalid C4 physical removal area')
    manifest = out / 'manifest.json'
    identity = dict(scan=scan, script_sha256=surface.sha(Path(__file__)),
                    c4_manifest_sha256=surface.sha(action_path), c4_mesh_sha256=edited,
                    matched_cap_m2=cap, **hashes)
    if manifest.exists():
        record = surface.read(manifest)
        if record['inputs'] != identity:
            raise ValueError('Existing output is sealed with a different C4 area')
        for group, value in record['arms'].items():
            surface.verified(out / group / 'mesh.ply', value['mesh_sha256'])
            surface.verified(out / group / 'removed_face_ids.npz', value['removed_face_ids_sha256'])
        return record

    mesh = o3d.io.read_triangle_mesh(str(source))
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if len(faces) != seal['source_faces']:
        raise ValueError('Unexpected source face count')
    areas = np.zeros(len(faces))
    areas[evidence['original_face_ids']] = evidence['area_m2']
    exports = {}
    for ranking, label in (('area', 'area_cap'), ('hits', 'coverage_cap')):
        ids, ordered_areas = orderings[ranking]
        selected = baseline.select_area(ids, ordered_areas, cap)
        removed = np.zeros(len(faces), dtype=bool)
        removed[selected] = True
        realised = float(areas[selected].sum())
        if realised > cap + 1e-12:
            raise ValueError('Matched control exceeded the C4 area cap')
        folder = out / label
        mesh_hash = surface.write_arm(mesh, source, folder, removed)
        baseline.verify_geometry(folder / 'mesh.ply', verts, faces, removed)
        ids_path = folder / 'removed_face_ids.npz'
        surface.npz_atomic(ids_path, original_triangle_ids=np.flatnonzero(removed))
        exports[label] = dict(mesh_sha256=mesh_hash, removed_face_ids_sha256=surface.sha(ids_path),
                              removed_area_m2=realised, removed=len(selected),
                              utilisation=realised / cap if cap else None)
    record = dict(inputs=identity, source_area_m2=area, arms=exports,
                  policy='Frozen input-view rankings traverse intact faces, skipping oversized faces. '
                         'The actual removed area of C4 determines the cap without using test rays.')
    surface.put(manifest, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r3', type=Path, required=True)
    parser.add_argument('--c4-manifest', type=Path, required=True)
    parser.add_argument('--scan', type=int, choices=surface.DEV, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, action, out = args.r3.resolve(strict=True), args.c4_manifest.resolve(strict=True), args.out.resolve()
    if root == out or root in out.parents or out in root.parents or action.parent == out:
        parser.error('Use a separate control-results directory')
    result = run(root, args.scan, action, out)
    print(result['arms'], flush=True)


if __name__ == '__main__':
    main()

