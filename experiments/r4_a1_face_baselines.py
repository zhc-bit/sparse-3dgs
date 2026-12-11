"""Materialize Round 3 face-ranking controls from frozen input-view evidence."""

import argparse
from pathlib import Path

import numpy as np

from . import face_rank_attribution as ranks
from . import real_anchor_surface as surface


def checked_ids(ids, nfaces, name):
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or np.any(ids >= nfaces) or np.any(ids < 0)):
        raise ValueError(f"Invalid original triangle IDs for {name}")
    return ids.astype(np.int64)


def select_area(ordered_ids, ordered_areas, max_area):
    """Traverse the frozen ranking; skip triangles too large for the remaining budget."""
    remaining = max_area
    chosen = []
    for face, area in zip(ordered_ids, ordered_areas):
        if 0 < area <= remaining:
            chosen.append(face)
            remaining -= area
    return np.asarray(chosen, dtype=np.int64)


def load_inputs(root, scan):
    frozen = root / "metrics" / "local-surface" / f"scan{scan}"
    attributed = root / "metrics" / "face-attribution" / f"scan{scan}"
    seal_path = frozen / "sealed.json"
    overlap_path = attributed / "overlap.json"
    seal = surface.verify_seal(frozen, surface.sha(root / "inputs" / f"scan{scan}" / "inputs.json"))
    overlap = surface.read(overlap_path)
    identity = overlap["inputs"]
    if (scan != seal["scan"] or scan != identity["scan"] or identity["inputs"] != seal["input_manifest"]
            or identity["strict_seal"] != surface.sha(seal_path) or identity["original_mesh"] != seal["mesh"]
            or identity["code"] != surface.sha(Path(ranks.__file__)) or identity["policy"] != ranks.POLICY):
        raise ValueError("Face ranking does not trace to the frozen Round 3 surface")
    source = surface.verified(frozen / "original" / "mesh.ply", seal["mesh"])
    ranking_path = surface.verified(attributed / "rankings.npz", overlap["rankings_sha256"])
    with np.load(ranking_path, allow_pickle=False) as saved:
        evidence = {key: saved[key] for key in saved.files}
    nfaces = seal["source_faces"]
    visible = checked_ids(evidence["original_face_ids"], nfaces, "visible pool")
    area, hits = evidence["area_m2"], evidence["hits_22_25_28"]
    if (nfaces != overlap["source_faces"] or len(visible) != overlap["visible_faces"]
            or area.shape != visible.shape or not np.isfinite(area).all() or np.any(area < 0)
            or hits.shape != (len(visible), 3) or hits.dtype.kind not in "iu"
            or np.any(hits < 0) or np.any(hits.sum(axis=1) <= 0)
            or hits.sum(axis=0).tolist() != overlap["hit_pixels_by_view"]):
        raise ValueError("Invalid frozen visibility or area statistics")
    arms = {"original": np.empty(0, dtype=np.int64)}
    for name in ("gaussian", "anchor_gaussian"):
        with np.load(frozen / name / "removed_face_ids.npz", allow_pickle=False) as saved:
            ids = checked_ids(saved["original_triangle_ids"], nfaces, name)
        if (len(ids) != seal["arms"][name]["removed"] or not np.array_equal(ids, evidence[name])
                or not np.all(np.isin(ids, visible))):
            raise ValueError(f"Frozen {name} selection changed")
        arms[name] = ids
    k = len(arms["anchor_gaussian"])
    if k != overlap["budget"]:
        raise ValueError("Matched edit budget disagrees with frozen joint selection")
    orderings = {}
    for name, values, field in (("area", area, "area_rank"), ("hits", hits.sum(axis=1), "occupancy_rank")):
        order = np.lexsort((visible, -values))
        if not np.array_equal(evidence[field][order], np.arange(1, len(visible) + 1)):
            raise ValueError(f"Frozen {name} rank order changed")
        label = f"{name}_top_k"
        arms[label] = visible[order[:k]]
        if not np.array_equal(arms[label], evidence[label]):
            raise ValueError(f"Could not reproduce {label}")
        orderings[name] = visible[order], area[order]
    return source, seal, evidence, arms, orderings, dict(
        mesh_sha256=seal["mesh"], strict_seal_sha256=identity["strict_seal"],
        attribution_sha256=surface.sha(overlap_path), rankings_sha256=surface.sha(ranking_path),
    )


def verify_geometry(path, vertices, faces, remove):
    """Verify output triangles are exactly the survivors in original triangle order."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    out_vertices = np.asarray(mesh.vertices)
    out_faces = np.asarray(mesh.triangles)
    survivors = np.flatnonzero(~remove)
    if len(out_faces) != len(survivors) or not np.isfinite(out_vertices).all():
        raise ValueError(f"Incorrect survivor count or invalid coordinates in {path}")
    for start in range(0, len(survivors), 65536):
        batch = slice(start, start + 65536)
        if not np.array_equal(out_vertices[out_faces[batch]], vertices[faces[survivors[batch]]]):
            raise ValueError(f"Coordinates, orientation or source triangle order changed in {path}")


def run(root, scan, out, fractions):
    import open3d as o3d

    source, seal, evidence, selections, orderings, hashes = load_inputs(root, scan)
    identity = dict(scan=scan, **hashes, script_sha256=surface.sha(Path(__file__)),
                    fractions=fractions, k=len(selections["anchor_gaussian"]))
    manifest = out / "manifest.json"
    if manifest.exists():
        existing = surface.read(manifest)
        if existing["inputs"] != identity:
            raise ValueError("Output already belongs to another frozen selection")
        for name, arm in existing["arms"].items():
            surface.verified(out / name / "mesh.ply", arm["mesh_sha256"])
            surface.verified(out / name / "removed_face_ids.npz", arm["removed_face_ids_sha256"])
        return existing
    mesh = o3d.io.read_triangle_mesh(str(source))
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    visible = evidence["original_face_ids"]
    if len(faces) != seal["source_faces"] or not np.isfinite(vertices).all():
        raise ValueError("Invalid source faces or vertices")
    a, _, _, _ = ranks.triangle_measures(vertices, faces[visible])
    np.testing.assert_allclose(a, evidence["area_m2"], rtol=1.e-12, atol=1.e-18)
    areas = np.zeros(len(faces))
    areas[visible] = a
    budgets = {}
    for f in fractions:
        limit = f * seal["source_area_m2"]
        for name, (ordered, ordered_areas) in orderings.items():
            label = f"{name}_area_frac_{f:.12g}"
            if label in selections:
                raise ValueError("Area fractions require unique output labels")
            selections[label] = select_area(ordered, ordered_areas, limit)
            budgets[label] = limit
    arms = {}
    for name, ids in selections.items():
        remove = np.zeros(len(faces), dtype=bool)
        remove[ids] = True
        folder = out / name
        mesh_hash = surface.write_arm(mesh, source, folder, remove)
        verify_geometry(folder / "mesh.ply", vertices, faces, remove)
        ids_path = folder / "removed_face_ids.npz"
        surface.npz_atomic(ids_path, original_triangle_ids=np.flatnonzero(remove))
        removed_area = float(areas[ids].sum())
        budget = budgets.get(name)
        if budget is not None and removed_area > budget + 1.e-12:
            raise ValueError(f"{name} exceeded its area budget")
        arms[name] = dict(mesh_sha256=mesh_hash, removed_face_ids_sha256=surface.sha(ids_path),
                          removed=len(ids), surviving=len(faces) - len(ids),
                          removed_area_m2=removed_area, area_limit_m2=budget)
        print(f"scan{scan} {name}: removed={len(ids)} area_m2={removed_area:.8g}", flush=True)
    record = dict(inputs=identity, arms=arms, source_area_m2=seal["source_area_m2"],
                  area_policy="fixed fraction of full original mesh area; skip candidates exceeding remainder")
    surface.put(manifest, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Frozen Round 3 run")
    parser.add_argument("--scan", type=int, choices=surface.DEV + surface.SEEN, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New per-scene output folder outside the frozen run")
    parser.add_argument("--area-fractions", type=float, nargs="+", default=[],
                        help="Predeclared fixed fractions of the original total mesh area")
    args = parser.parse_args()
    root, out = args.run.resolve(strict=True), args.out.resolve()
    if out == root or root in out.parents or out in root.parents:
        parser.error("Choose a separate output directory outside the frozen run")
    if (any(not 0 < f < 1 for f in args.area_fractions)
            or len(set(args.area_fractions)) != len(args.area_fractions)):
        parser.error("Area fractions must be distinct and between zero and one")
    run(root, args.scan, out, args.area_fractions)


if __name__ == "__main__":
    main()

