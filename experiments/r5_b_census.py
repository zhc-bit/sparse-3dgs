"""Freeze new, stratified R5 task locations from the three measured inputs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import real_anchor_surface as surface
from .r4_da3_pilot import ROOT, verify_path


VIEWS = (22, 25, 28)
SCANS = (24, 37, 40, 106)
CATEGORIES = ("real_conflict", "inter_anchor_shape", "boundary_order", "visibility_unresolved")
POLICY = {
    "views": list(VIEWS), "grid_pitch_px": 16, "patch_radius_px": 12,
    "max_per_stratum": 8, "min_separation_m": 0.03,
    "conflict_min_m": 0.005, "layer_jump_m": 0.020,
    "min_local_anchors": 4, "min_bracket_quadrants": 3,
    "min_shape_support": 0.70, "min_boundary_edges": 8,
    "category_order_is_fixed": list(CATEGORIES),
}


def select_disjoint(proposals):
    """Keep independent physical neighborhoods across cameras and categories."""
    selected = []
    receipt = {}
    for kind in CATEGORIES:
        pool = sorted(proposals[kind], key=lambda item: (-item["score"], item["camera"], *item["uv"]))
        accepted = []
        overlapped = 0
        for row in pool:
            center = np.asarray(row["world_m"])
            if any(np.linalg.norm(center - other) < POLICY["min_separation_m"] for other in selected):
                overlapped += 1
                continue
            selected.append(center)
            accepted.append(row)
            if len(accepted) == POLICY["max_per_stratum"]:
                break
        receipt[kind] = dict(eligible=len(pool), selected=len(accepted), rejected_overlap=overlapped,
                             unfilled=POLICY["max_per_stratum"] - len(accepted), tasks=accepted)
    return receipt


def layer_boundary_count(depth):
    hits = np.isfinite(depth)
    edges = 0
    for d1, d2, h1, h2 in ((depth[1:], depth[:-1], hits[1:], hits[:-1]),
                           (depth[:, 1:], depth[:, :-1], hits[:, 1:], hits[:, :-1])):
        pair = h1 & h2
        edges += int(np.count_nonzero(h1 ^ h2))
        edges += int(np.count_nonzero(abs(d1[pair] - d2[pair]) >= POLICY["layer_jump_m"]))
    return edges


def sample_view(scene, camera, view, evidence, finite, threads):
    size = 256
    coords = np.indices((size, size))[::-1].reshape(2, -1).T
    rays = surface.raw_rays(view, coords)
    mesh_z, face, _ = surface.cast(scene, rays, threads)
    mesh_z = mesh_z.reshape(size, size)
    face = face.reshape(size, size)
    g = view["median_m"]
    gvalid = view["mapped_valid"].astype(bool) & (view["alpha"] >= 0.5) & np.isfinite(g) & (g > 0)
    valid = (evidence["status"] == finite) & (evidence["anchor_sides"].sum(1) > 0)
    anchor_uv = evidence["anchor_uv"][valid]
    anchor_id = evidence["anchor_row_id"][valid]
    z, _, _ = surface.cast(scene, surface.raw_rays(view, anchor_uv), threads)
    lower = evidence["lower_z_m"][valid]
    upper = evidence["upper_z_m"][valid]
    deviation = np.maximum(lower - z, z - upper)
    conflict = np.isfinite(z) & (deviation > POLICY["conflict_min_m"])
    proposals = {key: [] for key in CATEGORIES}
    rad = POLICY["patch_radius_px"]
    pitch = POLICY["grid_pitch_px"]
    for y in range(pitch, size - rad, pitch):
        for x in range(pitch, size - rad, pitch):
            iv = y * size + x
            patch = (slice(y-rad, y+rad+1), slice(x-rad, x+rad+1))
            m = mesh_z[patch]
            gv = gvalid[patch]
            hit = np.isfinite(m)
            if not hit.any() and not gv.any():
                continue
            depth = mesh_z[y, x] if np.isfinite(mesh_z[y, x]) else (g[y, x] if gvalid[y, x] else None)
            if depth is None:
                continue
            delta = anchor_uv - [x, y]
            near = np.linalg.norm(delta, axis=1) <= rad
            local_conflict = near & conflict
            n_anchor = int(near.sum())
            outer = near & (np.linalg.norm(delta, axis=1) > 3.0)
            quadrants = {(int(a > 0), int(b > 0)) for a, b in delta[outer]}
            quantile_span = float(np.ptp(np.quantile(m[hit], [.05, .95]))) if hit.any() else None
            edges = layer_boundary_count(m)
            disagreements = hit ^ gv
            joint = hit & gv
            disagreements[joint] |= abs(g[patch][joint] - m[joint]) > POLICY["layer_jump_m"]
            base = dict(camera=camera, uv=[x, y], radius_px=rad,
                        world_m=(rays[iv,:3] + rays[iv,3:]*float(depth)).tolist(),
                        center_mesh_face=int(face[y,x]), measured_anchor_rows=anchor_id[near].tolist(),
                        conflicting_anchor_rows=anchor_id[local_conflict].tolist(),
                        mesh_fraction=float(hit.mean()), gaussian_fraction=float(gv.mean()),
                        layer_edge_count=edges, bracket_quadrants=len(quadrants),
                        local_depth_span_m=quantile_span, input_disagreement_fraction=float(disagreements.mean()))
            if local_conflict.any():
                score = int(local_conflict.sum()) + min(0.5, float(deviation[local_conflict].max()))
                proposals["real_conflict"].append(dict(base, score=score, basis="mesh_misses_measured_interval"))
            if (n_anchor >= POLICY["min_local_anchors"] and near.sum() == outer.sum()
                    and len(quadrants) >= POLICY["min_bracket_quadrants"]
                    and hit.mean() >= POLICY["min_shape_support"] and quantile_span <= .060
                    and not local_conflict.any()):
                proposals["inter_anchor_shape"].append(dict(base, score=len(quadrants)+min(n_anchor,32)/32,
                                                           basis="unmeasured_middle_between_visible_anchors"))
            if edges >= POLICY["min_boundary_edges"]:
                proposals["boundary_order"].append(dict(base, score=edges, basis="depth_jump_or_mesh_boundary"))
            if disagreements.mean() >= .10 and n_anchor <= 3 and not local_conflict.any():
                proposals["visibility_unresolved"].append(dict(base, score=float(disagreements.mean()),
                                                               basis="sparse_observations_and_parent_disagreement"))
    return proposals


def read_evidence(root, scan, source_sha):
    spec = surface.read(root / "evidence_intervals.json")
    run = spec["scans"][str(scan)]
    if run["identity"]["manifest_sha256"] != source_sha:
        raise ValueError("Real evidence does not refer to the parent scene")
    file = surface.verified(verify_path(root, root/run["file"]), run["sha256"])
    views = {}
    for camera, row in surface.read(file)["views"].items():
        file_path = surface.verified(verify_path(root, file.parent/row["file"]), row["sha256"])
        with np.load(file_path, allow_pickle=False) as data:
            views[int(camera)] = {key: data[key] for key in data.files}
    return views, spec["status_codes"]["finite"], run["sha256"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("r3", "evidence", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--scan", type=int, nargs="+", choices=SCANS, default=SCANS)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    r3 = verify_path(ROOT, args.r3)
    evidence = verify_path(ROOT, args.evidence)
    out = verify_path(ROOT, args.out, strict=False)
    if any(out == f or f in out.parents for f in (r3, evidence)) or args.threads < 1:
        p.error("Use an independent output folder and positive threads")
    results = {}
    for scan in dict.fromkeys(args.scan):
        mesh, views, source = surface.load_input(r3, scan)
        verify_path(ROOT, mesh)
        measured, finite, evidence_sha = read_evidence(evidence, scan, source)
        _, scene = surface.mesh_scene(mesh, args.threads)
        proposals = {k: [] for k in CATEGORIES}
        for cam in VIEWS:
            view_set = sample_view(scene, cam, views[cam], measured[cam], finite, args.threads)
            for kind in CATEGORIES:
                proposals[kind].extend(view_set[kind])
        strata = select_disjoint(proposals)
        for category in CATEGORIES:
            for index, task in enumerate(strata[category]["tasks"]):
                task.update(task_id=f"{scan}-{category}-{index:02}", stratum=category, scan=scan)
        folder = out/f"scan{scan}"
        surface.put(folder/"tasks.json", dict(scan=scan, policy=POLICY, strata=strata,
                                              source_sha256=source, evidence_sha256=evidence_sha,
                                              parent_ply_sha256=surface.sha(mesh)))
        results[str(scan)] = dict(counts={k:{i:v for i,v in row.items() if i!="tasks"} for k,row in strata.items()},
                                  path=str((folder/"tasks.json").relative_to(out)),
                                  sha256=surface.sha(folder/"tasks.json"))
        print(scan, {k:row["selected"] for k,row in strata.items()}, flush=True)
    surface.put(out/"summary.json", dict(protocol=POLICY, scans=results,
                scope="Locations only. Evidence/source selected using only three input photographs and their sealed parent geometry. This census grants no execution or query eligibility."))
    required = ("scan","stratum","eligible","selected","rejected_overlap","unfilled")
    tmp = out/"candidate_funnel.csv.partial"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=required)
        writer.writeheader()
        for scan,row in results.items():
            for category,counts in row["counts"].items():
                writer.writerow(dict(scan=scan,stratum=category,**counts))
    tmp.replace(out/"candidate_funnel.csv")


if __name__ == "__main__":
    main()
