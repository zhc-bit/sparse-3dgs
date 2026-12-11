"""Read-only diagnosis of a sealed B3 candidate at its exact and interior reference probes."""

import argparse
from pathlib import Path

import numpy as np

from . import r5_b3_weak_shape as b3


b2, surface, census, chart = b3.b2, b3.surface, b3.census, b3.chart


def finite(x):
    return float(x) if np.isfinite(x) else None


def first_hit_report(parent_scene, candidate_scene, view, points, face, face_ids, retained, start_inner, threads):
    px, expected = b3.project(view["w2c"], view["K"], points)
    rays = surface.raw_rays(view, px)
    zp, fp, _ = surface.cast(parent_scene, rays, threads)
    za, fa, _ = surface.cast(candidate_scene, rays, threads)
    tolerance = b3.POLICY["probe_recast_tolerance_m"]
    output = []
    for i, pid in enumerate(fa):
        if pid < 0:
            group, physical_parent = "miss", None
        elif pid < start_inner:
            group, physical_parent = ("retained", int(retained[pid])) if pid < len(retained) else ("inset_annulus", face)
        else:
            group, physical_parent = "inset_interior", face
        delta = float(za[i] - zp[i]) if np.isfinite(za[i]) and np.isfinite(zp[i]) else None
        offset = float(za[i] - expected[i]) if np.isfinite(za[i]) else None
        optical_pass = (delta is not None and offset is not None and abs(offset) <= tolerance
                        and abs(delta) >= b3.POLICY["minimum_replayed_depth_change_m"])
        output.append(dict(
            pixel=px[i].tolist() if np.isfinite(px[i]).all() else None,
            target_optical_z_m=finite(expected[i]), parent_depth_m=finite(zp[i]),
            parent_first_face=int(fp[i]), candidate_depth_m=finite(za[i]),
            candidate_first_face=int(pid), face_group=group, physical_parent_face=physical_parent,
            target_error_m=offset, depth_delta_m=delta,
            expected_child_core=int(face_ids[i]) if face_ids[i] >= 0 else None,
            matched_expected_child=bool(face_ids[i] < 0 or pid == face_ids[i]),
            baseline_rule_pass=bool(b2.old.inside(px[i:i+1])[0] and fp[i] == face
                                    and group == "inset_interior" and optical_pass),
            feedback_frozen_predicate_pass=bool(b2.old.inside(px[i:i+1])[0] and fp[i] == face and optical_pass),
        ))
    return output, rays


def trace_arm(scene, original_mesh, candidate_path, view, face, expected_xyz, threads):
    mesh, candidate = surface.mesh_scene(candidate_path, threads)
    orig_xyz, orig_f = np.asarray(original_mesh.vertices), np.asarray(original_mesh.triangles)
    xyz, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    added_index = len(orig_xyz)
    pivot_id = added_index + 3
    keep = np.arange(len(orig_f), dtype=np.int64)
    keep = keep[keep != face]
    np.testing.assert_array_equal(xyz[:added_index], orig_xyz)
    np.testing.assert_array_equal(faces[:len(keep)], orig_f[keep])
    if len(expected_xyz) != len(xyz) - added_index:
        raise ValueError("Archived chart length and actual added PLY vertices differ")
    start_inner = len(keep) + 6
    touching = np.flatnonzero((faces == pivot_id).any(axis=1))
    if not (len(touching) >= 3 and (touching >= start_inner).all()):
        raise ValueError("Malformed center-star triangulation in sealed PLY")
    pivot = xyz[pivot_id]
    center_points = np.stack((expected_xyz[3], pivot, pivot.astype(np.float32).astype(float)))
    checks, rays = first_hit_report(scene,candidate,view,center_points,face,np.full(3,-1),keep,start_inner,threads)
    center = dict(zip(("reconstructed_chart", "actual_serialized_vertex", "serialized_float32_vertex"),checks))
    incident_points, incident_keys = [], []
    for pid in touching:
        indices = faces[pid]
        opposite = xyz[indices[indices != pivot_id]].mean(axis=0)
        for fraction in (.001, .01, .05):
            # Strictly interior in this incident triangle, with known barycentrics.
            incident_points.append((1. - fraction) * pivot + fraction * opposite)
            incident_keys.append((int(pid),fraction))
    star, _ = first_hit_report(scene,candidate,view,np.asarray(incident_points),face,
                               np.asarray([x[0] for x in incident_keys]),keep,start_inner,threads)
    star = [dict(row,barycentric_distance_fraction=keys[1]) for row,keys in zip(star,incident_keys)]
    return dict(
        chart_to_serialized_vertex_max_abs_m=float(np.max(np.abs(xyz[added_index:] - expected_xyz))),
        reconstructed_to_serialized_pivot_distance_m=float(np.linalg.norm(expected_xyz[3] - pivot)),
        serialized_pivot_id=pivot_id, serialized_pivot_m=pivot.tolist(),
        reconstructed_ray_bitwise_identical_to_serialized=bool(np.array_equal(rays[0],rays[1])),
        reconstructed_ray_bitwise_identical_to_float32_vertex=bool(np.array_equal(rays[0],rays[2])),
        retained_face_count=len(keep), incident_inner_faces=[int(i) for i in touching],
        exact=center, adjacent_interior_tested=len(star),
        adjacent_interior_expected_face_hits=sum(row["matched_expected_child"] for row in star),
        adjacent_interior_passes=sum(row["baseline_rule_pass"] for row in star),
        adjacent_interior=star)


def pathunder(root, relative):
    return census.verify_path(root, root / relative)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("r3", "census", "baseline", "out"):
        p.add_argument("--" + x, type=Path, required=True)
    p.add_argument("--scan", type=int, choices=census.SCANS, default=24)
    p.add_argument("--task", default="24-inter_anchor_shape-01")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    r3,census_root,baseline = (census.verify_path(census.ROOT, x) for x in (a.r3,a.census,a.baseline))
    out = census.verify_path(census.ROOT,a.out,strict=False)
    task_dir = pathunder(baseline, f"scan{a.scan}/{a.task}")
    if not a.task.startswith(f"{a.scan}-inter_anchor_shape-") or not a.task.rsplit("-",1)[1].isdigit():
        p.error("Unexpected task identity")
    if any(x == out or x in out.parents for x in (r3,census_root,baseline)) or out.exists() or a.threads < 1:
        p.error("Use a fresh output path and positive threads")
    parent, views, source_sha = surface.load_input(r3,a.scan)
    census.verify_path(census.ROOT,parent)
    task_root = surface.read(pathunder(census_root,"summary.json"))["scans"][str(a.scan)]
    frozen = surface.read(surface.verified(pathunder(census_root,task_root["path"]),task_root["sha256"]))
    baseline_records = surface.read(pathunder(baseline, f"scan{a.scan}/results.json"))
    for field, expected in (("source_sha256",source_sha),("evidence_sha256",frozen["evidence_sha256"]),
                            ("parent_ply_sha256",surface.sha(parent)),("task_manifest_sha256",task_root["sha256"])):
        if baseline_records[field] != expected or (field in frozen and frozen[field] != expected):
            raise ValueError("Sealed census, B3 result, and parent do not match")
    task, = [t for t in frozen['strata']['inter_anchor_shape']['tasks'] if t['task_id'] == a.task]
    baseline_task, = [t for t in baseline_records['rows'] if t['task_id'] == a.task]
    face = int(baseline_task['parent_face'])
    if face != task['center_mesh_face'] or int(baseline_task['source_camera']) != int(task['camera']):
        raise ValueError("B3 candidate and census target do not match")
    archive = surface.verified(pathunder(task_dir,"chart.npz"),baseline_task["chart_sha256"])
    with np.load(archive,allow_pickle=False) as data:
        uv,parent_xyz,q,axis = (data[x] for x in ('uv','parent_xyz_m','positive_controls_m','axis_world'))
    rebuilt = b3.triangular_chart(parent_xyz[:3],uv)
    np.testing.assert_allclose(rebuilt.xyz,parent_xyz,atol=1e-12,rtol=0.)
    mesh,scene = surface.mesh_scene(parent,a.threads)
    details = {}
    for name, sign in (("plus",1.),("minus",-1.)):
        variant=baseline_task['arms'][name]
        path=surface.verified(pathunder(task_dir,variant['file']),variant['sha256'])
        expected=chart.deform(rebuilt,uv,sign*q,axis).xyz
        d=trace_arm(scene,mesh,path,views[task['camera']],face,expected,a.threads)
        d.update(frozen_old_reported_delta_m=variant["reference_optical_depth_change_m"],
                 frozen_old_reported_reference_pass=variant["reference_probe_pass"],
                 frozen_ply_sha256=variant["sha256"])
        details[name]=d
    result=dict(task_id=a.task,scope="Diagnostic only. Preserves the sealed immutable candidates and their eligibility.",
                source_sha256=surface.sha(Path(__file__)), frozen_parent_mesh_sha256=surface.sha(parent),
                frozen_chart_sha256=baseline_task["chart_sha256"], arms=details)
    surface.put(out,result)
    for name,d in details.items():
        print(name, {k:(x["candidate_first_face"],x["face_group"],x["target_error_m"],x["depth_delta_m"])
                     for k,x in d["exact"].items()},
              "interior_expected_hits",d["adjacent_interior_expected_face_hits"],"/",d["adjacent_interior_tested"],flush=True)


if __name__ == "__main__":
    main()

