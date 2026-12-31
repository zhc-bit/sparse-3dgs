"""Read-only R182 distance diagnostic. Pipe stdout to a NEW file outside the sealed evaluation.

The final transform, scene crop, vertex policy and voxel size are reused for every
cutoff. No ICP, training, threshold selection, downloads or official score writes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOTS = (Path("/UNICOMFS/sysu_xdliang_5/VRLab"),
         Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab"))
MESH = {
    "R182": ("Pile", "Pile/surface_world.ply"),
    "R182-MAtCha": ("MAtCha", "mesh/tetra_mesh_binary_search_7.ply"),
    "R182-FatesGS": ("FatesGS", "mesh/surface_world.ply"),
}
TAU = {"Truck": .005, "Caterpillar": .005, "Barn": .01, "Ignatius": .003}
FACTORS = (.5, 1., 2., 4., 10.)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    need(p.resolve() == p and p.is_file(), "unsafe or missing " + str(p))
    h = hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def obj(p, expected=None):
    digest = sha(p)
    need(expected is None or digest == expected, "changed " + str(p))
    return json.loads(p.read_bytes())


def distribution(v, tau):
    dist = np.array(v, dtype=np.float64, copy=True)
    need(dist.ndim == 1 and dist.size > 0 and np.isfinite(dist).all()
         and dist.min() >= 0, "invalid nearest distances")
    dist.sort()
    grid = np.arange(201, dtype=float) / 20.
    counts = np.searchsorted(dist, grid*tau, side="left")
    median, q90 = np.quantile(dist, [.5, .9])
    return dict(n=len(dist), median_mm=float(median*1000), p90_mm=float(q90*1000),
                cumulative_hits=counts.tolist(), cumulative_fraction=(counts / len(dist)).tolist(),
                outside_10tau=int(len(dist)-counts[-1]))


def summarize(s, g, result):
    tau = result["tau_m"]
    rows = []
    for x in FACTORS:
        i = int(x*20)
        a, b = s["cumulative_hits"][i], g["cumulative_hits"][i]
        p, r = a/s["n"], b/g["n"]
        f = 2*p*r/(p+r) if p+r else 0.
        rows.append(dict(factor=x, cutoff_mm=x*tau*1000, hits_source=a, hits_target=b,
                         precision=p, recall=r, f1=f))
    for metric in ("precision", "recall", "f1"):
        need(rows[1][metric] == result[metric],
             f"1x reproduction failed: {metric} {rows[1][metric]} != {result[metric]}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path, help="absolute path to result.json or its enclosing eval-*")
    p.add_argument("--sha256", required=True, help="original R182_SCORE result.json SHA256")
    a = p.parse_args()
    root = Path(os.environ["R"])
    need(root.resolve() == root and any(k in root.parents for k in ROOTS), "workspace")
    path = a.result if a.result.name == "result.json" else a.result/"result.json"
    d = path.parent
    need(path.resolve() == path and root/"eval/R182" in d.parents and d.name.startswith("eval-"),
         "expected an R182 evaluation")
    result = obj(path, a.sha256.lower())
    seal, truth, alignment = (obj(d/name) for name in ("seal.json", "truth.json", "alignment.json"))
    scene, attempt = result["scene"], Path(seal["attempt"])
    key = attempt.parent.parent.name
    need(scene in TAU and key in MESH and attempt.parent == root/"out"/key/scene
         and attempt.resolve() == attempt and attempt.name.startswith("attempt-"), "attempt")
    method, relative = MESH[key]
    base = root/"eval/R182"/scene
    need(d.parent == base/method/attempt.name or
         (method == "Pile" and d.parent == base/attempt.name), "path and seal disagree")
    need(seal.get("method", method) == method and seal.get("scene", scene) == scene
         and result.get("input_sha256", seal["input_sha256"]) == seal["input_sha256"], "identity")
    complete = obj(attempt/"complete.json", seal["complete_sha256"])
    world = complete["world"]
    mesh = attempt/relative
    need(complete["config"]["scene"] == scene and world["sources"] == 10 and
         sha(mesh) == seal["mesh_sha256"] == world["sha"] == complete["files"][relative], "mesh seal")
    laser, crop = base/(scene+".ply"), base/(scene+".json")
    for file in (laser, crop):
        need(sha(file) == truth["sha256"][file.name], "reference changed " + file.name)
    tau = result["tau_m"]
    need(tau == TAU[scene] and result["voxel_m"] == .5*tau and alignment["aligned"] and
         alignment["original_to_gt"] == result["initial"] and len(result["registrations"]) == 3,
         "unexpected original protocol")
    tr = np.array(result["registrations"][-1]["transform"], dtype=np.float64)
    need(tr.shape == (4,4) and np.isfinite(tr).all() and np.allclose(tr[3], [0.,0.,0.,1.]),
         "invalid final transform")
    import open3d as o
    need(o.__version__ == result["open3d"], "use the original Open3D environment")
    o.utility.set_verbosity_level(o.utility.VerbosityLevel.Error)
    volume = o.visualization.read_selection_polygon_volume(str(crop))
    t = o.io.read_triangle_mesh(str(mesh))
    need(len(t.vertices) == world["vertices"] and len(t.triangles) == world["faces"], "mesh counts")
    t.remove_unreferenced_vertices()
    need(len(t.vertices) == result["source_vertices"], "source vertices")
    c = o.geometry.PointCloud()
    c.points = o.utility.Vector3dVector(np.asarray(t.vertices))
    del t
    c.transform(tr)
    source = volume.crop_point_cloud(c).voxel_down_sample(.5*tau)
    del c
    l = o.io.read_point_cloud(str(laser))
    need(len(l.points) == result["laser_points"], "reference size")
    c = o.geometry.PointCloud()
    c.points = o.utility.Vector3dVector(np.asarray(l.points))
    del l
    target = volume.crop_point_cloud(c).voxel_down_sample(.5*tau)
    del c
    need(len(source.points) == result["evaluated_source"] and
         len(target.points) == result["evaluated_target"], "original sample counts not reproduced")
    s = distribution(source.compute_point_cloud_distance(target), tau)
    g = distribution(target.compute_point_cloud_distance(source), tau)
    rows = summarize(s, g, result)
    need(sha(path) == a.sha256.lower(), "result changed during read")
    report = dict(scene=scene, method=method, diagnostic_only=True, exact_1x_reproduction=True,
                  original_result=str(path), result_sha256=a.sha256.lower(), mesh_sha256=world["sha"],
                  source_manifest_sha256=seal["input_sha256"], script_sha256=sha(Path(__file__).absolute()),
                  open3d=o.__version__, transform=tr.tolist(), fixed_voxel_mm=500*tau, tau_mm=1000*tau,
                  comparator="distance < cutoff", thresholds=rows,
                  cdf_cutoff_mm=(np.arange(201, dtype=float)/20*tau*1000).tolist(),
                  source_to_laser=s, laser_to_source=g)
    print(json.dumps(report, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
