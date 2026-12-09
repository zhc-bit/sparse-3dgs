"""Compare first intersections of frozen meshes on identical camera-25 rays."""
import argparse
from pathlib import Path

import numpy as np

from e1.io import load_npz, read_json, sha, write_json
from . import audit, dtu, real


def rays_for_camera(k, pose, size=256):
    v, u = np.indices((size, size))
    uv1 = np.stack([u, v, np.ones_like(u)], axis=-1).astype(float)
    direction = uv1 @ np.linalg.inv(k).T @ pose[:3,:3]
    origin = -pose[:3,:3].T @ pose[:3,3]
    return np.ascontiguousarray(np.concatenate([np.broadcast_to(origin,direction.shape),direction],axis=-1),dtype=np.float32)


def render(mesh, rays):
    import open3d as o3d
    model = o3d.io.read_triangle_mesh(str(mesh))
    if not model.has_triangles():
        raise ValueError(f"Mesh has no triangles: {mesh}")
    r = o3d.t.geometry.RaycastingScene()
    r.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(model))
    z = r.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return np.where(np.isfinite(z) & (z > 0), z, np.nan)


def summarize(depths, gt, measured, anchor):
    valid = np.isfinite(gt) & (gt>0)
    common = np.logical_and.reduce([np.isfinite(z) for z in depths.values()]) & valid
    def error(z, use):
        return float(np.abs(1000*z[use] - gt[use]).mean()) if np.any(use) else None
    result = {}
    for name, z in depths.items():
        hit = np.isfinite(z)
        use = valid & hit
        a = anchor & hit
        delta = 1000*(z[a]-measured[a])
        result[name] = dict(valid_reference=int(valid.sum()), hit_reference=int(use.sum()),
                            coverage=float(use.sum()/valid.sum()) if valid.any() else None,
                            mae_mm=error(z,use), common_pixels=int(common.sum()), common_mae_mm=error(z,common),
                            anchored_rays=int(anchor.sum()), missing_anchor_hits=int((anchor & ~hit).sum()),
                            first_hit_before_anchor_gt5mm=int((delta < -5).sum()),
                            first_hit_beyond_anchor_gt5mm=int((delta > 5).sum()),
                            mean_anchor_abs_diff_mm=float(abs(delta).mean()) if delta.size else None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scan",type=int,required=True)
    p.add_argument("--input",type=Path,required=True,help="MAtCha input directory")
    p.add_argument("--reference",type=Path,required=True,help="sealed matcha_views camera25.npz")
    p.add_argument("--pfm",type=Path,required=True)
    p.add_argument("--mesh",action="append",nargs=2,metavar=("TAG","METRE_PLY"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    meta = read_json(a.input/"input.json")
    if meta["inputs"]["cameras.npz"] != dtu.HASHES[a.scan][0]:
        raise ValueError("Calibration file belongs to a different DTU scene")
    camera = next(v for v in meta["views"] if v["view"] == 25)
    data = load_npz(a.reference)
    if data["view_ids"][0] != 25 or not np.allclose(data["K"],camera["K_depth"]):
        raise ValueError("Reference camera or crop differs")
    a.out.mkdir(parents=True,exist_ok=True)
    rays = rays_for_camera(data["K"],np.array(camera["world_to_camera_m"]))
    meshes = {tag:Path(path) for tag,path in a.mesh}
    if len(meshes) != len(a.mesh) or any(not k.isidentifier() for k in meshes):
        p.error("mesh tags must be distinct identifiers")
    depths = {k:render(path,rays) for k,path in meshes.items()}
    real.save(a.out/"first_hits.npz", **depths)
    # Ground truth enters only after all groups have fixed their rendered predictions.
    gt_sha = dtu.verify_truth(a.pfm,a.scan)
    gt, _ = audit.read_depth(a.pfm)
    result = dict(scan=a.scan,reference_view=25,source_sha=sha(a.reference),gt_sha=gt_sha,
                  meshes={k:sha(v) for k,v in meshes.items()},first_hits_sha=sha(a.out/"first_hits.npz"),
                  groups=summarize(depths,gt,data["spatial"],data["anchor"]))
    write_json(a.out/"metrics.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    main()
