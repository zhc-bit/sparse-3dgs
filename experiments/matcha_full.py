"""Compose all three measured initial depth charts with partition and discontinuity cuts."""
import argparse
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np

from e1.io import load_npz, read_json, sha, write_json
from . import real


def surface_support(uv, z, labels):
    pix = np.floor(uv + .5).astype(int)
    inside = np.isfinite(z) & (z > 0) & (pix >= 0).all(axis=-1) & (pix < 256).all(axis=-1)
    assigned = np.zeros(z.shape, labels.dtype)
    assigned[inside] = labels[pix[...,1][inside], pix[...,0][inside]]
    invalid = ~inside | (assigned<=0)
    # Upstream can mask vertices. Cutting both boundary endpoints conservatively
    # removes triangles incident to a cross-chart or >10% depth edge.
    edge = np.zeros(z.shape,bool)
    nearby = ((np.s_[:-1,:],np.s_[1:,:]), (np.s_[:,:-1],np.s_[:,1:]),
              (np.s_[:-1,1:],np.s_[1:,:-1]), (np.s_[:-1,:-1],np.s_[1:,1:]))
    for a, b in nearby:
        mismatch = ((assigned[a] != assigned[b]) |
                    (np.abs(z[a]-z[b]) > 0.10*np.minimum(z[a],z[b])))
        mismatch &= ~invalid[a] & ~invalid[b]
        edge[a] |= mismatch
        edge[b] |= mismatch
    return ~invalid & ~edge, inside, edge


def build(root, scan, data, shared, out):
    inputs = read_json(data / "input.json")
    cameras = read_json(shared / "cameras.json")
    manifest = read_json(shared / "adapter.json")
    names = [Path(p).name for p in cameras["filepaths"]]
    by_name = {r["filename"]:r for r in inputs["views"]}
    if (len(names)!=3 or set(names)!=set(by_name) or set(manifest["per_view"])!={"22","25","28"}
            or manifest["chart_sha256"]!=sha(shared/"charts_data.npz")):
        raise ValueError("Expected the validated three-depth shared chart export")
    arrays = load_npz(shared/"charts_data.npz")
    scale = float(np.asarray(arrays["scale_factor"]).item())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid native chart scale")
    provenance = dict(shared=manifest["chart_sha256"], source=sha(__file__), primitives=sha(real.__file__),
                      inputs=sha(data/"input.json"), camera=sha(shared/"cameras.json"), scan=scan, features={})
    masks, records = [], {}
    for i, name in enumerate(names):
        row = by_name[name]
        view = row["view"]
        scope = root if (view==25 and scan in (55,63,65,69,83,97)) else (
            root/"runs"/"matcha-views"/f"independent-reference-{view}")
        folder = scope/"runs/dtu_e1"/f"scan{scan}"
        note = read_json(folder/"features.json")
        file = folder/"features.npz"
        if note["ids"][0]!=view or note["sha256"]!=sha(file) or int(note["scan"])!=scan:
            raise ValueError("Features differ from chart camera or frozen input")
        provenance["features"][str(view)] = note["sha256"]
        with np.load(file,allow_pickle=False) as f:
            if not np.allclose(f["K"][0],row["K_depth"]):
                raise ValueError("Camera changed in chart support estimation")
            labels = real.charts(f["mono"])["edge"]
        pose = np.asarray(row["world_to_camera_m"])
        if not np.allclose(np.linalg.inv(cameras["cams2world"][i]),pose,rtol=1e-5,atol=2e-5):
            raise ValueError("Camera pose mismatch")
        xyz = arrays["pts"][i].astype(float)/scale @ pose[:3,:3].T + pose[:3,3]
        xyz1 = xyz @ np.asarray(row["K_depth"]).T
        uv = xyz1[...,:2] / np.maximum(xyz1[...,2:3],1e-12)
        keep, inside, edges = surface_support(uv,xyz[...,2],labels)
        if not keep.any():
            raise ValueError(f"View {view} has no back-end surface support")
        masks.append(keep)
        records[str(view)] = dict(total=int(keep.size), inside=int(inside.sum()),
                                  cut_near_edge=int(edges.sum()), retained=int(keep.sum()))
    if out.exists():
        done = read_json(out/"custom_init.json")
        if done["inputs"]!=provenance or sha(out/"charts_data.npz")!=done["sha256"]:
            raise ValueError("Full initialization changed; use a fresh output")
        return done
    out.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(mkdtemp(prefix=out.name+".partial-",dir=out.parent))
    arrays["confs"] = np.where(np.stack(masks),4.,-2.).astype(arrays["confs"].dtype)
    arrays["prior_depths"] = arrays["depths"].copy()
    np.savez(stage/"charts_data.npz",**arrays)
    shutil.copytree(shared/"sparse",stage/"sparse")
    for name in ("images","pointmaps","cameras.json","points.ply"):
        p=(shared/name).resolve(strict=True)
        (stage/name).symlink_to(p,target_is_directory=p.is_dir())
    result = dict(inputs=provenance,sha256=sha(stage/"charts_data.npz"),views=records,
                  construction="metric prior and chart depths; confidence four within own gated support; conservative vertex cuts",
                  confidence_valid=4.,confidence_outside=-2.,max_neighbour_relative_jump=.10)
    write_json(stage/"custom_init.json",result)
    stage.rename(out)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","input","shared-scene","out"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--scan",type=int,required=True)
    a=p.parse_args()
    print(build(a.root.resolve(strict=True),a.scan,a.input,a.shared_scene,a.out),flush=True)


if __name__=="__main__":
    main()
