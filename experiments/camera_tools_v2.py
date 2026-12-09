"""Write v2 shared charts using a frozen, per-scene upstream camera replay receipt."""
import argparse
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np

from e1.io import load_npz, read_json, sha, write_json
from . import camera_geometry_v2 as geom


def adapt(inp, native, fields, out, proof_path):
    manifest=read_json(inp/"input.json")
    cams=read_json(native/"cameras.json")
    proof=geom.load_camera_proof(proof_path,native,inp)
    by_name={r["filename"]:r for r in manifest["views"]}
    names=[Path(s).name for s in cams["filepaths"]]
    if len(names)!=3 or set(names)!=set(by_name) or set(fields)!={22,25,28}:
        raise ValueError("All three independent, calibrated reference maps are required")
    inputs=dict(charts=proof["chart"],cameras=proof["json_camera"],data=proof["input"],proof=sha(proof_path),
                source=sha(__file__),geometry=sha(geom.__file__),
                proposals={str(v):[sha(p),key] for v,(p,key) in fields.items()})
    if out.exists():
        receipt=read_json(out/"adapter.json")
        if (receipt["inputs"]!=inputs or receipt["chart_sha256"]!=sha(out/"charts_data.npz")
                or receipt["valid_rays_sha256"]!=sha(out/"valid_rays.npz")):
            raise ValueError("Frozen adapter output changed; use a separate output directory")
        return receipt
    arrays=load_npz(native/"charts_data.npz")
    scale=float(np.asarray(arrays["scale_factor"]).item())
    if not np.isclose(scale,proof["scale"],rtol=1e-9,atol=1e-10):
        raise ValueError("Frozen chart scale changed")
    masks=[]
    details={}
    for i,name in enumerate(names):
        row=by_name[name]
        view=row["view"]
        source,key=fields[view]
        with np.load(source,allow_pickle=False) as data:
            if int(data["view_ids"][0])!=view or not np.allclose(data["K"],row["K_depth"],rtol=1.e-6,atol=1.e-5):
                raise ValueError(f"Incorrect reference-view depth or K for {view}")
            result=geom.transfer(arrays["pts"][i],arrays["depths"][i],scale,data[key],row,cams["cams2world"][i],
                                 proof["views"][str(view)])
        arrays["pts"][i],arrays["depths"][i],mask,details[str(view)]=result
        masks.append(mask)
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(mkdtemp(prefix=out.name+".partial-",dir=out.parent))
    np.savez(stage/"charts_data.npz",**arrays)
    np.savez_compressed(stage/"valid_rays.npz",valid=np.stack(masks),names=np.asarray(names))
    shutil.copytree(native/"sparse",stage/"sparse")
    for asset in ("images","pointmaps","cameras.json","points.ply"):
        src=(native/asset).resolve(strict=True)
        (stage/asset).symlink_to(src,target_is_directory=src.is_dir())
    receipt=dict(inputs=inputs,chart_sha256=sha(stage/"charts_data.npz"),valid_rays_sha256=sha(stage/"valid_rays.npz"),
                 per_view=details,mode="v2: certified native rays intersect the calibrated optical depth plane")
    write_json(stage/"adapter.json",receipt)
    stage.rename(out)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("input","native-scene","out"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--proof",type=Path)
    p.add_argument("--depth",nargs=3,action="append",metavar=("VIEW","NPZ","FIELD"),required=True)
    a=p.parse_args()
    fields={int(n):(Path(f),key) for n,f,key in a.depth}
    if len(fields)!=len(a.depth):
        p.error("Duplicate reference view")
    print(adapt(a.input,a.native_scene,fields,a.out,a.proof or a.native_scene.parent/"camera_replay_v2/verified.json"),flush=True)


if __name__=="__main__":
    main()
