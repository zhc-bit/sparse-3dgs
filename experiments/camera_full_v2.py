"""Apply the original full initialization only within support of a verified v2 depth transfer."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from e1.io import load_npz, read_json, sha, write_json
from . import matcha_full


def build(root,scan,data,shared,out):
    record=read_json(shared/"adapter.json")
    mask_file=shared/"valid_rays.npz"
    if sha(mask_file)!=record["valid_rays_sha256"]:
        raise ValueError("Transferred-ray support changed")
    extra=dict(ray_mask_sha256=record["valid_rays_sha256"],ray_adapter_sha256=sha(shared/"adapter.json"),
               full_v2_code=sha(__file__))
    if out.exists():
        note=read_json(out/"custom_init.json")
        if (any(note["inputs"].get(k)!=v for k,v in extra.items())
                or note["inputs"]["shared"]!=sha(shared/"charts_data.npz")
                or note["inputs"]["source"]!=sha(matcha_full.__file__) or note["sha256"]!=sha(out/"charts_data.npz")):
            raise ValueError("Different source or altered full initialization")
        return note
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix=out.name+".partial-") as temp:
        stage=Path(temp)/"payload"
        note=matcha_full.build(root,scan,data,shared,stage)
        with np.load(mask_file,allow_pickle=False) as data:
            valid=data["valid"]
            names=list(data["names"])
        cams=read_json(shared/"cameras.json")
        arrays=load_npz(stage/"charts_data.npz")
        conf=arrays["confs"]
        if names!=[Path(p).name for p in cams["filepaths"]] or valid.shape!=conf.shape or valid.dtype!=np.bool_:
            raise ValueError("Transfer mask differs from current chart raster")
        for i,name in enumerate(names):
            row=note["views"][str(int(Path(name).stem))]
            row["cut_without_verified_transfer"]=int((~valid[i] & (conf[i]>0)).sum())
            conf[i,~valid[i]]=-2.
            row["retained"]=int((conf[i]>0).sum())
            if not row["retained"]:
                raise ValueError("Full initialization has empty support")
        np.savez(stage/"charts_data.npz",**arrays)
        note["sha256"]=sha(stage/"charts_data.npz")
        note["inputs"].update(extra)
        write_json(stage/"custom_init.json",note)
        stage.rename(out)
    return note


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","input","shared-scene","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--scan",type=int,required=True)
    a=p.parse_args()
    print(build(a.root,a.scan,a.input,a.shared_scene,a.out),flush=True)


if __name__=="__main__":
    main()
