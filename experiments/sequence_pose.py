"""Recover each new official/positive clip's learned poses once with the seed-23 readout."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from e1.io import load_npz,read_json,sha
from . import cami_interface,interface_geometry as geom,pose_probe
from .candidate_track_replay import checked,ident,put_npz
from .dtu import SCANS
from .heldout_surface_truth import atomic_json


def locate(roots,rel,file,expected=None):
    matches=[r/rel for r in roots if (r/rel/file).is_file() and (not expected or sha(r/rel/file)==expected)]
    if not matches or len({sha(d/file) for d in matches})!=1:raise ValueError(f"Missing or inconsistent {rel/file}")
    return matches[0]


def source(roots,scene,seed):
    rel=Path(scene)/"official"/f"seed{seed}"/"positive"
    d=locate(roots,rel,"complete.json");done=read_json(d/"complete.json");cfg=done["identity"]
    if (cfg["entry"],cfg["reference"],cfg["motion"],cfg["seed"])!=("official",scene,"positive",seed):
        raise ValueError("Unexpected official sample identity")
    checked(d,"metrics.json",{"metrics.json":done["metrics"]})
    gen=read_json(checked(d,"generated.json",{"generated.json":done["generated"]}))
    clip=d/gen["folder"]
    for name,key in (("generation.json","generation_sha256"),("conditioned.npz","conditioned_sha256"),("conditioning.json","caption_sha256")):
        checked(clip,name,{name:gen[key]})
    rgb,fh=pose_probe.load_frames(clip)
    if fh!=read_json(d/"metrics.json")["frame_digest"]:raise ValueError("RGB and recovered interface metadata differ")
    cond=load_npz(clip/"conditioned.npz");caption=read_json(clip/"conditioning.json")
    # Use array content instead of ZIP container metadata for equality across sampling runs.
    fingerprint=dict(settings={k:v for k,v in cfg.items() if k!="seed"},model_inputs={k:geom.digest(v) for k,v in cond.items()},
        caption_and_sampler=caption,camera_command_file=sha(clip/"camera.txt"))
    return rgb,dict(seed=seed,scene=scene,pixels=fh,condition=ident(fingerprint),conditioning=fingerprint,
                    receipt=sha(d/"complete.json"),generation=done["generated"],input_features=cfg["input_sha256"])


def base(roots,scene):
    d=locate(roots,Path(scene)/"official/seed23/positive/learned","geometry-complete.json")
    r=read_json(d/"geometry-complete.json");m=read_json(checked(d,"manifest.json",{"manifest.json":r["manifest"]}))
    if (m["entry"],m["reference"],m["motion"],m["seed"],m["reader"])!=("official",scene,"positive",23,"learned"):
        raise ValueError("Wrong discovery camera stream")
    return d,r,m


def fit(a,scene,seed,models):
    d,rec,m=base(a.pose_root,scene);original=rec["outputs"]
    rgb,info=source(a.interface,scene,seed);_,first=source(a.interface,scene,23)
    if info["condition"]!=first["condition"] or info["pixels"]==first["pixels"]:
        raise ValueError("New seed has different conditioning or duplicate RGB output")
    if m["frames"]!=first["pixels"] or m["generated"]!=first["generation"] or m["source"]!=first["input_features"]:
        raise ValueError("Different seed23 discovery data")
    features=a.assets/"runs/dtu_e1"/scene/"features.npz"
    if sha(features)!=first["input_features"]:raise ValueError("Original scene features changed")
    frozen=load_npz(checked(d,"initial-and-targets.npz",original))
    data=load_npz(features);data["weak"]=frozen["weak"]
    expected=load_npz(checked(d,"anchors.npz",original))
    uv,xyz,held=pose_probe.anchors(data,frozen)
    if not all(np.array_equal(v,expected[k]) for k,v in (("anchor_uv",uv),("anchor_xyz",xyz),("held",held))):
        raise ValueError("Reference anchors or held subset differs from seed 23")
    out=a.out/scene/f"seed{seed}";receipt=out/"frozen.json"
    identity=dict(sample=info,discovery_parent=sha(d/"geometry-complete.json"),anchor_uv=geom.digest(uv),
                  anchor_xyz=geom.digest(xyz),held=geom.digest(held),opencv_seed=23,
                  code=sha(__file__),pose_code=sha(geom.__file__),matches_code=sha(pose_probe.__file__))
    if receipt.is_file():
        done=read_json(receipt)
        if done["identity"]!=identity:raise ValueError("Different existing pose fit")
        for name in done["outputs"]:checked(out,name,done["outputs"])
        return
    cfg=SimpleNamespace(out=a.out,assets=a.assets,seed=23,mast_repo=a.mast_repo,mast_weights=a.mast_weights)
    p,checks,tracks=geom.pose_for(cfg,"learned",data,frozen,rgb,models)
    put_npz(out/"poses.npz",dict(poses=p,**tracks));atomic_json(out/"checks.json",checks)
    atomic_json(receipt,dict(identity=identity,outputs={k:sha(out/k) for k in ("poses.npz","checks.json")}))
    print("POSE",scene,seed,"valid",int(np.isfinite(p).all((1,2)).sum()),"fixed_PnP_seed",23,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","out"):p.add_argument("--"+key,type=Path,required=True)
    for key in ("interface","pose-root"):p.add_argument("--"+key,type=Path,nargs="+",required=True)
    for key in ("mast-repo","mast-weights"):p.add_argument("--"+key,type=Path)
    p.add_argument("--scans",nargs="+",type=int,choices=SCANS,default=SCANS)
    p.add_argument("--seeds",nargs="+",type=int,choices=(42,71),default=(42,71))
    a=p.parse_args();cv2.setNumThreads(1);models=[]
    for i in a.scans:
        for s in a.seeds:fit(a,f"scan{i}",s,models)


if __name__=="__main__":main()
