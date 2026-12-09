"""Separate three-photo proposal freeze and post-freeze geometric identifiability census."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from e1.io import load_npz, read_json, sha
from e1.prepare import _calibration, _roi
from . import local_plane_candidates as candidates, route3_ceiling as ceiling, route3_video as v
from .heldout_surface_truth import HELD, atomic_json


def registration(a):
    reg=read_json(a.registered/"protocol.json");p=reg["protocol"]
    if reg["sha256"]!=v.cache.ident(p) or tuple(p["scans"])!=tuple(v.SCANS):
        raise ValueError("Changed original R3 protocol or scan list")
    return p,reg["sha256"]


def freeze(a):
    protocol,r=registration(a)
    code={Path(f).name:sha(f) for f in (candidates.__file__,__file__,v.method.choice.__file__)}
    receipts={}
    for n in v.SCANS:
        scene=f"scan{n}";old=protocol["scenes"][scene]
        grid=a.registered/"plans"/scene/"questions.npz";features=a.assets/"runs/dtu_e1"/scene/"features.npz"
        if sha(grid)!=old["questions"] or sha(features)!=old["features"]:raise ValueError("Changed original input")
        d=a.out/"nominees"/scene;receipt=d/"frozen.json"
        ident=dict(original_protocol=r,grid=old["questions"],source=old["features"],code=code)
        if not receipt.exists():
            with np.load(features,allow_pickle=False) as inp:
                f={key:inp[key] for key in ("images","matches","w2c","K")}
            with np.load(grid,allow_pickle=False) as g:
                uv=g["uv"];primary=g["primary"];cells=g["cells"]
            b=candidates.nominate(f,uv);b.update(primary=primary,cells=cells)
            state=v.method.choice.input_checks(uv,b["candidates_m"],f["K"],f["w2c"],f["matches"])
            b["proposed"]=np.isfinite(b["candidates_m"]).all(1)
            # Coverage and conflict have different semantics. An absent measured
            # camera match cannot be promoted to compatibility by local evidence.
            b["original_input_state"]=state
            b["both_matched"]=(state!=0).all((1,2))
            b["strict"]=b["proposed"]&(state==1).all((1,2))
            b["conflict"]=b["proposed"]&(state<0).any((1,2))
            v.cache.put_npz(d/"proposals.npz",b)
            atomic_json(receipt,dict(identity=ident,proposals=sha(d/"proposals.npz")))
        rec=read_json(receipt)
        if rec["identity"]!=ident or sha(d/"proposals.npz")!=rec["proposals"]:raise ValueError("Changed accrued proposal")
        receipts[scene]=sha(receipt)
        print("FROZEN",scene,rec["proposals"],flush=True)
    frozen=dict(protocol=r,scene_receipts=receipts,code=code)
    path=a.out/"frozen-census.json"
    if path.exists() and read_json(path)!=frozen:raise ValueError("Choose a new isolated output")
    atomic_json(path,frozen)


def measured_cameras(a,scene,old,k):
    c=a.assets/"data"/scene/"cameras.npz"
    if sha(c)!=old["camera"]:raise ValueError("Camera archive differs from the registered original")
    with np.load(c,allow_pickle=False) as archive:
        poses=[]
        _,crop=_roi(dict(size=[1600,1200]),(1200,1600))
        for cid in (25,*HELD):
            kk,e,_,_=_calibration(dict(camera_id=int(cid)),archive)
            if not np.allclose(crop@kk,k,atol=.01,rtol=1e-6):
                raise ValueError("Different side-camera intrinsics")
            e[:3,3]*=.001;poses.append(e)
    return np.stack(poses[1:])@np.linalg.inv(poses[0])


def census(a):
    protocol,h=registration(a)
    master=a.out/"frozen-census.json";sealed=read_json(master)
    if sealed["protocol"]!=h or set(sealed["scene_receipts"])!=set(protocol["scenes"]):
        raise ValueError("All four proposals must be frozen before opening extra calibration")
    paths={}
    for scene,expected in sealed["scene_receipts"].items():
        d=a.out/"nominees"/scene;receipt=d/"frozen.json";rec=read_json(receipt)
        if sha(receipt)!=expected or sha(d/"proposals.npz")!=rec["proposals"]:raise ValueError("Frozen proposals changed")
        paths[scene]=d/"proposals.npz"
    result={}
    for scene,path in paths.items():
        b=load_npz(path);old=protocol["scenes"][scene]
        f=a.assets/"runs/dtu_e1"/scene/"features.npz"
        if sha(f)!=old["features"]:raise ValueError("Original intrinsics changed")
        with np.load(f,allow_pickle=False) as src:k=src["K"][0]
        poses={motion:v.cami_interface.trajectory(motion)[v.method.FRAMES] for motion in ("positive","negative")}
        poses["known_sides"]=measured_cameras(a,scene,old,k)
        supported=b["proposed"]&b["primary"]
        depth_gap=1000*abs(np.diff(b["candidates_m"],axis=1)[:,0])
        possible=supported&(depth_gap>5)
        tiers=dict(all=b["primary"],proposed=supported,strict=b["strict"]&b["primary"],
                   textured_without_both=supported&~b["both_matched"]&(b["reference_std"]>=5)&~b["conflict"],
                   untextured_without_both=supported&~b["both_matched"]&(b["reference_std"]<5)&~b["conflict"],
                   contradicted=supported&b["conflict"])
        geom={}
        for motion,stream in poses.items():
            open_gap,in_frame,_=ceiling.project_unit(b,k,stream)
            geom[motion]=dict(open=(np.isfinite(open_gap)&(open_gap>=4)).sum(1)>=2,
                              crop=(np.isfinite(in_frame)&(in_frame>=4)).sum(1)>=2)
        ideal=geom["positive"]["crop"]|geom["negative"]["crop"]
        real=geom["known_sides"]["crop"]
        rows={}
        for name,tier in tiers.items():
            ok=tier&possible
            rows[name]=dict(n=int(tier.sum()),metric_gt5=int(ok.sum()),
                abs_depth_gap_mm=ceiling.distribution(depth_gap[tier]),by_path={
                    key:{kind:int((ok&mask).sum()) for kind,mask in val.items()} for key,val in geom.items()},
                ideal_any=int((ok&ideal).sum()),ideal_and_real=int((ok&ideal&real).sum()),
                admitted_cells=np.flatnonzero(ok&ideal&real).tolist())
        result[scene]=dict(triangulated_camera22_camera28=b["triangulated_by_camera"].tolist(),tiers=rows)
        print("CENSUS",scene,"proposed",rows["proposed"]["n"],"strict/gt5mm/ideal/real/intersection",
              rows["strict"]["n"],rows["strict"]["metric_gt5"],rows["strict"]["ideal_any"],
              rows["strict"]["by_path"]["known_sides"]["crop"],rows["strict"]["ideal_and_real"],flush=True)
    sufficient=[scene for scene,d in result.items() if d["tiers"]["strict"]["ideal_and_real"]>=10]
    record=dict(prior=sha(master),evaluator={Path(f).name:sha(f) for f in (__file__,ceiling.__file__)},
        scenes=result,scenes_with_ten=sufficient,new_generation_planning_supported=len(sufficient)>=2,
        E3_status="not_evaluated",scope="Reference-visible surface continuations; no RGB generation, hidden truth or error scoring.")
    dest=a.out/"census"/v.cache.ident(record)[:16]/"counts.json"
    atomic_json(dest,record)
    print("RESULT",dest,"eligible_to_plan_generation",len(sufficient)>=2,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("freeze","census"))
    for key in ("assets","registered","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1)
    target=a.out.resolve()
    if any(target==parent.resolve() or parent.resolve() in target.parents for parent in (a.registered,a.assets)):
        p.error("Use a new proposal workspace outside both archived inputs")
    {"freeze":freeze,"census":census}[a.stage](a)


if __name__=="__main__":
    main()
