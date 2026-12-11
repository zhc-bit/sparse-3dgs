"""Post-freeze scan106 first-hit attribution by distance to A3 active evidence."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import real_anchor_surface as surface
from .heldout_mesh_first_hit import HELD, SIZE, camera, pfm_source
from .r4_a1_first_hit import score_view
from .r4_da3_pilot import ROOT, verify_path
from .r4_b_real_viability import project


VIEWS = (22, 25, 28)
RADIUS_PX = (8, 16, 32)


def active_targets(dataset, audit):
    """Get representative measured world points from all active track source rows."""
    targets = []
    for trace in audit["tracks"].values():
        seeds = [s for s in trace["a2_sources"] if s[2] == "active_near"]
        if seeds:
            points = [dataset[cam]["anchor_xyz_world_m"][row] for cam,row,_ in seeds]
            targets.append(np.mean(points,axis=0))
    if not targets:
        raise ValueError("No frozen A3 active track to localize")
    return np.asarray(targets, dtype=float)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scan",type=int,default=106)
    for name in ("assets","truth","r3","a3","maps","out"):
        p.add_argument("--"+name,type=Path,required=True)
    x=p.parse_args()
    x.out=verify_path(ROOT,x.out,strict=False)
    if x.out.exists():
        raise FileExistsError(x.out)
    for key in ("assets","truth","r3","a3","maps"):
        setattr(x,key,verify_path(ROOT,getattr(x,key)))
    _, source, manifest_sha=surface.load_input(x.r3,x.scan)
    protocol=surface.read(x.a3/"protocol.json")
    if protocol["r3_inputs_sha256"] != manifest_sha:
        raise ValueError("The source and the trained A3 arm have different measured inputs")
    audit=surface.verified(x.a3/"all-views-audit.json",protocol["observation_audit_sha256"])
    target=active_targets(source,surface.read(audit))
    rays=np.indices((SIZE,SIZE))[::-1].reshape(2,-1).T
    camera_file=x.assets/"data"/f"scan{x.scan}"/"cameras.npz"
    records={}
    for cid in HELD:
        cam=camera(camera_file,x.scan,cid)
        gt, pfm_sha=pfm_source(x.assets,x.truth,x.scan,cid)
        projected,_=project(cam["w2c"],cam["K"],target)
        finite=np.isfinite(projected).all(axis=1)
        distance=cKDTree(projected[finite]).query(rays)[0].reshape(SIZE,SIZE) if finite.any() else np.full(gt.shape,np.inf)
        filepath=x.maps/f"scan{x.scan}-view{cid}.npz"
        with np.load(filepath,allow_pickle=False) as f:
            valid=f["valid_pfm"]
            before=f["before_mm"]
            after=f["after_mm"]
        if not np.array_equal(valid,np.isfinite(gt)&(gt>0)):
            raise ValueError("Attribution maps do not share the frozen PFM denominator")
        bands={}
        for radius in RADIUS_PX:
            near=distance<=radius
            partition={}
            for label, mask in (("near",near),("far",~near)):
                if (mask&valid).any():
                    partition[label]=score_view(np.where(mask,gt,np.nan),before,after)
            bands[str(radius)]=partition
        records[str(cid)]=dict(pfm_sha256=pfm_sha, maps_sha256=surface.sha(filepath),
                               projected_active_tracks=int(finite.sum()), bands=bands)
    totals={}
    for radius in RADIUS_PX:
        totals[str(radius)]={}
        for name in ("near","far"):
            rows=[rec["bands"][str(radius)][name] for rec in records.values() if name in rec["bands"][str(radius)]]
            values={k:sum(row[k] for row in rows) for k in ("valid","new_severe_20","lost_previously_within20","before_within20")}
            n=values["valid"]
            values["delta_L200_mm"]=(sum(row["fixed_denominator_sums_mm"]["200"]["after"]-row["fixed_denominator_sums_mm"]["200"]["before"] for row in rows)/n if n else None)
            totals[str(radius)][name]=values
        print(radius,totals[str(radius)],flush=True)
    surface.put(x.out,dict(scan=x.scan,world_tracks=len(target),views=records,totals=totals,source_sha256=manifest_sha,
                 scope="Post-freeze projected-center distance sensitivity only; not a verified Gaussian footprint or causal proof. The most damaged scene was selected after the paired scores."))


if __name__=="__main__":
    main()
