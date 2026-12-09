"""Post-freeze surface and observed free-space scores on held-out DTU rays."""
import argparse
from pathlib import Path

import numpy as np

from e1.io import backproject, project, read_json, sha
from e1.prepare import _calibration, _roi
from .candidate_track_replay import ident, put_npz
from .heldout_surface_truth import HELD, atomic_json


INPUTS=(22,25,28)
STRATA=("training_visible","three_occluded","all_outside","occluded_or_outside_mix",
        "training_free_evidence","training_depth_unknown")
HITS=("correct_5mm","premature_gt5mm","late_gt5mm","missing")
MARGIN=.005


def raw_pfm(path):
    with path.open("rb") as f:
        if f.readline().strip()!=b"Pf" or f.readline().split()!=[b"1600",b"1200"] or float(f.readline())!=-1:
            raise ValueError("Expected original little-endian DTU millimetre PFM")
        raw=np.fromfile(f,"<f4")
    return raw.reshape(1200,1600)[::-1].astype(np.float64)*.001


def observation(raw, uv, z):
    # Distant image rays and invalid depths provide no evidence for free space.
    # Pixel centres 200..1399 in x, 0..1199 in y form the actual training crop.
    inside=np.isfinite(uv).all(1)&np.isfinite(z)&(z>0)&(uv[:,0]>=199.5)&(uv[:,0]<1399.5)
    inside&=(uv[:,1]>=-.5)&(uv[:,1]<1199.5)
    i=np.flatnonzero(inside);xy=np.floor(uv[i]+.5).astype(int)
    interior=(xy[:,0]>=201)&(xy[:,0]<=1398)&(xy[:,1]>=1)&(xy[:,1]<=1198)
    i=i[interior];xy=xy[interior]
    a=np.stack([raw[xy[:,1]+dy,xy[:,0]+dx] for dy in (-1,0,1) for dx in (-1,0,1)],axis=1)
    lo=a.min(1);hi=a.max(1);mid=a[:,4]
    stable=np.isfinite(a).all(1)&(lo>0)&((hi-lo)<=2*MARGIN)
    state=np.full(len(z),4,np.uint8) # 4 unknown (inside but uncertified)
    state[~inside]=0 # out of viewing frustum
    state[i[stable&(abs(z[i]-mid)<=MARGIN)]]=1
    state[i[stable&(z[i]>hi+MARGIN)]]=2
    state[i[stable&(z[i]<lo-MARGIN)]]=3
    return state


def classify(points,cameras,maps):
    evidence=[]
    for cid in INPUTS:
        k,e=cameras[cid];uv,z=project(points,k,e)
        evidence.append(observation(maps[cid],uv,z))
    evidence=np.stack(evidence,axis=1)
    out=np.full(len(points),5,np.uint8)
    out[((evidence==0)|(evidence==2)).all(1)]=3
    out[(evidence==2).all(1)]=1
    out[(evidence==0).all(1)]=2
    out[(evidence==1).any(1)]=0
    # A target surface contradicted by measured free space cannot be credited
    # as visible, even if one other training camera calls it compatible.
    out[(evidence==3).any(1)]=4
    return out,evidence


def held_truth(raw):
    # Maps each 256² ray to the nearest centre on the 1200² source crop.
    coord=np.floor((np.arange(256)+.5)*1200/256).astype(int)
    yy,xx=np.meshgrid(coord,coord+200,indexing="ij")
    a=np.stack([raw[yy+dy,xx+dx] for dy in (-1,0,1) for dx in (-1,0,1)],axis=-1)
    lo=a.min(2);hi=a.max(2)
    return a[:,:,4],lo,np.isfinite(a).all(2)&(lo>0)&((hi-lo)<=2*MARGIN)


def world_coords(uv,z,k,e):
    return (backproject(uv,z,k)-e[:3,3])@e[:3,:3]


def hit_state(z,gt):
    valid=np.isfinite(z)&(z>0)
    out=np.full(z.shape,3,np.uint8)
    out[valid&(abs(z-gt)<=MARGIN)]=0
    out[valid&(z<gt-MARGIN)]=1
    out[valid&(z>gt+MARGIN)]=2
    return out


def compare(mask,base,new,gt,fb,fn):
    a=hit_state(base[mask],gt[mask]);b=hit_state(new[mask],gt[mask])
    t=np.bincount(4*a+b,minlength=16).reshape(4,4)
    both=(a!=3)&(b!=3)
    def error(z):
        good=np.isfinite(z)&(z>0)
        return float(1000*np.median(abs(z[good]-gt[mask][good]))) if good.any() else None
    return dict(rays=int(mask.sum()),transition_from_original=t.tolist(),before=t.sum(1).tolist(),after=t.sum(0).tolist(),
        new_hole=int(t[:3,3].sum()),lost_correct_to_hole=int(t[0,3]),recovered_correct=int(t[1:,0].sum()),
        worsened_correct=int(t[0,1:].sum()),certified_false_hit_before=int(fb[mask].sum()),certified_false_hit_after=int(fn[mask].sum()),
        removed_certified_false=int((fb[mask]&~fn[mask]).sum()),new_certified_false=int((fn[mask]&~fb[mask]).sum()),
        severe_premature_before=int((np.isfinite(base[mask])&(base[mask]>0)&(base[mask]<gt[mask]-.020)).sum()),
        severe_premature_after=int((np.isfinite(new[mask])&(new[mask]>0)&(new[mask]<gt[mask]-.020)).sum()),
        median_abs_mm_before_hits=error(base[mask]),median_abs_mm_after_hits=error(new[mask]),
        common_hit_rays=int(both.sum()))


def analyse(cameras,maps,cid,k,e,depth):
    gt,lower,stable=held_truth(maps[cid])
    valid=np.isfinite(gt)&(gt>0); y,x=np.nonzero(valid);uv=np.c_[x,y]
    target=np.full(gt.shape,255,np.uint8)
    target[valid],evidence=classify(world_coords(uv,gt[valid],k,e),cameras,maps)
    fields={"truth_stratum":target,"held_pfm_valid":valid,"held_3x3_stable":stable}
    small=dict(valid_pfm=int(valid.sum()),missing_pfm=int((~valid).sum()),stable_held=int(stable.sum()),
        overlapping_input_seen_and_free=int(((evidence==1).any(1)&(evidence==3).any(1)).sum()),
        strata={label:int((target==i).sum()) for i,label in enumerate(STRATA)},arms={})
    false={}
    for name,z in depth.items():
        hit=np.isfinite(z)&(z>0)
        false[name]=hit&stable&(z<lower-MARGIN)
        # The observability of the false *point* may differ from that of the
        # occluded true surface on the same held-out ray.
        region=np.full(gt.shape,255,np.uint8)
        vy,vx=np.nonzero(false[name])
        if len(vy):
            region[vy,vx],_=classify(world_coords(np.c_[vx,vy],z[vy,vx],k,e),cameras,maps)
        states=np.full(gt.shape,255,np.uint8);states[valid]=hit_state(z[valid],gt[valid])
        fields["first_state_"+name]=states;fields["certified_false_point_stratum_"+name]=region
        small["arms"][name]=dict(hits_at_unknown_pfm=int((hit&~valid).sum()),no_hits_at_unknown_pfm=int((~hit&~valid).sum()),
            certified_false_point_by_training_visibility={label:int((region==i).sum()) for i,label in enumerate(STRATA)})
    for name,z in depth.items():
        masks=dict(all_valid=valid,held_boundary_or_unstable=valid&~stable,held_stable=stable)
        masks.update({label:target==i for i,label in enumerate(STRATA)})
        small["arms"][name]["paired"]={label:compare(mask,depth["original"],z,gt,false["original"],false[name])
                                        for label,mask in masks.items()}
    return small,fields


def truths(a):
    manifest=read_json(a.truth)
    if int(manifest["scan"])!=a.scan or manifest["cameras_sha256"]!=sha(a.camera_archive):
        raise ValueError("Different truth scene or camera archive")
    paths={};hashes={}
    for row in manifest["views"]:
        cid=int(row["camera"])
        if cid not in (*INPUTS,*a.views):continue
        if cid in paths:raise ValueError("Repeated truth camera")
        path=a.truth.parent/row["pfm"]
        if sha(path)!=row["sha256"]:raise ValueError("Changed truth PFM")
        paths[cid]=path;hashes[str(cid)]=row["sha256"]
    if set(paths)!=set(INPUTS)|set(a.views):raise ValueError("Missing training/held-out truth maps")
    cams={}
    with np.load(a.camera_archive,allow_pickle=False) as archive:
        for cid in paths:
            k,e,_,_=_calibration(dict(camera_id=cid),archive);e[:3,3]*=.001
            cams[cid]=(k,e)
    return cams,{cid:raw_pfm(path) for cid,path in paths.items()},hashes


def score(a):
    cams,maps,hashes=truths(a);_,crop=_roi(dict(size=[1600,1200]),(1200,1600))
    scene=f"scan{a.scan}"
    for cid in a.views:
        folder=a.depth_cache/scene/f"view{cid:02d}";arm_file=folder/"arms.json";note=read_json(arm_file)
        k,e=np.array(note["K"]),np.array(note["w2c"])
        if (note["shape"]!=[256,256] or int(note["budget"])!=65536 or
            not np.allclose(k,crop@cams[cid][0],atol=.01,rtol=1e-6) or not np.allclose(e,cams[cid][1],atol=1e-5)):
            raise ValueError("Ray-cache camera differs from original scanner calibration")
        if "original" not in note["arms"] or "anchor_gaussian" not in note["arms"]:
            raise ValueError("Original and joint candidate must be available")
        depths={};source={}
        for name,key in note["arms"].items():
            if len(key)!=64 or any(ch not in "0123456789abcdef" for ch in key):
                raise ValueError("Invalid mesh digest")
            npz=folder/"depths"/(key+".npz")
            digest=sha(npz)
            if read_json(npz.with_suffix(".json"))["npz_sha256"]!=digest:raise ValueError("Changed sealed mesh first hits")
            with np.load(npz,allow_pickle=False) as arr:depths[name]=arr["depth_m"].astype(np.float64)
            if depths[name].shape!=(256,256) or np.isinf(depths[name]).any():raise ValueError("Unexpected depth array")
            source[name]=dict(mesh=key,depth_npz=digest)
        identity=dict(scan=a.scan,held=cid,render_manifest=sha(arm_file),source=source,code=sha(__file__),
                      camera=sha(a.camera_archive),pfm={str(i):hashes[str(i)] for i in (*INPUTS,cid)})
        out=a.out/scene/f"view{cid:02d}"/ident(identity)[:16]
        rec=out/"score.json"
        if not rec.exists():
            metrics,masks=analyse(cams,maps,cid,k,e,depths)
            put_npz(out/"masks.npz",masks)
            atomic_json(rec,dict(identity=identity,mask_sha=sha(out/"masks.npz"),results=metrics,
                stratum_order=STRATA,first_state_order=HITS,unknown_id=255,
                unit="Held-view 256-square ray count; views may observe overlapping world surface.",
                certified_free_definition="Predicted finite positive z is at least 5 mm before the nearest depth across nine finite positive held pixels with depth range <=10 mm.",
                E3_status="not_evaluated"))
        saved=read_json(rec)
        if saved["identity"]!=identity or saved["mask_sha"]!=sha(out/"masks.npz"):
            raise ValueError("Different saved score or masks")
        print("OBSERVABILITY",scene,cid,saved["results"]["strata"],rec,flush=True)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for key in ("camera-archive","truth","depth-cache","out"):arg.add_argument("--"+key,type=Path,required=True)
    arg.add_argument("--scan",type=int,required=True)
    arg.add_argument("--views",type=int,nargs="+",choices=HELD,default=HELD)
    a=arg.parse_args()
    if len(set(a.views))!=len(a.views):arg.error("Repeated held-out view")
    if a.out.resolve()==a.depth_cache.resolve() or a.depth_cache.resolve() in a.out.resolve().parents:
        arg.error("Supply a separate scoring directory")
    score(a)


if __name__=="__main__":main()
