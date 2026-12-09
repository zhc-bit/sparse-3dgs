"""Read immutable R3 question, calibration and pose arrays to diagnose geometric resolution limits."""
import argparse
from pathlib import Path

import numpy as np

from e1.io import backproject, load_npz, project, read_json, sha
from e1.prepare import _calibration
from . import route3_video as v
from .heldout_surface_truth import HELD, atomic_json


def distribution(values):
    a = np.asarray(values)
    finite = a[np.isfinite(a)]
    return dict(total=int(a.size), finite=int(finite.size),
                p0_p50_p90_p99_max=np.percentile(finite, [0,50,90,99,100]).tolist() if finite.size else [])


def second_valid(gap):
    sorted_values = np.sort(np.where(np.isfinite(gap), gap, -np.inf), axis=1)
    runner_up = sorted_values[:, -2]
    return np.where(np.isfinite(runner_up), runner_up, np.nan)


def radial_groups(b):
    primary = b["primary"]
    return dict(all=primary, strict=primary&b["strict"], photometric=primary&b["photometric"],
                unsupported_uncontradicted=primary&b["no_conflict"]&~b["strict"], conflict=primary&~b["no_conflict"])


def project_unit(b, k, poses):
    # Corners suffice since a positive-depth plane homography maps the square onto a convex quadrilateral.
    offsets=np.array([[0,0],[-3,-3],[3,-3],[3,3],[-3,3]])
    uv = b["uv"][:,None] + offsets
    xyz = [backproject(uv.reshape(-1,2),np.repeat(z,len(offsets)),k) for z in b["candidates_m"].T]
    open_gap = np.full((len(uv),len(poses)),np.nan)
    inside_gap = open_gap.copy()
    centers = []
    for j,e in enumerate(poses):
        if not np.isfinite(e).all():
            centers.append(None)
            continue
        centers.append((-e[:3,:3].T@e[:3,3]*1000).tolist())
        projected=[]
        for candidate in xyz:
            xy,cz=project(candidate,k,e)
            projected.append((xy.reshape(uv.shape), cz.reshape(uv.shape[:2])))
        (xy0,z0),(xy1,z1)=projected
        good=(z0[:,0]>0)&(z1[:,0]>0)&np.isfinite(xy0[:,0]).all(1)&np.isfinite(xy1[:,0]).all(1)
        gap=np.linalg.norm(xy0[:,0]-xy1[:,0],axis=1)
        open_gap[good,j]=gap[good]
        good &= (z0>0).all(1)&(z1>0).all(1)
        good &= ((xy0>=1)&(xy0<=254)&(xy1>=1)&(xy1<=254)).all((1,2))
        inside_gap[good,j]=gap[good]
    return open_gap,inside_gap,centers


def count_two(mask):
    return int((mask.sum(1)>=2).sum())


def summarize_pose(b,k,poses,eps,archived=None):
    open_gap,in_frame,centers = project_unit(b,k,poses)
    rays=backproject(b["uv"],np.ones(len(b["uv"])),k)
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    lateral=np.stack([np.linalg.norm(np.cross(rays,c),axis=1) if c is not None else
                      np.full(len(rays),np.nan) for c in centers],axis=1)
    audits={}
    if archived is not None:
        a=archived["gap_px"]
        if not np.array_equal(np.isfinite(a),np.isfinite(in_frame)) or not np.allclose(a,in_frame,atol=1e-6,equal_nan=True):
            raise ValueError("Analytic reprojection disagrees with archived in-frame gaps")
        if not np.allclose(archived["noise_px"],eps,equal_nan=True):
            raise ValueError("Archived uncertainty threshold differs")
        naive=a>=2*eps
        audits=dict(infinite_gaps=int(np.isinf(a).sum()), infinite_thresholds=int(np.isinf(eps).sum()),
                    nan_gaps=int(np.isnan(a).sum()),nan_threshold_frames=int(np.isnan(eps).sum()),
                    nonfinite_comparisons_passing=int((naive & ~(np.isfinite(a)&np.isfinite(eps))).sum()))
    groups=radial_groups(b)
    d=abs(np.diff(b["candidates_m"],axis=1)[:,0])*1000
    groups.update({"strict_"+name:b["primary"]&b["strict"]&mask for name,mask in
                   (("equal",d==0),("0to1mm",(d>0)&(d<=1)),("1to5mm",(d>1)&(d<=5)),
                    ("5to20mm",(d>5)&(d<=20)),("over20mm",d>20))})
    values={}
    for name,mask in groups.items():
        a=open_gap[mask];f=in_frame[mask]
        values[name]=dict(n=int(mask.sum()),second_gap_no_crop=distribution(second_valid(a)),
            second_gap_in_frame=distribution(second_valid(f)),two_positive_depth=count_two(np.isfinite(a)),
            second_transverse_baseline_mm=distribution(second_valid(lateral[mask])),
            two_in_frame=count_two(np.isfinite(f)),raw_4px_no_crop=count_two(np.isfinite(a)&(a>=4)),
            raw_4px_in_frame=count_two(np.isfinite(f)&(f>=4)),
            official_two_resolved=count_two(np.isfinite(f)&np.isfinite(eps)&(f>=2*eps)),
            in_frame_threshold_sensitivity={str(t):count_two(np.isfinite(f)&(f>=t)) for t in (0.5,1,2,3,4)})
    lengths=[np.linalg.norm(c) if c is not None else None for c in centers]
    return dict(camera_centers_reference_mm=centers,center_norm_mm=lengths,
                required_gap_px=[float(2*t) if np.isfinite(t) else None for t in eps],audit=audits,groups=values)


def scene_audit(a,scene,p,h):
    b=v.question(a,p,scene);s=p["scenes"][scene]
    fpath=a.assets/"runs/dtu_e1"/scene/"features.npz"
    cpath=a.assets/"data"/scene/"cameras.npz"
    if sha(fpath)!=s["features"] or sha(cpath)!=s["camera"]:
        raise ValueError("Different input camera or features")
    f=load_npz(fpath);k=f["K"][0]
    if not np.isfinite(b["candidates_m"]).all() or np.min(b["candidates_m"])<=0:
        raise ValueError("Nonfinite or nonpositive candidate")
    z64=np.asarray(b["candidates_m"],dtype=float)
    d=abs(np.diff(z64,axis=1)[:,0])*1000
    rho=abs(np.diff(1/z64,axis=1)[:,0])
    # Pure lateral motion: gap = fx * B * |delta inverse depth|. Frame 11
    # supplies the second-largest baseline out of [3,7,11,15] / 15.
    min_b=np.divide(4.,k[0,0]*rho*(11/15),out=np.full_like(rho,np.inf),where=rho>0)
    scales={}
    for name,mask in radial_groups(b).items():
        z=d[mask]
        scales[name]=dict(n=int(mask.sum()),abs_depth_difference_mm=distribution(z),inverse_depth_difference=distribution(rho[mask]),
            equal=int((z==0).sum()),positive_to_1mm=int(((z>0)&(z<=1)).sum()),over1_to_5mm=int(((z>1)&(z<=5)).sum()),
            over5_to_20mm=int(((z>5)&(z<=20)).sum()),over20mm=int((z>20).sum()),
            oracle_max_cells_above5mm=int((z>5).sum()),minimum_ideal_endpoint_metres=distribution(min_b[mask]),
            ideal_horiz_two_frames_even_without_crop={str(t):int((min_b[mask]<=t).sum()) for t in (.095,.19,.38,.76,1.52)})
    source=dict(features=s["features"],camera=s["camera"],questions=s["questions"])
    real_poses=[]
    with np.load(cpath,allow_pickle=False) as archive:
        for cid in (25,*HELD):
            _,pose,_,_=_calibration(dict(camera_id=int(cid)),archive)
            pose[:3,3]*=.001
            real_poses.append(pose)
    real_poses=np.stack(real_poses[1:])@np.linalg.inv(real_poses[0])
    units={}
    control_dir=a.out/"calibrated"/scene
    control=read_json(control_dir/"frozen.json")
    if control["identity"]["protocol"]!=h or control["identity"]["source"]["poses"]!=v.geometry.digest(real_poses):
        raise ValueError("Registered calibrated poses differ")
    archived=load_npz(v.cache.checked(control_dir,"readout.npz",{"readout.npz":control["readout_sha"]}))
    units["known_side_23_24_26_27"]=summarize_pose(b,k,real_poses,np.full(4,2.),archived)
    source["calibrated"]=sha(control_dir/"frozen.json")
    units["training_22_28"]=summarize_pose(b,k,f["w2c"][1:],np.full(2,2.))
    # Verify the 2 x 1.5 px bound on the actual subpixel correspondences used
    # in the original two-view compatibility gate, including duplicate matches.
    strict_ids={tuple(xy):j for j,xy in enumerate(b["uv"].astype(int)) if b["primary"][j] and b["strict"][j]}
    gaps=[]
    for cid in (1,2):
        matches=np.asarray(f["matches"])
        selected=matches[np.isfinite(matches).all(1)&(matches[:,0]==cid)]
        subpixel=selected[:,1:3];rounded=np.rint(subpixel).astype(int)
        ids=np.array([strict_ids.get(tuple(xy),-1) for xy in rounded],int)
        good=(ids>=0)&(np.linalg.norm(subpixel-rounded,axis=1)<=.5)
        rays=subpixel[good]; depths=z64[ids[good]]
        xy=[project(backproject(rays,z,k),f["K"][cid],f["w2c"][cid])[0] for z in depths.T]
        gaps.extend(np.linalg.norm(xy[0]-xy[1],axis=1).tolist())
    strict_match_cap=dict(paired_projections_px=distribution(np.array(gaps)),above_3px=int((np.array(gaps)>3+1e-6).sum()))
    for mag in (.19,.38,.76):
        for direction in ("positive","negative"):
            poses=v.cami_interface.trajectory(direction)[v.method.FRAMES].copy()
            poses[:,:3,3]*=mag/.38
            units[f"ideal_{direction}_{mag}m"]=summarize_pose(b,k,poses,np.full(4,2.))
    for receipt in sorted((a.out/"queries"/scene).glob("*/*/frozen.json")):
        folder=receipt.parent
        info=read_json(receipt)
        if info["identity"]["protocol"]!=h or sha(folder/"pose.json")!=info["identity"]["pose_sha"]:
            raise ValueError("Changed query protocol or camera source")
        file=v.cache.checked(folder,"poses.npz",{"poses.npz":read_json(folder/"pose.json")["archive"]})
        pose=load_npz(file);ids=v.method.FRAMES
        frozen=load_npz(v.cache.checked(folder,"readout.npz",{"readout.npz":info["readout_sha"]}))
        tag=f"{folder.parent.name}/{folder.name}"
        source[tag]=sha(receipt)
        units[tag]=summarize_pose(b,k,pose["poses"][ids],np.maximum(2,2.5*pose["noise"][ids]),frozen)
    return dict(scales=scales,streams=units,sources=source,focal_x_px=float(k[0,0]),
                strict_original_subpixel_pairs=strict_match_cap)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","out","report-root"):
        arg.add_argument("--"+key,type=Path,required=True)
    a=arg.parse_args();p,h=v.protocol(a)
    if a.report_root.resolve()==a.out.resolve() or a.out.resolve() in a.report_root.resolve().parents:
        raise ValueError("Supply a separate diagnostic output outside the frozen protocol directory")
    result=dict(protocol=h,code=sha(__file__),units={},notes=[
        "Post-hoc upper-bound diagnostic. No held-out truth, image readout changes or E3 decisions.",
        "4 px = twice max(2 px, 2.5 times held anchor P90). Calibrated cameras use zero measured pose uncertainty.",
        "Depth-error improvement cannot exceed absolute candidate-depth difference by reverse triangle inequality.",
        "Ideal pure-lateral scenarios have no occlusion model. Positive-depth/crop checks are necessary, not sufficient."])
    for n in v.SCANS:
        name=f"scan{n}";item=scene_audit(a,name,p,h);result["units"][name]=item
        s=item["scales"]["strict"];r=item["streams"]["known_side_23_24_26_27"]["groups"]["strict"]
        print(name,"strict/equal/oracle>5mm",s["n"],s["equal"],s["oracle_max_cells_above5mm"],
              "ideal0.38m_no_crop",s["ideal_horiz_two_frames_even_without_crop"]["0.38"],
              "calibrated_no_crop/in_frame@4px",r["raw_4px_no_crop"],r["raw_4px_in_frame"],flush=True)
    ident=v.cache.ident({k:x["sources"] for k,x in result["units"].items()}|{"code":result["code"]})
    dest=a.report_root/ident[:16]/"geometry-ceiling.json"
    atomic_json(dest,result)
    print("GEOMETRY CEILING", dest,flush=True)


if __name__=="__main__":
    main()
