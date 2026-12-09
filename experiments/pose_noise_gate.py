"""CPU-only post-freeze geometry intervention. No scoring labels enter this module."""
import numpy as np

from e1.io import project


VARIANTS=("baseline","static_only","depth_only","joint")


def motion_extent(poses):
    valid=poses[np.isfinite(poses).all((1,2))]
    if len(valid)<3:
        return dict(valid=len(valid),diameter_mm=None,rotation_diameter_deg=None)
    R=valid[:,:3,:3]
    centers=-(R.transpose(0,2,1)@valid[:,:3,3,None])[...,0]
    diameter=1000*np.linalg.norm(centers[:,None]-centers[None,:],axis=-1).max()
    cosine=(np.einsum("iab,jab->ij",R,R)-1)/2
    angle=np.degrees(np.arccos(np.clip(cosine,-1.,1.))).max()
    return dict(valid=len(valid),diameter_mm=float(diameter),rotation_diameter_deg=float(angle))


def select_null(bank,scene,entry,reader,seed):
    eligible=[r for r in bank if r["scene"]!=scene and r["reader"]==reader and r["seed"]==seed
              and (entry is None or r["entry"]==entry)]
    usable=[r for r in eligible if r["diameter_mm"] is not None]
    scenes=sorted({r["scene"] for r in usable})
    return dict(
        floor_mm=max(r["diameter_mm"] for r in usable) if len(scenes)>=2 else None,
        available_scenes=scenes,eligible=len(eligible),used=usable,
        calibration="maximum within-clip centre diameter of other scenes with >=3 valid poses; minimum two scenes")


def allow(poses,K,box,noise,floor):
    """Forbid the motion label, true pose and held-out geometry as decision inputs."""
    poses=np.asarray(poses);noise=np.asarray(noise)
    if len(noise)!=len(poses):
        raise ValueError("Recovered pose and held-anchor error arrays differ")
    valid=np.flatnonzero(np.isfinite(poses).all((1,2)))
    if not np.isfinite(noise[valid]).all() or np.any(noise[valid]<0):
        raise ValueError("Invalid held-anchor errors on accepted poses")
    if np.asarray(K).shape!=(3,3) or np.asarray(box).shape!=(2,3) or not np.isfinite(box).all() or box[0,2]<=0:
        raise ValueError("Invalid frozen calibration or search box")
    t=poses[valid]; centers=-(t[:,:3,:3].transpose(0,2,1)@t[:,:3,3,None])[...,0]
    # Five input-defined query points on the middle depth plane of the frozen search volume.
    midpoint=box.mean(axis=0); probes=[midpoint]
    for x in box[:,0]:
        for y in box[:,1]:
            probes.append([x,y,midpoint[2]])
    probes=np.array(probes)
    n=len(valid);identity=np.eye(n,dtype=bool)
    baseline=np.linalg.norm(centers[:,None]-centers[None,:],axis=-1)*1000
    gap=np.zeros((n,n))
    pixel_floor=max(2.,2.5*float(np.median(noise[valid]))) if n else 2.
    # Attainable pixel separation for two depths on the same seed ray.
    # Rotating about a fixed centre yields zero separation under any rotation.
    for i,c in enumerate(centers):
        uv0,z0=project(probes,K,t[i])
        in_seed=(z0>0)&((uv0>=0)&(uv0<255)).all(1)
        alternative=c+1.11*(probes-c)
        for j,p in enumerate(t):
            if i==j:
                continue
            uv,z=project(probes,K,p);other,zo=project(alternative,K,p)
            inside=in_seed&(z>0)&(zo>0)&((uv>=0)&(uv<255)).all(1)&((other>=0)&(other<255)).all(1)
            distances=np.where(inside,np.linalg.norm(uv-other,axis=1),0.)
            gap[i,j]=np.median(distances)
    physical=(gap>=pixel_floor)&~identity
    empirical=(baseline>floor)&~identity if floor is not None else None
    decisions={}
    for variant in VARIANTS:
        pairs={"baseline":~identity,"static_only":empirical,"depth_only":physical,
               "joint":physical&empirical if empirical is not None else physical}[variant]
        if pairs is None:
            decisions[variant]=dict(keep=None,supported_frames=None,supported_frame_ids=None,viable_seeds=None)
            continue
        seeds=np.flatnonzero(pairs.sum(1)>=2)
        ids=np.unique(np.r_[seeds,np.flatnonzero(pairs[seeds].any(0))])
        decisions[variant]=dict(keep=True if variant=="baseline" else bool(len(seeds)),
            supported_frames=n if variant=="baseline" else len(ids),
            supported_frame_ids=(valid if variant=="baseline" else valid[ids]).tolist(),viable_seeds=valid[seeds].tolist())
    return dict(valid_poses=n,max_gap_px=float(gap.max()) if n else None,required_px=pixel_floor,
        max_pair_mm=float(baseline.max()) if n else None,floor_mm=floor,
        joint_mode="both" if floor is not None else "depth_only_fallback_missing_static_calibration",
        decisions=decisions)
