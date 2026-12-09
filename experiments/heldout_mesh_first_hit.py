"""Post-freeze transfer audit of real surface edits on four independent full-camera ray grids."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import real_anchor_surface as surface


HELD=(23,24,26,27)
SIZE=256
ARMS=surface.ARMS
POLICY=dict(heldout=list(HELD),input_positive_control=25,width=SIZE,height=SIZE,
            origin="DTU world metres",depth="positive optical-axis z metres",
            metric="Open3D all rays; separate independent GPU raster validation",
            hit_agreement_min=.999,common_p999_mm_max=.25,footprint_all_pixel_tolerance_mm=.25)


def camera(asset,scan,cid):
    from e1.prepare import _calibration,_roi
    from .dtu import HASHES
    with np.load(surface.verified(asset,HASHES[scan][0]),allow_pickle=False) as data:
        spec=dict(camera_id=cid,size=[1600,1200])
        k,e,_,_=_calibration(spec,data)
        roi,transform=_roi(spec,(1200,1600,3))
    if roi!=[200,0,1200]:
        raise ValueError("Unexpected DTU image crop")
    e[:3,3]*=.001
    return dict(K=transform@k,w2c=e)


def pfm_source(assets,truth,scan,cid):
    from . import audit,dtu
    f=truth/f"scan{scan}"/"truth.json"
    rec=surface.read(f)
    if rec["scan"]!=scan or rec["cameras_sha256"]!=dtu.HASHES[scan][0]:
        raise ValueError("PFM manifest and pinned camera differ")
    target=[x for x in rec["views"] if x["camera"]==cid]
    if not target and cid==25:
        pfm=assets/"data/audit"/f"scan{scan}_25.pfm"
        digest=dtu.verify_truth(pfm,scan)
    else:
        expected=f"depth_map_{cid:04d}.pfm"
        if len(target)!=1 or target[0]["pfm"]!=expected or not (
                "/"+target[0]["entry"].replace(chr(92),"/")).endswith(f"/scan{scan}/{expected}"):
            raise ValueError(f"Missing or mismatched scan {scan} view {cid} PFM receipt")
        pfm=f.parent/expected
        digest=target[0]["sha256"]
        surface.verified(pfm,digest)
        if pfm.stat().st_size!=target[0]["bytes"]:
            raise ValueError("PFM byte count changed")
    return audit.read_depth(pfm)[0].astype(float),digest


def clip_camera_plane(x,faces,near=.0001):
    """Clip only crossing triangles in 3D camera coordinates, prior to perspective division."""
    import torch
    visible=x[:,2]>=near
    if bool(visible.all()):
        return x,faces
    count=visible[faces].sum(1)
    groups=[faces[count==3]]
    pieces=[x];offset=len(x)
    for num in (1,2):
        crossing=faces[count==num]
        if not len(crossing):
            continue
        # Rotate each triangle so the unique inside (or outside) vertex is first.
        pivot=(visible[crossing] if num==1 else ~visible[crossing]).long().argmax(1)
        order=(pivot[:,None]+torch.arange(3,device=x.device))%3
        rotated=crossing.gather(1,order)
        tri=x[rotated];a=tri[:,0];b=tri[:,1];c=tri[:,2]
        def cut(target):
            weight=((near-a[:,2])/(target[:,2]-a[:,2]))[:,None]
            return a+(target-a)*weight
        new=torch.stack((cut(b),cut(c)),1).reshape(-1,3)
        ids=torch.arange(offset,offset+len(new),device=x.device).reshape(-1,2)
        pieces.append(new);offset+=len(new)
        if num==1:
            groups.append(torch.stack((rotated[:,0],ids[:,0],ids[:,1]),1))
        else:
            groups.extend([torch.stack((ids[:,0],rotated[:,1],rotated[:,2]),1),
                           torch.stack((ids[:,0],rotated[:,2],ids[:,1]),1)])
    return torch.cat(pieces),torch.cat(groups)


def raster_projection(x,k):
    import torch
    # Unreferenced vertices behind the clipped plane may remain in the vertex array.
    uv=(x@k.T)[:,:2]/x[:,2,None].clamp_min(1.e-8)
    return torch.cat([1.-(2.*uv+1.)/SIZE,x[:,2,None]],1).float()


def gpu_render(mesh,cam):
    import torch
    from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes
    from pytorch3d.structures import Meshes
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    with torch.no_grad():
        p=torch.as_tensor(np.asarray(mesh.vertices),dtype=torch.float64,device="cuda")
        f=torch.as_tensor(np.asarray(mesh.triangles),dtype=torch.int64,device="cuda")
        e=torch.as_tensor(cam["w2c"],dtype=p.dtype,device=p.device)
        k=torch.as_tensor(cam["K"],dtype=p.dtype,device=p.device)
        x=p@e[:3,:3].T+e[:3,3]
        x,f=clip_camera_plane(x,f)
        vertices=raster_projection(x,k)
        if not len(f):
            return np.full((SIZE,SIZE),np.nan,np.float32),dict(device=torch.cuda.get_device_name(),
                       torch=str(torch.__version__),clipped_empty=True)
        # Bound bin lists; independent full CPU rendering checks coarse-bin overflow and silhouettes.
        mesh_ndc=Meshes(verts=[vertices],faces=[f])
        args=dict(image_size=SIZE,blur_radius=0.,faces_per_pixel=1,bin_size=16,
                  max_faces_per_bin=max(10000,min(len(f),180000)),perspective_correct=True,cull_backfaces=False)
        pix,z,_,_=rasterize_meshes(mesh_ndc,**args)
        found=pix[0,:,:,0]>=0
        depth=torch.where(found,z[0,:,:,0],torch.full_like(z[0,:,:,0],float("nan")))
        return depth.cpu().numpy(),dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                                        bin_size=16,max_faces_per_bin=args["max_faces_per_bin"])


def compare(cpu,gpu,region=None):
    mask=np.ones(cpu.shape,bool) if region is None else np.asarray(region,bool)
    n=int(mask.sum());a=np.isfinite(cpu)&(cpu>0);b=np.isfinite(gpu)&(gpu>0)
    common=mask&a&b;diff=np.abs(cpu[common].astype(float)-gpu[common])*1000.
    same=int(((a==b)&mask).sum())
    p999=float(np.percentile(diff,99.9)) if len(diff) else None
    worst=float(np.max(diff)) if len(diff) else None
    return dict(pixels=n,hit_agree=same,visibility_agreement=same/n if n else None,
                common=int(common.sum()),common_p999_mm=p999,common_max_mm=worst,
                cpu_only=int((mask&a&~b).sum()),gpu_only=int((mask&~a&b).sum()),
                grid_pass=bool(n and same/n>=.999 and len(diff) and p999<=.25),
                footprint_pass=bool(same==n and (worst is None or worst<=.25)))


def first_layer(folder,mesh_path,digest,cam,identity,threads,retry):
    f=folder/"depths"/(digest+".npz")
    note=f.with_suffix(".json")
    if note.exists():
        rec=surface.read(note)
        if rec["inputs"]!=identity:
            raise ValueError("Ray cache already exists under different frozen inputs")
        surface.verified(f,rec["npz_sha256"])
        if not retry or rec["gpu"]["status"]=="rendered":
            with np.load(f,allow_pickle=False) as d:
                return {k:d[k] for k in d.files},rec
    mesh,scene=surface.mesh_scene(mesh_path,threads)
    uv=np.indices((SIZE,SIZE))[::-1].reshape(2,-1).T
    z,idx,_=surface.cast(scene,surface.raw_rays(cam,uv),threads)
    cpu=z.astype(np.float32).reshape(SIZE,SIZE)
    try:
        gpu,meta=gpu_render(mesh,cam)
        if gpu.shape!=cpu.shape:
            raise ValueError("Wrong CUDA raster size")
        meta=dict(status="rendered",**meta,agreement=compare(cpu,gpu))
    except (ImportError,RuntimeError,TypeError,ValueError) as exc:
        gpu=np.full_like(cpu,np.nan)
        meta=dict(status="failed",error=f"{type(exc).__name__}: {exc}"[:1400])
    maps=dict(depth_m=cpu,face_id=idx.reshape(SIZE,SIZE),gpu_depth_m=gpu)
    surface.npz_atomic(f,**maps)
    rec=dict(inputs=identity,npz_sha256=surface.sha(f),gpu=meta,budget=SIZE*SIZE)
    surface.put(note,rec)
    return maps,rec


def scored(gt,before,after,mask):
    stats=surface.paired_rays(gt,before.astype(float)*1000.,after.astype(float)*1000.,mask)
    stats["total_pixels"]=int(mask.sum())
    stats["changed_gt_0p25mm"]=int((mask&(gt>0)&np.isfinite(gt)&np.isfinite(before)&np.isfinite(after)
                                     &(abs(before-after)>.00025)).sum())
    return stats


def one(root,assets,truth,scan,cid,threads,retry):
    from . import dtu
    strict_dir=root/"metrics/local-surface"/f"scan{scan}"
    _,views,manifest=surface.load_input(root,scan)
    seal=surface.verify_seal(strict_dir,manifest)
    seal_sha=surface.sha(strict_dir/"sealed.json")
    cams=assets/f"data/scan{scan}/cameras.npz"
    cam=camera(cams,scan,cid)
    if cid==25:
        for k,tol in (("w2c",1.e-7),("K",1.e-4)):
            np.testing.assert_allclose(cam[k],views[25][k],rtol=0,atol=tol)
    folder=root/"metrics/heldout-surface"/f"scan{scan}"/f"view{cid}"
    shared=dict(code=surface.sha(Path(__file__)),geometry_code=surface.sha(Path(surface.__file__)),
                protocol=POLICY,strict_seal=seal_sha,camera_sha=dtu.HASHES[scan][0],scan=scan,view=cid)
    arm_hashes={a:seal["arms"][a]["mesh_sha256"] for a in ARMS}
    masks={};buffers={};notes={}
    for arm,digest in arm_hashes.items():
        if digest not in buffers:
            buffers[digest],notes[digest]=first_layer(folder,strict_dir/arm/"mesh.ply",digest,cam,
                    dict(**shared,mesh=digest),threads,retry)
        with np.load(strict_dir/arm/"removed_face_ids.npz",allow_pickle=False) as d:
            ids=d["original_triangle_ids"]
        base=buffers[arm_hashes["original"]]
        masks[arm]=np.isin(base["face_id"],ids)
    listing=dict(**shared,arms=arm_hashes,shape=[SIZE,SIZE],budget=SIZE*SIZE,
                 K=cam["K"].tolist(),w2c=cam["w2c"].tolist(),
                 layers={d:r["npz_sha256"] for d,r in notes.items()})
    surface.put(folder/"arms.json",listing)
    gt,gt_hash=pfm_source(assets,truth,scan,cid)
    if gt.shape!=(SIZE,SIZE):
        raise ValueError("Unexpected PFM grid for full-camera evaluation")
    valid=np.isfinite(gt)&(gt>0)
    results={}
    base=buffers[arm_hashes["original"]];base_note=notes[arm_hashes["original"]]
    for arm,digest in arm_hashes.items():
        cur=buffers[digest];note=notes[digest];foot=masks[arm]
        pre=base["depth_m"];post=cur["depth_m"]
        r=dict(all=scored(gt,pre,post,valid),footprint=scored(gt,pre,post,foot),
               full_grid_lost=int((np.isfinite(pre)&~np.isfinite(post)).sum()),
               full_grid_gained=int((~np.isfinite(pre)&np.isfinite(post)).sum()))
        if base_note["gpu"]["status"]==note["gpu"]["status"]=="rendered":
            g0=base["gpu_depth_m"];g1=cur["gpu_depth_m"]
            cb=compare(pre,g0,foot);ca=compare(post,g1,foot)
            approved=(base_note["gpu"]["agreement"]["grid_pass"] and note["gpu"]["agreement"]["grid_pass"]
                      and cb["footprint_pass"] and ca["footprint_pass"])
            r["gpu_check"]=dict(accepted=approved,before_footprint=cb,after_footprint=ca,
                                all=scored(gt,g0,g1,valid),footprint=scored(gt,g0,g1,foot))
        else:
            r["gpu_check"]=dict(accepted=False,error="No independent raster for at least one mesh")
        results[arm]=r
    rec=dict(scan=scan,view=cid,role="input_control" if cid==25 else "held_out",
             budget=SIZE*SIZE,arms_sha=surface.sha(folder/"arms.json"),pfm_sha=gt_hash,
             valid_pfm=int(valid.sum()),primary="Open3D full-grid physical first hit",arms=results)
    surface.put(folder/"scores.json",rec)
    print("heldout-first-hit",scan,cid,score_line(rec),flush=True)
    return rec


def score_line(rec):
    return {a:dict(rescued=r["all"]["rescued_20"],new=r["all"]["new_severe_20"],lost=r["all"]["lost"],
                   valid_gpu=r["gpu_check"]["accepted"]) for a,r in rec["arms"].items()}


def aggregate(records):
    if tuple(sorted(r["view"] for r in records))!=tuple(sorted(HELD)):
        raise ValueError("Four unique held-out cameras required")
    out={}
    for arm in ARMS:
        rows=[r["arms"][arm] for r in records]
        categories={}
        for region in ("all","footprint"):
            sub=[r[region] for r in rows]
            pooled={k:sum(r[k] for r in sub) for k in sub[0] if not k.endswith("mae_mm")}
            for k in ("before_paired_mae_mm","after_paired_mae_mm","delta_paired_mae_mm"):
                pooled[k]=(sum(r["paired"]*r[k] for r in sub if r["paired"])/pooled["paired"]
                           if pooled["paired"] else None)
            categories[region]=pooled
        out[arm]=dict(**categories,full_grid_lost=sum(r["full_grid_lost"] for r in rows),
                      full_grid_gained=sum(r["full_grid_gained"] for r in rows),
                      gpu_checks_passed=sum(r["gpu_check"]["accepted"] for r in rows))
    return out


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","assets","truth"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--scan",required=True,type=int,choices=surface.DEV)
    p.add_argument("--views",type=int,nargs="+",choices=HELD+(25,),default=(25,)+HELD)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--retry-gpu",action="store_true",help="Retry a cache whose raster backend failed")
    a=p.parse_args()
    if a.threads<1 or len(set(a.views))!=len(a.views):
        p.error("Positive thread count and distinct views are required")
    root=a.run.resolve(strict=True);assets=a.assets.resolve(strict=True);truth=a.truth.resolve(strict=True)
    out=root/"metrics/heldout-surface"/f"scan{a.scan}";out.mkdir(parents=True,exist_ok=True)
    for cid in a.views:
        folder=out/f"view{cid}";folder.mkdir(exist_ok=True)
        with (folder/"score.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            one(root,assets,truth,a.scan,cid,a.threads,a.retry_gpu)
    with (out/"summary.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        paths=[out/f"view{i}/scores.json" for i in HELD]
        if all(f.is_file() for f in paths):
            records=[surface.read(f) for f in paths]
            for f,r in zip(paths,records):
                surface.verified(f.parent/"arms.json",r["arms_sha"])
            surface.put(out/"heldout.json",dict(scan=a.scan,views=list(HELD),
                    view_score_sha={str(r["view"]):surface.sha(f) for r,f in zip(records,paths)},
                    arms=aggregate(records)))


if __name__=="__main__":
    main()
