"""Export blinded three-camera Gaussian depth and actual triangulated match observations."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from e1.initialize import _anchors
from e1.io import read_json, sha, write_json
from . import dtu, matcha_batch
from .r3_prepare_surface import ALLOWED, GROUP, VIEWS, checked_receipt, check_model


def measured_anchors(matches, K, E, pose):
    matches=np.asarray(matches)
    labels=np.ones((256,256),np.uint8)
    full=_anchors(K,E,matches,labels)
    uv=full["anchor_uv"]
    xyz=full["anchor_xyz"]
    pixels=np.rint(uv).astype(int)
    # Recover the actual measured side pixels whose rays support this depth.
    # Each side must independently triangulate to within 5 mm at the same reference sample.
    lookup={tuple(p):j for j,p in enumerate(pixels)}
    side_uv=np.full((len(uv),2,2),np.nan)
    for idx in (1,2):
        rows=matches[matches[:,0]==idx]
        side=_anchors(K,E,rows,labels)
        raw_by_pixel={}
        for row in rows[np.isfinite(rows).all(1)]:
            raw_by_pixel.setdefault(tuple(row[1:3]),[]).append(row)
        for obs,point in zip(side["anchor_uv"],side["anchor_xyz"]):
            j=lookup.get(tuple(np.rint(obs).astype(int)))
            if j is None or np.linalg.norm(uv[j]-obs)>.5 or abs(xyz[j,2]-point[2])>.005:
                continue
            predicted=E[idx,:3,:3]@point+E[idx,:3,3]
            target=K[idx]@predicted
            if target[2]<=0:
                continue
            observed=np.asarray(raw_by_pixel[tuple(obs)])[:,3:5]
            errors=np.linalg.norm(observed-target[:2]/target[2],axis=1)
            best=int(np.argmin(errors))
            chosen=xyz[j]@E[idx,:3,:3].T+E[idx,:3,3]
            q=K[idx]@chosen
            if (errors[best]<=1.5 and q[2]>0
                    and np.linalg.norm(observed[best]-q[:2]/q[2])<=1.5):
                side_uv[j,idx-1]=observed[best]
    world=(xyz-pose[:3,3])@pose[:3,:3]
    return dict(anchor_uv=uv,anchor_z_m=xyz[:,2],anchor_xyz_world_m=world,
                anchor_sides=np.isfinite(side_uv).all(-1),anchor_side_uv=side_uv,
                anchor_reprojection_px=full["anchor_reprojection"])


def remap(render_wh,native_wh,native_K,target_K,cam,focal,pose,maps):
    from .training_frame_probe import warp_points
    from .gaussian_front_probe import center_grid
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    pix,inside=center_grid(render_wh,native_wh,warp_points(uv,native_K,target_K))
    q=np.clip(pix,0,np.asarray(render_wh)-1)
    directions=np.column_stack([(q-(np.asarray(render_wh)-1)/2)/focal,np.ones(len(q))])
    directions=directions@np.asarray(cam["rotation"]).T
    center=np.asarray(cam["position"])
    offset=float(pose[2,:3]@center+pose[2,3])
    factor=directions@pose[2,:3]
    rays=np.column_stack([np.broadcast_to(center,directions.shape),directions])
    result=dict(mapped_valid=inside.reshape(256,256),raster_rays=rays.reshape(256,256,6).astype(np.float32),
                raster_offset_m=np.float64(offset),raster_factor=factor.reshape(256,256),
                raster_xy=pix.reshape(256,256,2),native_render_wh=np.asarray(render_wh))
    for name,image in maps.items():
        if image.shape!=tuple(render_wh[::-1]) or not np.isfinite(image).all():
            raise ValueError("Invalid official renderer output")
        x=image[q[:,1],q[:,0]]
        if name=="alpha":
            if x.min() < -1e-5 or x.max()>1.00001:
                raise ValueError("Integrated opacity outside physical bounds")
            val=np.where(inside,x,np.nan)
        else:
            val=np.where(inside & (x>0),offset+factor*x,np.nan)
        result[name]=val.reshape(256,256).astype(np.float32)
    return result


def export(work,repo,scan):
    import cv2
    from . import gaussian_front_probe as gp
    from .training_frame_probe import calibrated_target
    if (subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()!=gp.PIN
            or subprocess.check_output(["git","-C",str(repo),"status","--porcelain","--untracked-files=no"],text=True).strip()):
        raise ValueError("Require unchanged official MAtCha checkout")
    sys.path.insert(0,str(repo/"2d-gaussian-splatting"))
    from gaussian_renderer import GaussianModel,render
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras
    from utils.camera_utils import camera_to_JSON,loadCam
    from types import SimpleNamespace
    import torch
    site=work/f"e2/scan{scan}"
    model=site/"models"/GROUP
    mesh=site/"final_meshes"/GROUP/gp.TETRA
    native=site/"native"
    mesh_receipt=check_model(site,native)
    inp=site/"input"
    input_note=read_json(inp/"input.json")
    if [input_note["inputs"][k] for k in ("cameras.npz",*(f"image/{v:06d}.png" for v in VIEWS))]!=list(dtu.HASHES[scan]):
        raise ValueError("Different three-view source")
    cfg=gp.model_config(model/"cfg_args")
    trained=read_json(model/"cameras.json")
    sfm=checked_receipt(native,"sfm")["artifacts"]
    ext=read_extrinsics_binary(str(gp.checked(native/"sparse/0/images.bin",sfm["sparse/0/images.bin"])))
    intr=read_intrinsics_binary(str(gp.checked(native/"sparse/0/cameras.bin",sfm["sparse/0/cameras.bin"])))
    rows={r["view"]:r for r in input_note["views"]}
    if set(rows)!=set(VIEWS):
        raise ValueError("Unexpected input views")
    folder=work/f"inputs/scan{scan}"
    notes={};src={}
    for v in VIEWS:
        s=read_json(folder/"feature-sources"/f"{v}.json")
        f=Path(s["folder"])
        fm=read_json(gp.checked(f/"features.json",s["receipt_sha256"]))
        gp.checked(f/"features.npz",s["features_sha256"])
        if (fm["ids"]!=[v]+sorted(set(VIEWS)-{v}) or fm["sha256"]!=s["features_sha256"]
                or tuple(fm["inputs"])!=dtu.HASHES[scan] or fm["stage"]!="complete"):
            raise ValueError("Unexpected match source")
        src[str(v)]=s
    identity=dict(scan=scan,group=GROUP,mesh_receipt=mesh_receipt,training_sha256=sha(model/"round2-refine.json"),
                  cameras_sha256=sha(model/"cameras.json"),input_sha256=sha(inp/"input.json"),features=src,
                  output_code=sha(__file__),source_revision=gp.PIN)
    seal=folder/"inputs.json"
    if seal.exists():
        old=read_json(seal)
        if old["identity"]!=identity:
            raise ValueError("Inputs exist under different source provenance")
        for view in old["views"].values():
            gp.checked(folder/view["file"],view["sha256"])
        return old
    camdata=gp.checked(inp/"cameras.npz",input_note["outputs"]["cameras.npz"])
    with torch.no_grad(),np.load(camdata,allow_pickle=False) as cams:
        pc=GaussianModel(cfg.sh_degree)
        pc.load_ply(str(model/gp.CLOUD))
        bg=torch.full((3,),float(cfg.white_background),dtype=torch.float32,device="cuda")
        pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=1.,debug=False)
        for i,v in enumerate(sorted(VIEWS)):
            row=rows[v]
            if row["crop"]!=[200,0,1200]:
                raise ValueError("Unexpected raw DTU crop")
            selected={k:o for k,o in ext.items() if int(Path(o.name).stem)==v}
            if len(selected)!=1:
                raise ValueError("Camera is absent or duplicated")
            info,=readColmapCameras(selected,intr,str(native/cfg.images))
            tc,=[c for c in trained if int(Path(c["img_name"]).stem)==v]
            cam=camera_to_JSON(tc["id"],info)
            for k in ("position","rotation","fx","fy","width","height"):
                np.testing.assert_allclose(cam[k],tc[k],rtol=1e-7,atol=1e-6)
            live=loadCam(cfg,tc["id"],info,1.)
            pkg=render(live,pc,pipe,bg)
            maps={name:pkg[key][0].detach().cpu().numpy() for name,key in
                  (("median_m","surf_depth"),("expected_m","rend_depth"),("alpha","rend_alpha"))}
            mat=cams[f"world_mat_{i}"].astype(np.float32)@cams[f"scale_mat_{i}"].astype(np.float32)
            k=cv2.decomposeProjectionMatrix(mat[:3,:4])[0]
            k=k/k[2,2]
            tk,wh=calibrated_target(k,1200,1200)
            if wh!=(cam["width"],cam["height"]):
                raise ValueError("Official rectification dimensions changed")
            pose=np.asarray(row["world_to_camera_m"])
            grid=remap((live.image_width,live.image_height),wh,k,tk,cam,[live.focal_x,live.focal_y],pose,maps)
            feature=Path(src[str(v)]["folder"])/"features.npz"
            with np.load(feature,allow_pickle=False) as data:
                order=src[str(v)]["order"];K=data["K"];E=data["w2c"]
                np.testing.assert_allclose(K,[rows[n]["K_depth"] for n in order],rtol=0,atol=1e-4)
                np.testing.assert_allclose(E,[np.asarray(rows[n]["world_to_camera_m"])@np.linalg.inv(pose) for n in order],
                                           rtol=0,atol=1e-7)
                anchors=measured_anchors(data["matches"],K,E,pose)
            dst=folder/f"view{v}.npz"
            gp.save_npz(dst,dict(**grid,**anchors,K=K[0],w2c=pose,side_ids=np.asarray(order[1:]),view=np.int64(v)))
            notes[str(v)]=dict(file=dst.name,sha256=sha(dst),anchors=len(anchors["anchor_uv"]),
                               both_sides=int(anchors["anchor_sides"].all(1).sum()),mapped=int(grid["mapped_valid"].sum()))
            print(f"scan{scan} view{v}",notes[str(v)],flush=True)
    result=dict(identity=identity,scan=scan,group=GROUP,views=notes,mesh=str(mesh),
                mesh_sha256=sha(mesh),camera_depth="optical z metres",
                target_grid="central 256 square; nearest official training raster sample",
                evidence="calibrated three real images and their frozen Gaussian fit")
    write_json(seal,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--scan",type=int,choices=dtu.HASHES,required=True)
    a=p.parse_args()
    for path in (a.work,a.repo):
        if ALLOWED not in path.resolve().parents:
            p.error("Inputs and outputs must be within the permitted server root")
    with matcha_batch.shared_record(a.work/f"inputs/scan{a.scan}","export"):
        export(a.work.resolve(),a.repo.resolve(),a.scan)


if __name__=="__main__":
    main()
