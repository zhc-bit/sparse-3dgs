"""Replay MAtCha's original camera construction and per-vertex optical depth on CUDA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkstemp

import numpy as np


def digest(path):
    h=hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def values(x):
    return x.detach().double().cpu().numpy()


def summary(x):
    return {"median_um":float(np.median(np.abs(x))*1e6), "maximum_um":float(np.max(np.abs(x))*1e6)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("repo","scene","input","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    repo,scene,inp,out=[getattr(a,k).resolve() for k in ("repo","scene","input","out")]
    if out.exists():
        raise FileExistsError(out)
    official=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if official!="b119fd96e484fc81eb40623c1ea92ad3dbd3c21e":
        raise ValueError(official)
    os.chdir(repo)
    sys.path.insert(0,str(repo))
    import torch
    import yaml
    from matcha.pointmap.depthanythingv2 import get_pointmap_from_mast3r_scene_with_depthanything
    from matcha.dm_scene.cameras import CamerasWrapper, create_gs_cameras_from_pointmap
    from matcha.dm_utils.dataset_readers import read_extrinsics_binary, qvec2rotmat
    from matcha.dm_trainers.charts_alignment import align_charts_in_parallel

    config=yaml.safe_load((repo/"configs/charts_alignment/default.yaml").read_text())
    chart=scene/"charts_data.npz"
    with np.load(chart,allow_pickle=False) as archive:
        pts,depths=archive["pts"],archive["depths"]
        scale=float(archive["scale_factor"].item())
    height,width=depths.shape[1:]
    read=lambda path:json.loads(path.read_text())
    cams=read(scene/"cameras.json")
    c2w={Path(name).name:np.array(pose) for name,pose in zip(cams["filepaths"],cams["cams2world"])}
    calibrated={r["filename"]:r for r in read(inp/"input.json")["views"]}
    colmap_image=scene/"sparse/0/images.bin"
    colmap={v.name:v for v in read_extrinsics_binary(str(colmap_image)).values()}
    # Run the unmodified upstream SfM->DA function with the same defaults as scripts/align_charts.py.
    with torch.no_grad():
        pm,_,_=get_pointmap_from_mast3r_scene_with_depthanything(
            scene_source_path=str(scene),mast3r_scene_source_path=str(scene),
            n_images_in_pointmap=None,image_indices=None,white_background=False,
            depthanything_checkpoint_dir=str(repo/"Depth-Anything-V2/checkpoints"),depthanything_encoder="vitl",
            device=torch.device("cuda"),return_sfm_data=True,return_mast3r_pointmap=True,**config["pointmap"])
    # Capture the actual CamerasWrapper passed to ParallelAligner by the pinned official function.
    # Deliberately stop before optimizer construction. No parameter, depth label or pointcloud is fitted.
    captured={}
    class CamerasCaptured(Exception):
        pass
    def capture(**kwargs):
        captured["wrapper"]=kwargs["cameras"]
        raise CamerasCaptured
    scope=align_charts_in_parallel.__globals__
    original=scope["ParallelAligner"]
    scope["ParallelAligner"]=capture
    try:
        align_charts_in_parallel(pm, reference_data=None, masks=None,rendering_size=config["pointmap"]["max_img_size"],
            target_scale=config["scene"]["target_scale"], verbose=False, **config["alignment"])
    except CamerasCaptured:
        pass
    finally:
        scope["ParallelAligner"]=original
    wrapper=captured["wrapper"]
    # Independently reproduce the pre-scaling extent, and compare to the saved scalar.
    gs=create_gs_cameras_from_pointmap(pm, image_resolution=1,load_gt_images=True,max_img_size=config["pointmap"]["max_img_size"],
        use_original_image_size=True,average_focal_distances=False,verbose=False)
    expected_scale=config["scene"]["target_scale"]/CamerasWrapper(gs,no_p3d_cameras=False).get_spatial_extent()
    if not np.isclose(scale, expected_scale,rtol=3e-6,atol=1e-7):
        raise ValueError(f"Stored scale {scale} differs from rebuilt extent factor {expected_scale}")
    native=os.environ.get("NVIDIA_TF32_OVERRIDE")
    result=dict(protocol="native-chart-pose-replay-v2",official=official,source=digest(__file__),chart=digest(chart),
        json_camera=digest(scene/"cameras.json"),colmap_images=digest(colmap_image),input=digest(inp/"input.json"),
        scale=scale,replayed_scale=expected_scale,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
        tf32_override=native,tf32_at_capture=bool(torch.backends.cuda.matmul.allow_tf32),views={})
    d=np.diag([-1.,-1.,1.,1.])
    for i,highcam in enumerate(gs):
        name=Path(highcam.image_name).name
        if name!=Path(pm.img_paths[i]).name:
            raise ValueError("Reordered camera inputs")
        k=calibrated[name]
        nominal=np.linalg.inv(c2w[name])
        pose=np.asarray(k["world_to_camera_m"])
        ci=colmap[name]
        col=np.eye(4)
        col[:3,:3],col[:3,3]=qvec2rotmat(ci.qvec),ci.tvec
        v=pts[i].reshape(-1,3)
        zz=depths[i].ravel().astype(float)/scale
        projected=lambda m: (v.astype(float)/scale)@m[2,:3]+m[2,3]
        p3d=wrapper.p3d_cameras[i]
        x=torch.from_numpy(v.copy()).to(p3d.device)
        tr=p3d.get_world_to_view_transform()
        M=values(tr.get_matrix()[0])
        W=d@M.T
        W[:3,3]/=scale
        with torch.no_grad():
            exact=values(tr.transform_points(x)[:,2])/scale
        # On different toolkits this distinguishes camera-basis errors from pixel arithmetic.
        row=dict(filename=name,view=k["view"],shape=list(depths[i].shape),p3d_row_scaled=M.tolist(),
            p3d_w2c_m=W.tolist(),p3d_ndc_K=values(p3d.K[0]).tolist(),dataset_w2c_m=pose.tolist(),
            mast3r_json_w2c_m=nominal.tolist(),colmap_w2c_m=col.tolist(),
            p3d_gpu_saved=summary(exact-zz),p3d_matrix_saved=summary(projected(W)-zz),
            dataset_saved=summary(projected(pose)-zz),json_saved=summary(projected(nominal)-zz),
            colmap_saved=summary(projected(col)-zz))
        result["views"][str(k["view"])]=row
        print(name,{key:row[key] for key in ("p3d_gpu_saved","p3d_matrix_saved","dataset_saved","colmap_saved")},flush=True)
    result["passed"]=all(v["p3d_matrix_saved"]["maximum_um"]<=2. and v["p3d_gpu_saved"]["maximum_um"]<=2. for v in result["views"].values())
    out.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=mkstemp(dir=out.parent,prefix=out.name+".partial-")
    with os.fdopen(fd,"w",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(tmp,out)
    os.unlink(tmp)
    if not result["passed"]:
        raise ValueError(f"Captured cameras do not reproduce native depths to two micrometres. See {out}")


if __name__=="__main__":
    main()
