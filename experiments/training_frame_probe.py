"""Replay MAtCha's prescribed three-view RGB rectification and compare projections in the same output pixels."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import mesh_frame_probe as probe, round2_results as results
from .ray_error_decomposition import put, sha


def calibrated_target(source_k, width, height):
    # The frozen input is square. In upstream load_images(size=512,square_ok=False)
    # the original square produces 512x384, before the calibrated target is designed.
    if width!=1200 or height!=1200:
        raise ValueError("Expected the frozen 1200x1200 crop for the specified preprocessing")
    principal=source_k[:2,2]
    radii=np.minimum(principal,[width,height]-principal).astype(int)
    long_edge=int(2*radii.max())
    shape=np.array([2*(int(round(long_edge*i/512))//2) for i in (512,384)])
    scales=np.array([round(int(i)*512/max(shape))/i for i in shape])
    target=source_k.copy()
    target[:2,2]=shape//2
    target[0,0],target[1,1]=source_k.diagonal()[:2].mean()*np.sqrt(np.prod(scales))/scales
    return target,tuple(map(int,shape))


def warp_points(uv256,src_k,tar_k):
    # 256-depth coordinates correspond to the *prepared 1200x1200 input*, with half-pixel resize.
    crop=(uv256+.5)*(1200./256.)-.5
    v=np.column_stack([crop,np.ones(len(crop))])
    warped=v@np.linalg.solve(src_k.T,tar_k.T)
    return warped[:,:2]/warped[:,2:3]


def run(root,scan,group):
    import cv2
    from . import dtu
    site=results.site(scan)
    src=results.Sources(root)
    hashes={}
    inp=src.read(site+"/input/input.json")
    native=src.read(site+"/native/round2-sfm.json")
    raw=probe.source(root,f"e2/data/scan{scan}/cameras.npz",hashes,dtu.HASHES[scan][0])
    prepared=probe.source(root,site+"/input/cameras.npz",hashes,inp["outputs"]["cameras.npz"])
    trained_path=site+f"/models/{group}/cameras.json"
    cameras=json.loads(probe.source(root,trained_path,hashes).read_bytes())
    output={}
    with np.load(raw,allow_pickle=False) as archive,np.load(prepared,allow_pickle=False) as pfile:
        for i,row in enumerate(sorted(inp["views"],key=lambda x:x["filename"])):
            view=row["view"]
            img="images/"+row["filename"]
            before=probe.source(root,site+"/input/"+img,hashes,inp["outputs"][img])
            after=probe.source(root,site+"/native/"+img,hashes,native["artifacts"][img])
            raw_img=cv2.imread(str(before))
            native_img=cv2.imread(str(after))
            mat=pfile[f"world_mat_{i}"].astype(np.float32)@pfile[f"scale_mat_{i}"].astype(np.float32)
            src_k=cv2.decomposeProjectionMatrix(mat[:3,:4])[0]
            src_k=src_k/src_k[2,2]
            target,wh=calibrated_target(src_k,raw_img.shape[1],raw_img.shape[0])
            if native_img.shape[:2]!=wh[::-1]:
                raise ValueError(f"Replayed frame dimensions differ for view {view}: {wh} vs {native_img.shape}")
            maps=cv2.initUndistortRectifyMap(src_k,np.zeros(4),None,target,wh,cv2.CV_32FC2)
            decoded=cv2.remap(raw_img,*maps,interpolation=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE)
            error=np.abs(decoded.astype(np.int16)-native_img)
            camera=next(c for c in cameras if int(Path(c["img_name"]).stem)==view)
            if tuple((camera["width"],camera["height"]))!=wh:
                raise ValueError("Unexpected trained camera dimensions")
            p,center=probe.physical_camera(archive[f"world_mat_{view}"])
            xy=np.arange(0,256,8)
            uv=np.stack(np.meshgrid(xy,xy,indexing="xy"),axis=-1).reshape(-1,2)
            mapped=warp_points(uv,src_k,target)
            keep=np.all((mapped>=0)&(mapped<np.array(wh)-1),axis=1)
            uv=uv[keep]
            mapped=mapped[keep]
            r=probe.raw_rays(p,uv)
            R=np.asarray(camera["rotation"])
            loc=np.asarray(camera["position"])*1000.
            measured={}
            for z in (400,650,1000):
                cv=(center+r*z-loc)@R
                pred=cv[:,:2]/cv[:,2:3]*[camera["fx"],camera["fy"]]+np.array(wh)/2
                measured[str(z)]=dict(same_rectified_image_px=probe.quantile(np.linalg.norm(pred-mapped,axis=1)),
                        per_axis_mean_image_px=(pred-mapped).mean(0).tolist(),
                        same_original_crop256_px=probe.quantile(np.linalg.norm((pred-mapped)*
                            [src_k[0,0]/target[0,0],src_k[1,1]/target[1,1]]*256/1200,axis=1)))
            output[view]=dict(raw_crop_wh=[1200,1200],rectified_wh=wh,target_K=target.tolist(),
                model_focal_xy=[camera["fx"],camera["fy"]],model_centre_difference_mm=float(np.linalg.norm(loc-center)),
                in_frame_grid_points=len(uv),rgb_pixels=error.shape[0]*error.shape[1],
                red_green_blue_triplet_exact_fraction=float((error==0).all(2).mean()),
                rgb_mean_absolute_error_0_to_255=float(error.mean()),rgb_max_absolute_error=int(error.max()),
                at_camera_z_mm=measured)
    return dict(scan=scan,group=group,views=output,source_sha256={**hashes,**{k:v["sha256"] for k,v in src.hashes.items()}},
        implementation=sha(Path(__file__)),scope="Target RGB reproduced from pinned calibrated preprocessing; trained centred-FoV projections compared in target native pixels, then mapped back to original 256 pixel units.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--scan",type=int,required=True,choices=results.SCANS)
    p.add_argument("--group",default="full_spatial",choices=results.GROUPS)
    args=p.parse_args()
    root=args.run.resolve(strict=True)
    report=run(root,args.scan,args.group)
    path=root/"metrics/mesh-frame-probe"/f"training-scan{args.scan}-{results.digest(results.encode(report))[:16]}.json"
    put(path,report)
    print(json.dumps(dict(path=str(path),views={k:dict(rgb_exact=v["red_green_blue_triplet_exact_fraction"],
        rgb_mae=v["rgb_mean_absolute_error_0_to_255"],rectified=v["rectified_wh"],
        crop256=v["at_camera_z_mm"]["650"]["same_original_crop256_px"]) for k,v in report["views"].items()})),flush=True)


if __name__=="__main__":
    main()
