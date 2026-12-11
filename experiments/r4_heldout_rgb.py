"""Four-view calibrated DTU RGB comparisons using frozen 2DGS model PLYs."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from e1.prepare import _calibration, _read, _resize, _roi

from . import dtu
from . import real_anchor_surface as surface
from .gaussian_front_probe import model_config
from .r4_c6_gaussian_readout import PIN, calibrated_camera, raster_self_check
from .round2_heldout import SIDES, SIDE_HASH


ROOT = Path('/UNICOMFS/sysu_xdliang_5/VRLab')


def psnr(mse):
    return None if mse == 0 else float(-10*np.log10(mse))


def metrics(gt, pred):
    """RGB [0,1]. SSIM uses an 11-pixel Gaussian window and valid centers only."""
    gt,pred = np.asarray(gt,dtype=np.float64),np.asarray(pred,dtype=np.float64)
    if (gt.ndim != 3 or gt.shape != pred.shape or gt.shape[2] != 3 or min(gt.shape[:2]) < 11
            or not np.isfinite(gt).all() or not np.isfinite(pred).all()
            or min(gt.min(),pred.min()) < 0 or max(gt.max(),pred.max()) > 1):
        raise ValueError('Metrics require corresponding finite [0,1] RGB images')
    mse=float(np.mean((gt-pred)**2))
    k=cv2.getGaussianKernel(11,1.5,cv2.CV_64F)

    def blur(x):
        return cv2.sepFilter2D(x,cv2.CV_64F,k,k,borderType=cv2.BORDER_REFLECT_101)[5:-5,5:-5]

    m1,m2=blur(gt),blur(pred)
    s1,s2=blur(gt*gt)-m1*m1,blur(pred*pred)-m2*m2
    cross=blur(gt*pred)-m1*m2
    c1,c2=.01**2,.03**2
    ssim=((2*m1*m2+c1)*(2*cross+c2))/((m1*m1+m2*m2+c1)*(s1+s2+c2))
    return dict(psnr_db=psnr(mse),mse_rgb=mse,ssim_rgb=float(ssim.mean()),
                valid_ssim_centers=int(ssim.shape[0]*ssim.shape[1]))


def heldout_inputs(assets,rgb,scan):
    camera_path=surface.verified(assets/'data'/f'scan{scan}'/'cameras.npz',dtu.HASHES[scan][0])
    records={}
    with np.load(camera_path,allow_pickle=False) as cams:
        for vid,digest in zip(SIDES,SIDE_HASH[scan]):
            f=surface.verified(rgb/'side_inputs'/f'scan{scan}'/f'{vid:06d}.png',digest)
            if ROOT not in f.resolve().parents:
                raise ValueError('Image resolves outside VRLab')
            raw=_read(f,3)
            if raw.shape!=(1200,1600,3):
                raise ValueError('Expected the uncropped and calibrated full-resolution DTU PNG')
            spec=dict(camera_id=vid,size=[1600,1200])
            roi,A=_roi(spec,raw.shape)
            if roi != [200,0,1200]:
                raise ValueError('Unexpected DTU crop')
            k,w2c,P,_=_calibration(spec,cams)
            w2c[:3,3]*=.001
            k_crop=A@k
            # Check the same distorted-free projection before/after area resize.
            world=np.c_[np.array([[0.,0.,1.],[.1,-.15,1.2],[-.17,.21,2.]]),np.ones(3)]@np.linalg.inv(w2c).T
            nw=world.copy(); nw[:,:3]*=1000
            initial=nw@P.T@A.T
            final=world@w2c[:3].T@k_crop.T
            np.testing.assert_allclose(initial[:,:2]/initial[:,2,None],final[:,:2]/final[:,2,None],rtol=0,atol=.01)
            cropped=_resize(raw,roi)
            records[vid]=dict(rgb=cropped,K=k_crop,w2c=w2c,raw_rgb_sha256=digest,crop=roi)
    return camera_path,records


def resolve(path,required=True):
    p=Path(path).resolve(strict=required)
    if ROOT not in p.parents:
        raise ValueError(f'Path outside the authorized server directory: {path}')
    return p


def run(args):
    for name in ('repo','assets','rgb','out'):
        setattr(args,name,resolve(getattr(args,name),name!='out'))
    h=subprocess.check_output(['git','-C',str(args.repo),'rev-parse','HEAD'],text=True).strip()
    touched=subprocess.check_output(['git','-C',str(args.repo),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if h!=PIN or touched:
        raise ValueError('Expected the clean pinned native MAtCha renderer')
    photo_bundle,inputs=heldout_inputs(args.assets,args.rgb,args.scan)
    arms={}
    for arm,step,folder in args.arm:
        if not re.fullmatch(r'[a-zA-Z0-9_.-]+',arm) or arm in arms or not step.isdecimal():
            raise ValueError(f'Invalid or duplicate arm label/step: {arm} {step}')
        folder=resolve(folder)
        cloud=resolve(folder/f'point_cloud/iteration_{int(step)}/point_cloud.ply')
        cfg_path=resolve(folder/'cfg_args')
        arms[arm]=(cloud,model_config(cfg_path),dict(iteration=int(step),cloud=str(cloud),
                                     cloud_sha256=surface.sha(cloud),cfg_sha256=surface.sha(cfg_path)))
    if len({bool(cfg.white_background) for _,cfg,_ in arms.values()})!=1:
        raise ValueError('All arms need the same fixed render background')
    identity=dict(scan=args.scan,dataset_revision=dtu.REVISION,renderer_sha=PIN,runner_sha256=surface.sha(Path(__file__)),
                  camera_sha256=surface.sha(photo_bundle),rgb_sha256={str(vid):s['raw_rgb_sha256'] for vid,s in inputs.items()},
                  models={label:record for label,(_,_,record) in arms.items()})
    receipt=args.out/'heldout-rgb.json'; images=args.out/'heldout-rgb.npz'
    if receipt.exists():
        prev=surface.read(receipt)
        if identity!=prev['inputs']:
            raise ValueError('Output already contains a different held-out comparison')
        surface.verified(images,prev['npz_sha256']); return
    args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel, render
    import torch

    pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=.5,debug=False)
    records={}
    rasters={f'view{vid}_gt_uint8':data['rgb'] for vid,data in inputs.items()}
    with torch.no_grad():
        calibration=raster_self_check(torch)
        cameras={vid:calibrated_camera(data,torch) for vid,data in inputs.items()}
        for arm,(cloud,cfg,_) in arms.items():
            model=GaussianModel(cfg.sh_degree)
            model.load_ply(str(cloud))
            bg=torch.full((3,),float(cfg.white_background),device='cuda',dtype=torch.float32)
            views=[]
            for vid,cam in cameras.items():
                pred=render(cam,model,pipe,bg)['render'].permute(1,2,0).cpu().numpy()
                if pred.shape!=inputs[vid]['rgb'].shape or not np.isfinite(pred).all():
                    raise ValueError('Mismatched or invalid calibrated render')
                pred=np.clip(pred,0,1)
                gt=inputs[vid]['rgb'].astype(np.float64)/255
                values=metrics(gt,pred)
                views.append(dict(view=vid,**values))
                rasters[f'view{vid}_{arm}_pred_float32']=pred
                print(f'{args.scan} {arm} view{vid} PSNR={values["psnr_db"]} SSIM={values["ssim_rgb"]}',flush=True)
            ps=[row['psnr_db'] for row in views]
            records[arm]=dict(views=views,equal_view_psnr_db=None if None in ps else float(np.mean(ps)),
                pooled_mse_psnr_db=psnr(float(np.mean([row['mse_rgb'] for row in views]))),
                equal_view_ssim=float(np.mean([row['ssim_rgb'] for row in views])))
            del model
    surface.npz_atomic(images,**rasters)
    surface.put(receipt,dict(inputs=identity,arms=records,projection_self_check=calibration,
        protocol=dict(views=list(SIDES),crop_left_top_size=[200,0,1200],raster=[256,256],
                      truth='float RGB 0-1 of verified 1600x1200 PNG crop after INTER_AREA',
                      prediction='native Gaussian render clipped to [0,1], no exposure fit',
                      psnr='all RGB pixels, peak=1; null means exact+infinite',
                      ssim='mean RGB-channel SSIM over valid 11x11 Gaussian 1.5 windows',
                      role='held-out appearance diagnostic, not used in any fitting'),
        npz_sha256=surface.sha(images)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scan',type=int,required=True,choices=tuple(SIDE_HASH))
    for label in ('repo','assets','rgb','out'):
        p.add_argument('--'+label,type=Path,required=True)
    p.add_argument('--arm',action='append',nargs=3,required=True,metavar=('LABEL','ITERATION','MODEL_DIR'))
    run(p.parse_args())
