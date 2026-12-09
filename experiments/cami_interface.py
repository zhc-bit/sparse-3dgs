"""Measure CamI2V's native demo and calibrated adapter on signed horizontal motion."""
import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from e1 import cami, controlled, initialize, policy
from e1.io import load_npz, read_json, sha, write_json
from . import pose_probe, real
from .dtu import HASHES
from .replay_geometry import camera_stream, event


PINNED = {
    "demo/cami2v_test.py": "20ff5c3450f3d0297a030d5d4f1b76136abf30fe",
    "CameraControl/data/single_image_for_inference.py": "6fa43484b0c2864a9c9e89fca60417523b50e288",
    "CameraControl/data/utils.py": "598acd974dc29ff06697360fcf9ee2b73bed5d79",
}
SUFFIX = " dramatic camera movement, high quality, cinematic shot, photorealistic, detailed fur, smooth motion"
ENTRIES = ("official", "adapter", "adapter-caption")
# Frozen E2 validation/test scenes are deliberately absent from the development controls.
DEVELOPMENT_REFERENCES = ("scan24", "scan37", "scan40", "scan106")


def development_scan(reference):
    if reference not in DEVELOPMENT_REFERENCES:
        raise ValueError(f"Undeclared development reference: {reference}")
    return int(reference.removeprefix("scan"))


def verify_demo(repo):
    for rel, expected in PINNED.items():
        raw=(repo/rel).read_bytes().replace(b"\r\n",b"\n")
        blob=b"blob "+str(len(raw)).encode()+b"\x00"+raw
        if hashlib.sha1(blob).hexdigest()!=expected:
            raise ValueError("Official frontend source differs at "+rel)


def trajectory(name):
    if name=="stationary":
        return np.tile(np.eye(4),(16,1,1))
    return policy.motion({"positive":"right","negative":"left"}[name],.38)


def raw_reference(folder):
    from e1.prepare import _read, _roi, _resize, _calibration
    images,intrinsics,poses,files=[],[],[],[folder/"cameras.npz"]
    with np.load(files[0],allow_pickle=False) as cameras:
        for i in (25,22,28):
            path=folder/"image"/f"{i:06d}.png"
            files.append(path)
            image=_read(path,3)
            view=dict(camera_id=i,size=[1600,1200])
            roi,transform=_roi(view,image.shape)
            K,E,_,_=_calibration(view,cameras)
            E[:3,3]*=.001
            if not poses:
                reference_pose=E.copy()
            poses.append(E @ np.linalg.inv(reference_pose))
            images.append(_resize(image,roi))
            intrinsics.append(transform @ K)
    detector=cv2.SIFT_create(nfeatures=2500)
    features=[detector.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),None) for im in images]
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    uv0,des0=features[0]
    matches=[]
    for i,(uv,des) in enumerate(features[1:],1):
        if des is None or des0 is None or min(len(des),len(des0))<2:
            continue
        reverse={a.queryIdx:a.trainIdx for a,b in matcher.knnMatch(des,des0,k=2) if a.distance<.75*b.distance}
        for a,b in matcher.knnMatch(des0,des,k=2):
            if a.distance<.75*b.distance and reverse.get(a.trainIdx)==a.queryIdx:
                matches.append((i,*uv0[a.queryIdx].pt,*uv[a.trainIdx].pt))
    scene=dict(images=np.stack(images),K=np.stack(intrinsics),w2c=np.stack(poses),weak=np.zeros((256,256),bool))
    init=initialize._anchors(scene["K"],scene["w2c"],np.asarray(matches).reshape(-1,5),np.ones((256,256),int))
    # This fallback uses measured SIFT anchors only for the pose diagnostic. The
    # Each scene must use the same anchor source across frontends.
    source=dict(method="mutual_SIFT_ratio_0.75",inputs={f.name:sha(f) for f in files},
                matches=len(matches),anchors=len(init["anchor_xyz"]))
    return scene,init,source


def reference(args):
    if args.reference=="controlled":
        scene=controlled.observations(dict(seed=23,turns=0,weak_z=1.90,has_card=True))
        init=initialize.initialize(**{k:scene[k] for k in ("images","K","w2c","matches","mono","labels")})
        return scene,init,"controlled-seed23-turn0"
    scan=development_scan(args.reference)
    if args.raw_scan:
        files=[args.raw_scan/"cameras.npz",*(args.raw_scan/f"image/{i:06d}.png" for i in (22,25,28))]
        if tuple(sha(f) for f in files)!=HASHES[scan]:
            raise ValueError("Raw scan does not match the registered development scene")
        return raw_reference(args.raw_scan)
    folder=args.features or (args.assets/"runs/dtu_e1"/args.reference)
    data=folder/"features.npz"
    rec=read_json(folder/"features.json")
    if (rec.get("stage")!="complete" or rec["ids"]!=[25,22,28] or int(rec["scan"])!=scan
            or tuple(rec.get("inputs",()))!=HASHES[scan] or rec["sha256"]!=sha(data)):
        raise ValueError(f"Expected frozen calibrated features and original input hashes for {args.reference}")
    scene=load_npz(data)
    scene["weak"]=np.zeros((256,256),bool)
    init=initialize._anchors(scene["K"],scene["w2c"],scene["matches"],np.ones((256,256),int))
    return scene,init,rec["sha256"]


def official_class(repo):
    # When visualization imports are installed, execute the full official module.
    if importlib.util.find_spec("open3d") is not None:
        from demo.cami2v_test import Image2Video
        return Image2Video,"full_upstream_module"
    # The upstream demo eagerly imports Open3D for an optional point-cloud export.
    # Load the exact pinned function/class definitions when that exporter is absent.
    # No model, camera processing, schedule or sampling implementation is substituted.
    import os
    import torch
    import torchvision
    from omegaconf import OmegaConf
    from pytorch_lightning import seed_everything
    from safetensors.torch import load_file
    from CameraControl.data.single_image_for_inference import SingleImageForInference
    from utils.utils import instantiate_from_config
    env=dict(torch=torch,Tensor=torch.Tensor,torchvision=torchvision,os=os,np=np,json=json,uuid4=uuid4,
             OmegaConf=OmegaConf,seed_everything=seed_everything,load_file=load_file,
             SingleImageForInference=SingleImageForInference,instantiate_from_config=instantiate_from_config)
    for name, symbols in (("CameraControl/data/utils.py",{"camera_pose_lerp","relative_pose"}),
                          ("demo/cami2v_test.py",{"default","bezier_curve","camera_pose_lerp_bezier","Image2Video"})):
        tree=ast.parse((repo/name).read_text(encoding="utf-8"))
        tree.body=[node for node in tree.body if getattr(node,"name",None) in symbols]
        if {node.name for node in tree.body}!=symbols:
            raise ValueError("Missing pinned official definition")
        exec(compile(tree,str(repo/name),"exec"),env)
    return env["Image2Video"],"pinned_official_definitions_without_open3d_export"


def capture_batch(out, batch, kwargs):
    def arr(k):
        return batch[k].detach().cpu().numpy()
    rgb=arr("video")[0,:,0].transpose(1,2,0)
    rt=arr("RT")[0]
    real.save(out/"conditioned.npz",RT=rt,c2w=np.linalg.inv(rt),K=arr("camera_intrinsics")[0],
              first_image_normalized=rgb, fps=arr("fps"), frame_stride=arr("frame_stride"))
    write_json(out/"conditioning.json", dict(caption=batch["caption"],cond_frame=batch["cond_frame_index"].tolist(),
        sampler={k:v for k,v in kwargs.items() if isinstance(v,(float,str,int,bool)) and k!="result_dir"}))


def input_audit(args,group,scene,source):
    import torch
    ref,K=scene["images"][0],scene["K"][0]
    sys.path.insert(0,str(args.repo))
    try:
        from CameraControl.data.single_image_for_inference import SingleImageForInference
        processor=SingleImageForInference(video_length=16,resolution=(256,256),
                     spatial_transform_type="resize_center_crop",device="cpu")
        env=dict(torch=torch,Tensor=torch.Tensor)
        path=args.repo/"CameraControl/data/utils.py"
        tree=ast.parse(path.read_text(encoding="utf-8"))
        tree.body=[n for n in tree.body if getattr(n,"name",None)=="camera_pose_lerp"]
        exec(compile(tree,str(path),"exec"),env)
        for motion in dict.fromkeys(args.motions):
            out=group/"input-only"/motion
            out.mkdir(parents=True,exist_ok=True)
            route=trajectory(motion)
            if args.entry=="official":
                rt=torch.from_numpy(route)
                interpolated=env["camera_pose_lerp"](rt.inverse(),16).inverse()
                batch=processor.get_batch_input(ref,cami.PROMPT+SUFFIX,interpolated[:,:3],frame_stride=1)
                batch["cond_frame_index"]=torch.zeros(1,dtype=torch.long)
            else:
                batch=cami._batch(torch,ref,K,route,torch.device("cpu"))
                if args.entry=="adapter-caption":
                    batch["caption"]=[cami.PROMPT+SUFFIX]
            capture_batch(out,batch,cami.PARAMS)
            saved=load_npz(out/"conditioned.npz")
            metrics=dict(stage="CPU preprocessor only",entry=args.entry,reference=args.reference,
                reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),input_source=source,
                condition_sha256=sha(out/"conditioned.npz"),upstream_sources=PINNED,
                physical_K=K.tolist(),conditioned_K=saved["K"][0].tolist(),
                max_w2c_error=float(np.max(abs(saved["RT"]-route))),
                endpoint_x_m=float(saved["c2w"][-1,0,3]),
                normalization_max_abs=float(np.max(abs(saved["first_image_normalized"]-(ref.astype("float32")/127.5-1)))))
            write_json(out/"metrics.json",metrics)
            print(motion,metrics["endpoint_x_m"],metrics["conditioned_K"][0],flush=True)
    finally:
        sys.path.remove(str(args.repo))


def save_pngs(out, frames):
    folder=out/"frames"
    folder.mkdir()
    for i,im in enumerate(frames):
        Image.fromarray(im).save(folder/f"{i:03d}.png")
    return hashlib.sha256(frames.tobytes()).hexdigest()


@contextmanager
def official_runtime(repo, weights, out):
    import torch
    sys.path.insert(0,str(repo))
    try:
        cls,loader=official_class(repo)
        # Absolute paths prevent yaml/metadata use from changing the working directory.
        native=cls(result_dir=str(out),model_meta_path=str(out/"models.json"),
                   camera_pose_meta_path=str(out/"poses.json"),return_camera_trace=False,
                   device="cuda:0",video_length=16)
        model,processor=native.load_model(str(repo/cami.CONFIG),str(weights),256,256)
        native.models["CamI2V"]=model
        native.single_image_processors["CamI2V"]=processor
        yield native,model,loader
    finally:
        sys.path.remove(str(repo))
        torch.cuda.empty_cache()


def official_clip(native,model,loader,ref,poses,seed,out):
    import torch
    trace=out/"camera.txt"
    # The first seven fields are conventional RealEstate camera trace metadata.
    # get_image reads the 12 following entries as absolute world-to-camera.
    prefix=np.zeros((16,7)); prefix[:,0]=np.arange(16)
    np.savetxt(trace,np.column_stack((prefix,poses[:,:3].reshape(16,12))),fmt="%.12g")
    native.result_dir=str(out)
    native.camera_pose_meta_path=str(out/"poses.json")
    write_json(out/"poses.json",{"requested":str(trace)})
    generate=model.log_images
    result={}
    def intercept(batch,**kwargs):
        capture_batch(out,batch,kwargs)
        return generate(batch,**kwargs)
    def save_raw(video,path):
        array=((video[0].permute(1,2,3,0).float()+1)*127.5).round().to(torch.uint8).numpy()
        result["frames_sha256"]=save_pngs(out,array)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with patch.object(model,"log_images",side_effect=intercept),patch.object(native,"save_video",side_effect=save_raw):
        native.get_image(model_name="CamI2V",ref_img=ref,caption=cami.PROMPT,negative_prompt="",
                         camera_pose_type="requested",seed=seed,steps=25,eta=1.,frame_stride=1,
                         trace_scale_factor=1.,cfg_scale=7.5,camera_cfg=1.,cond_frame_index=0)
    torch.cuda.synchronize()
    if "frames_sha256" not in result:
        raise RuntimeError("Native model failed to return raw frames")
    write_json(out/"generation.json",dict(status="complete",**result,frontend=loader,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.perf_counter()-start,
        output="same raw sample, rounded uint8 PNG before video encoding",conditioned_sha256=sha(out/"conditioned.npz")))


def adapter_clip(entry,args,ref,K,poses,out):
    sampler=cami._sample
    def capture(torch,model,batch,scale,result):
        capture_batch(out,batch,dict(cami.PARAMS,trace_scale_factor=scale))
        return sampler(torch,model,batch,scale,result)
    prompt=cami.PROMPT + (SUFFIX if entry=="adapter-caption" else "")
    # generate requires an empty destination, then writes its normal complete receipt.
    with patch.object(cami,"_sample",side_effect=capture),patch.object(cami,"PROMPT",prompt):
        cami.generate(ref,K,poses,repo=args.repo,checkpoint=args.checkpoint,seed=args.seed,model_scale=1.,output=out)


def summarize_clip(folder, scene, init, frames, digest, route):
    complete_pose={}
    for reader in ("chain","direct"):
        cv2.setRNGSeed(23)
        matrices,checks,tracks=camera_stream(reader,scene,init,frames,None)
        finite=np.isfinite(matrices).all((1,2))
        c=-(matrices[finite,:3,:3].transpose(0,2,1)@matrices[finite,:3,3,None])[...,0]
        real.save(folder/f"{reader}-anchors.npz",w2c=matrices,**tracks)
        j=0; rows=[]
        for i,check in enumerate(checks):
            commanded=(-route[i,:3,:3].T@route[i,:3,3])*1000
            rows.append(dict(frame=i,diagnostics=check,requested_center_mm=commanded.tolist(),
                recovered_center_mm=(c[j]*1000).tolist() if finite[i] else None))
            j+=int(finite[i])
        complete_pose[reader]=dict(frames=rows,valid=int(finite.sum()),
             max_displacement_mm=float(1000*np.linalg.norm(c,axis=1).max()) if finite.any() else None,
             median_signed_x_mm=float(1000*np.median(c[:,0])) if finite.any() else None)
    inputs=load_npz(folder/"conditioned.npz")
    R=inputs["RT"]
    if R.shape!=(16,4,4):
        raise ValueError("Unexpected number of native camera commands")
    signed_x=inputs["c2w"][:,0,3]
    return dict(readers=complete_pose,frame_digest=digest,model_input_K=inputs["K"][0].tolist(),
        physical_K=scene["K"][0].tolist(),frontend=read_json(folder/"conditioning.json"),
        applied_motion_x_m=signed_x.tolist(),max_command_discrepancy=float(np.max(np.abs(R-route))),
        image_normalization_max_abs=float(np.max(np.abs(inputs["first_image_normalized"]-
            (scene["images"][0].astype(np.float32)/127.5-1)))), n_frames=len(frames))


def compare_interfaces(args):
    root=args.out/args.reference
    rows=[]
    for motion in args.motions:
        paired={}
        for entry in ENTRIES:
            path=root/entry/f"seed{args.seed}"/motion
            if entry=="adapter-caption" and not (path/"complete.json").is_file():
                continue
            done=read_json(path/"complete.json")
            if done["metrics"]!=sha(path/"metrics.json") or done["generated"]!=sha(path/"generated.json"):
                raise ValueError("Corrupt completed interface run")
            paired[entry]=(done["identity"],read_json(path/"metrics.json"))
        official,reference=paired["official"]
        for entry,(identity,observation) in paired.items():
            if entry=="official":
                continue
            for key in ("motion","reference_sha256","seed","sha256_checkpoint","reference","input_sha256"):
                if identity[key]!=official[key]:
                    raise ValueError("Different frozen "+key)
            for reader,base in reference["readers"].items():
                other=observation["readers"][reader]
                paired_frames=[]
                for a,b in zip(base["frames"],other["frames"],strict=True):
                    if a["frame"]!=b["frame"] or a["requested_center_mm"]!=b["requested_center_mm"]:
                        raise ValueError("Incomparable frame indices or target cameras")
                    valid=a["recovered_center_mm"] is not None and b["recovered_center_mm"] is not None
                    paired_frames.append(dict(frame=a["frame"],common_valid=valid,
                        official_x_mm=a["recovered_center_mm"][0] if a["recovered_center_mm"] is not None else None,
                        other_x_mm=b["recovered_center_mm"][0] if b["recovered_center_mm"] is not None else None,
                        x_difference_mm=(b["recovered_center_mm"][0]-a["recovered_center_mm"][0]) if valid else None))
                rows.append(dict(motion=motion,entry=entry,reader=reader,n_frames=len(paired_frames),
                    common_valid=sum(x["common_valid"] for x in paired_frames),
                    official_valid=base["valid"],other_valid=other["valid"],frames=paired_frames,
                    frame_identity=(reference["frame_digest"]==observation["frame_digest"]),
                    equal_caption=(reference["frontend"]["caption"]==observation["frontend"]["caption"]),
                    official_K=reference["model_input_K"],other_K=observation["model_input_K"]))
    tag="-".join(dict.fromkeys(args.motions))
    write_json(root/f"comparison-seed{args.seed}-{tag}.json",dict(reference=args.reference,rows=rows))


def main():
    from contextlib import ExitStack
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repo",type=Path)
    p.add_argument("--checkpoint",type=Path)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument("--features",type=Path,help="Selected development scene features.npz and .json")
    inputs.add_argument("--raw-scan",type=Path,help="Selected calibrated development scan; use measured SIFT anchors")
    p.add_argument("--stage",choices=("generate","inputs","compare"),default="generate")
    p.add_argument("--entry",choices=ENTRIES)
    p.add_argument("--reference",choices=("controlled",*DEVELOPMENT_REFERENCES),required=True)
    p.add_argument("--motions",nargs="+",choices=("stationary","positive","negative"),default=["stationary","positive","negative"])
    p.add_argument("--seed",type=int,default=23)
    args=p.parse_args()
    if args.stage=="compare":
        compare_interfaces(args)
        return
    if args.entry is None:
        p.error("--entry is required for generation and input audits")
    args.assets=args.assets.resolve(strict=True)
    args.repo=(args.repo or args.assets/"external/CamI2V").resolve(strict=True)
    group=args.out.resolve()/args.reference/args.entry/f"seed{args.seed}"
    group.mkdir(parents=True,exist_ok=True)
    verify_demo(args.repo)
    scene,init,source=reference(args)
    if args.stage=="inputs":
        input_audit(args,group,scene,source)
        return
    args.checkpoint=(args.checkpoint or args.assets/"models/256_cami2v.pt").resolve(strict=True)
    metadata={}
    cami._verify(args.repo,args.checkpoint,metadata)
    ref=scene["images"][0]
    identity=dict(input_sha256=source,seed=args.seed,demo_git_blobs=PINNED,
        sha256_checkpoint=metadata["checkpoint_sha256"],commit_expected=cami.COMMIT,
        reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
        script=sha(__file__),adapter=sha(cami.__file__),pose_reader=sha(Path(__file__).with_name("replay_geometry.py")),
        entry=args.entry,reference=args.reference)
    with ExitStack() as ctx:
        native=None
        for motion in dict.fromkeys(args.motions):
            base=group/motion
            base.mkdir(exist_ok=True)
            cfg=dict(identity,motion=motion)
            if (base/"manifest.json").exists() and read_json(base/"manifest.json")!=cfg:
                raise ValueError("Changed input or source; choose a new output directory")
            write_json(base/"manifest.json",cfg)
            try:
                receipt=base/"generated.json"
                if receipt.exists():
                    saved=read_json(receipt)
                    clip=base/saved["folder"]
                else:
                    clip=base/("attempt-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
                    clip.mkdir()
                route=trajectory(motion)
                if not receipt.exists():
                    event(base,"generation_start",attempt_directory=clip.name)
                    if args.entry=="official":
                        if native is None:
                            native=ctx.enter_context(official_runtime(args.repo,args.checkpoint,group))
                        official_clip(*native,ref,route,args.seed,clip)
                    else:
                        adapter_clip(args.entry,args,ref,scene["K"][0],route,clip)
                    write_json(receipt,dict(folder=clip.name,generation_sha256=sha(clip/"generation.json"),
                        conditioned_sha256=sha(clip/"conditioned.npz"),caption_sha256=sha(clip/"conditioning.json")))
                saved=read_json(receipt)
                for name,key in (("conditioned.npz","conditioned_sha256"),("conditioning.json","caption_sha256"),
                                  ("generation.json","generation_sha256")):
                    if sha(clip/name)!=saved[key]:
                        raise ValueError("Changed saved model output or conditioned batch")
                frames,digest=pose_probe.load_frames(clip)
                metrics=summarize_clip(clip,scene,init,frames,digest,route)
                write_json(base/"metrics.json",metrics)
                write_json(base/"complete.json",dict(identity=cfg,generated=sha(receipt),metrics=sha(base/"metrics.json"),
                    anchor_files={r:sha(clip/f"{r}-anchors.npz") for r in metrics["readers"]}))
                event(base,"complete",frames=len(frames))
                print(args.reference,args.entry,motion,[(r,v["valid"],v["median_signed_x_mm"])
                      for r,v in metrics["readers"].items()],flush=True)
            except Exception as exc:
                event(base,"failed",error=repr(exc))
                raise


if __name__=="__main__":
    main()
