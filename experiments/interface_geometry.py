"""Run frozen CamI2V interface samples through the four common E1 geometry readers."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from e1 import evaluate, initialize, policy, readout
from e1.io import backproject, load_npz, read_json, sha, write_json
from . import cami_interface as frontend, pose_probe, pose_refine, real, verified_visibility
from .replay_geometry import READERS, camera_stream, event, surface_audit


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def real_surface(args,scene,init,source):
    from scipy.spatial import cKDTree
    depth_path=args.surface_depth
    if depth_path:
        record=read_json(depth_path.with_name("summary.json"))
        if depth_path.name!="spatial_median.npz" or not isinstance(source,str) or record["source"]!=source:
            raise ValueError("Spatial median source must agree with the frozen MASt3R features")
        depth=load_npz(depth_path)["depth"]
        method="archived_spatial_median_"+sha(depth_path)
    elif "mono" in scene:
        depth=initialize._surface(scene["mono"].astype(float),np.ones((256,256),int),init)[0]
        method="single_chart_frozen_DA_and_measured_anchors"
    else:
        # No extra weights or reference ground truth. Use a separate named diagnostic
        # prior if the interface calibration ran with raw three-view SIFT anchors.
        xy=init["anchor_uv"]
        if len(xy)<12:
            raise ValueError("Too few measured anchors for a raw-scan surface diagnostic")
        tree=cKDTree(xy)
        y,x=np.indices((256,256))
        dist,idx=tree.query(np.c_[x.ravel(),y.ravel()],k=12)
        w=1./(1.+dist)**2
        depth=(w.sum(1)/(w/init["anchor_xyz"][idx,2]).sum(1)).reshape(256,256)
        method="12_neighbour_inverse_depth_from_calibrated_SIFT"
    depth=depth.astype(float).copy()
    uv=init["anchor_uv"]
    u,v=np.rint(uv).astype(int).T
    depth[v,u]=init["anchor_xyz"][:,2]
    if depth.shape!=(256,256) or not (np.isfinite(depth)&(depth>0)).all():
        raise ValueError("Invalid reference depth prior")
    nearest=np.ones(depth.shape,np.uint8); nearest[v,u]=0
    distance=cv2.distanceTransform(nearest,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    # Choose one weak diagnostic patch from the central 160 pixels of the RGB input.
    # This mask measures sparse metric support; geometric visibility is assessed later.
    g=cv2.cvtColor(scene["images"][0],cv2.COLOR_RGB2GRAY).astype(float)
    cells=[]
    for y in range(48,185,16):
        for x in range(48,185,16):
            sl=np.s_[y:y+24,x:x+24]
            if np.std(g[sl])>5:
                cells.append((float(np.median(distance[sl])),y,x))
    if not cells:
        raise ValueError("No textured 24px pilot region")
    _,y,x=max(cells,key=lambda item:item[0])
    weak=np.zeros_like(depth,bool)
    weak[y:y+24,x:x+24]=(distance[y:y+24,x:x+24]>1.5)
    if not weak.any():
        raise ValueError("No non-anchor pixels in selected patch")
    # Freeze one search volume behind a near first surface along an input depth edge.
    # Label measurement of a newly exposed surface is an independent operation.
    edge=np.abs(cv2.Sobel(depth,cv2.CV_64F,1,0))+np.abs(cv2.Sobel(depth,cv2.CV_64F,0,1))
    edge[:32]=0; edge[-32:]=0; edge[:,:32]=0; edge[:,-32:]=0
    ey,ex=np.unravel_index(np.argmax(edge),edge.shape)
    znear=float(np.percentile(depth[ey-6:ey+7,ex-6:ex+7],25))
    bounds_z=np.array([1.05,1.38])*znear
    corners=np.array([[ex-12,ey-12],[ex+12,ey-12],[ex-12,ey+12],[ex+12,ey+12]])
    box=np.vstack([backproject(corners,np.full(4,z),scene["K"][0]) for z in bounds_z])
    box=np.stack((box.min(0),box.max(0)))
    scene.update(weak=weak,hidden_box=box,labels=np.ones((256,256),np.int32))
    init["depth"]=depth
    return dict(initialization=method,weak_pixels=int(weak.sum()),weak_window=[x,y,24,24],
                edge_xy=[int(ex),int(ey)],box_m=box.tolist(),depth_sha256=digest(depth),
                mask_sha256=digest(weak),purpose="single input-only diagnostic region")


def cached_matches(args,ref,frames,uv,identity,model_state):
    # Publish each complete frame in one atomic .npz; incomplete or parallel writers
    # cannot leave a correspondence file paired with a different hash sidecar.
    folder=args.out/"descriptor-cache"/identity
    folder.mkdir(parents=True,exist_ok=True)
    collected=[]
    for j,im in enumerate(frames):
        file=folder/f"{j:03d}.npz"
        if not file.exists():
            import torch
            if not model_state:
                repo=args.mast_repo or args.assets/"external/mast3r"
                weights=args.mast_weights or args.assets/"models/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
                if sha(weights)!="e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2":
                    raise ValueError("MASt3R weight fingerprint mismatch")
                sys.path.insert(0,str(repo.resolve(strict=True)))
                from mast3r.model import AsymmetricMASt3R
                model_state.append(AsymmetricMASt3R.from_pretrained(str(weights)).to("cuda").eval())
            with torch.no_grad():
                q=pose_probe.matches(ref,im,uv,model_state[0])
            with NamedTemporaryFile(mode="wb",dir=folder,delete=False) as opened:
                tmp=Path(opened.name)
                np.savez_compressed(opened,xy=q,sha=np.array(digest(q)),key=np.array(identity))
            os.replace(tmp,file)
        item=load_npz(file); q=item["xy"]
        if q.shape!=uv.shape or str(item["sha"])!=digest(q) or str(item["key"])!=identity:
            raise ValueError("Corrupt learned correspondence cache")
        collected.append(q)
    return np.stack(collected)


def direction(estimated, expected):
    good=np.isfinite(estimated).all((1,2))
    def center(rt):
        return -(rt[:,:3,:3].transpose(0,2,1) @ rt[:,:3,3,None])[...,0]*1000
    goal=center(expected)
    actual=np.full_like(goal,np.nan); actual[good]=center(estimated[good])
    requested=np.linalg.norm(goal,axis=1)
    eligible=good&(requested>=1.)
    signed=np.sum(actual[eligible]*goal[eligible],axis=1)/requested[eligible]
    return dict(valid=int(good.sum()),frames=len(good),eligible_direction=int(eligible.sum()),
       positive_projection=int((signed>0).sum()),opposite_projection=int((signed<0).sum()),
       median_signed_response_ratio=float(np.median(signed/requested[eligible])) if len(signed) else None,
       max_absolute_displacement_mm=float(np.linalg.norm(actual[good],axis=1).max()) if good.any() else None,
       rows=[dict(frame=i,expected_mm=b.tolist(),estimated_mm=a.tolist() if ok else None)
             for i,(a,b,ok) in enumerate(zip(actual,goal,good))])


def pose_for(args,reader,scene,init,frames,model_state):
    ref=scene["images"][0]
    uv=pose_probe.anchors(scene,init)[0]
    weight="e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2"
    identity=hashlib.sha256((digest(ref)+digest(frames)+digest(uv)+sha(pose_probe.__file__)+weight).encode()).hexdigest()
    learned=(cached_matches(args,ref,frames,uv,identity,model_state)
             if reader in ("learned","refined") else None)
    cv2.setRNGSeed(args.seed)
    return camera_stream(reader,scene,init,frames,learned)


def replay(args,motion,reader,scene,init,source,protocol,model_state):
    base=args.interface/args.reference/args.entry/f"seed{args.seed}"/motion
    done=read_json(base/"complete.json"); ident=done["identity"]
    if (done["metrics"]!=sha(base/"metrics.json") or done["generated"]!=sha(base/"generated.json")
            or ident["reference_sha256"]!=digest(scene["images"][0]) or ident["input_sha256"]!=source
            or ident["motion"]!=motion or ident["seed"]!=args.seed or ident["entry"]!=args.entry
            or ident["reference"]!=args.reference):
        raise ValueError("Source interface controls disagree with input or motion")
    gen=read_json(base/"generated.json"); clip=base/gen["folder"]
    for key,file in (("generation_sha256","generation.json"),("conditioned_sha256","conditioned.npz"),
                     ("caption_sha256","conditioning.json")):
        if gen[key]!=sha(clip/file):
            raise ValueError("Changed raw sample or model conditioning")
    frames,framehash=pose_probe.load_frames(clip)
    prior_pose=read_json(base/"metrics.json")
    if framehash!=prior_pose["frame_digest"]:
        raise ValueError("Prior pose and frozen pixels differ")
    output=args.out/args.reference/args.entry/f"seed{args.seed}"/motion/reader
    output.mkdir(parents=True,exist_ok=True)
    source_files=[Path(__file__),Path(verified_visibility.__file__),Path(pose_probe.__file__),
        Path(pose_refine.__file__),Path(policy.__file__),Path(readout.__file__),Path(evaluate.__file__),
        Path(__file__).with_name("replay_geometry.py"),Path(frontend.__file__)]
    freeze=dict(frames=framehash,generated=sha(base/"generated.json"),frame_count=len(frames),
      reader=reader,entry=args.entry,seed=args.seed,motion=motion,reference=args.reference,
      source=source,protocol=protocol,code={p.name:sha(p) for p in source_files},
      opencv=cv2.__version__,numpy=np.__version__,anchor_sha=digest(init["anchor_xyz"]),
      initial_depth_sha=digest(init["depth"]),surface_region_sha=digest(scene["weak"]))
    if (output/"manifest.json").is_file() and read_json(output/"manifest.json")!=freeze:
        raise ValueError("Changed inputs; choose a new run directory")
    write_json(output/"manifest.json",freeze)
    event(output,"start")
    completion=output/"geometry-complete.json"
    if completion.is_file():
        saved=read_json(completion)
        if saved["manifest"]!=sha(output/"manifest.json") or any(sha(output/k)!=v for k,v in saved["outputs"].items()):
            raise ValueError("Corrupt frozen geometry record")
        pred=load_npz(output/"prediction.npz")
        row=read_json(output/"geometry.json")
    else:
        real.save(output/"initial-and-targets.npz",depth=init["depth"],anchor_uv=init["anchor_uv"],
             anchor_xyz=init["anchor_xyz"],weak=scene["weak"],hidden_box=scene["hidden_box"],
             K=scene["K"],w2c=scene["w2c"],target_uv=policy.target_features(scene))
        poses,checks,tracks=pose_for(args,reader,scene,init,frames,model_state)
        real.save(output/"anchors.npz",**tracks)
        bg=~scene["weak"][tuple(np.rint(init["anchor_uv"]).astype(int).T[::-1])]
        read=readout.read_video(scene["images"][0],frames,scene["K"][0],init["anchor_xyz"][bg],
             init["anchor_uv"][bg],policy.target_features(scene),scene["hidden_box"],
             reference_depth=init["depth"],verified_camera=(poses,checks),trace_tracks=True)
        diag=read.pop("diagnostics"); layer={}
        pred,actions=policy.update(scene,init,read,hidden_diagnostics=layer)
        real.save(output/"tracks.npz",**read)
        real.save(output/"prediction.npz",**pred)
        write_json(output/"diagnostics.json",dict(readout=diag,surface=layer,actions=actions))
        row=dict(protocol=protocol,real_scene=(None if args.reference=="controlled" else frontend.development_scan(args.reference)),
            distinct_generated_real_scenes_in_unit=int(args.reference!="controlled"),
            reader=reader,reference=args.reference,entry=args.entry,motion=motion,framehash=framehash,
            valid=diag["valid_poses"],weak_points=len(read["weak_xyz"]),hidden_proposals=len(read["hidden_xyz"]),
            hidden_cells=len(pred["hidden_xyz"]),actions=actions,weak_seeds=diag["targets"],
            hidden_seeds=diag.get("discovery",{}).get("seeds",0),protected=surface_audit(scene,init,pred),
            direction=direction(poses,frontend.trajectory(motion)),
            triangle_rejections={k:dict(Counter(t["reason"] for t in diag["target_tracks"] if t["kind"]==k))
                                for k in ("weak","hidden")})
        if reader in ("chain","direct"):
            old=prior_pose["readers"][reader]["frames"]
            mismatch=[i for i,(r,s) in enumerate(zip(row["direction"]["rows"],old))
                if (r["estimated_mm"] is None)!=(s["recovered_center_mm"] is None)
                or (r["estimated_mm"] is not None and not np.allclose(r["estimated_mm"],s["recovered_center_mm"],
                                                                      rtol=1e-6,atol=1e-6))]
            row["first_pose_difference_from_interface"]=mismatch[0] if mismatch else None
        write_json(output/"geometry.json",row)
        outputs=["initial-and-targets.npz","anchors.npz","tracks.npz","prediction.npz","diagnostics.json","geometry.json"]
        write_json(completion,dict(manifest=sha(output/"manifest.json"),outputs={k:sha(output/k) for k in outputs}))
        event(output,"prediction_frozen")
    if args.reference=="controlled":
        scores={}
        for label,z,card in (("card",1.90,True),("empty",2.38,False)):
            world=dict(turns=0,seed=23,weak_z=z,has_card=card)
            scores[label]=evaluate.score(scene,init,pred,*evaluate.audit_targets(scene,world),.05)
        score_id="synthetic-paired"
    else:
        views,held=verified_visibility.depth_views(args,scene)
        score_id=hashlib.sha256((",".join(map(str,held))+";"+",".join(
            f"{i}={digest(d)}" for i,(_,_,d) in sorted(views.items()))).encode()).hexdigest()[:20]
        scores=verified_visibility.score(scene,init,pred,views,held)
    scores_path=output/f"scores-{score_id}.json"
    write_json(scores_path,dict(frozen_geometry=sha(completion),scores=scores))
    event(output,"scored",score_id=score_id,score_sha256=sha(scores_path))
    return dict(**row,scores=scores)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","interface","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--reference",choices=("controlled",*frontend.DEVELOPMENT_REFERENCES),required=True)
    parser.add_argument("--entry",choices=frontend.ENTRIES,required=True)
    parser.add_argument("--readers",nargs="+",choices=READERS,default=READERS)
    parser.add_argument("--motions",nargs="+",choices=("stationary","positive","negative"),
                        default=("stationary","positive","negative"))
    parser.add_argument("--seed",type=int,default=23)
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument("--raw-scan",type=Path)
    inputs.add_argument("--features",type=Path)
    parser.add_argument("--surface-depth",type=Path)
    for k in ("mast-repo","mast-weights"):
        parser.add_argument("--"+k,type=Path)
    truth=parser.add_mutually_exclusive_group()
    truth.add_argument("--reference-pfm",type=Path,help="Selected scan camera 25 PFM with verified sidecar")
    truth.add_argument("--truth",type=Path,help="Post-freeze PFM manifest with scan, cameras_sha256, views and held_out")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    scene,init,source=frontend.reference(args)
    if args.reference!="controlled":
        protocol=real_surface(args,scene,init,source)
    else:
        protocol=dict(initialization="frozen controlled observations",region="original E1 masks")
    model_state=[]
    rows=[]
    for motion in args.motions:
        for reader in args.readers:
            out=args.out/args.reference/args.entry/f"seed{args.seed}"/motion/reader
            try:
                row=replay(args,motion,reader,scene,init,source,protocol,model_state)
            except Exception as exc:
                out.mkdir(parents=True,exist_ok=True)
                event(out,"failed",error=repr(exc))
                raise
            rows.append(row)
            print(args.reference,args.entry,motion,reader,row["valid"],row["weak_points"],
                  row["hidden_proposals"],row["hidden_cells"],flush=True)
    group=args.out/args.reference/args.entry/f"seed{args.seed}"
    tag="-".join(args.motions)+"_"+"-".join(args.readers)
    # Score products stay versioned separately from frozen geometry.
    scorehash=hashlib.sha256(str([row["scores"] for row in rows]).encode()).hexdigest()[:12]
    write_json(group/f"summary-{tag}-{scorehash}.json",dict(rows=rows,clips=len(set(r["framehash"] for r in rows)),
        nominal_motion_calls=len(args.motions),distinct_real_scenes=int(args.reference!="controlled")))


if __name__=="__main__":
    main()
