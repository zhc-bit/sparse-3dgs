"""Ideal motion controls: exact correspondence, image tracking, and estimated pose."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
from pathlib import Path
import time

import cv2
import numpy as np

from e1 import controlled, evaluate, initialize, policy, readout
from e1.io import project, read_json, sha, write_json
from .real import save
from .replay_geometry import event, surface_audit


MODES = ("exact", "tracked", "estimated")
MOTIONS = ("lateral", "short", "rotation")


def motion(direction, kind):
    if kind != "rotation":
        return policy.motion(direction, .38 if kind == "lateral" else .001)
    poses = np.tile(np.eye(4), (16, 1, 1))
    # Rotate about an axis orthogonal to the selected direction; centre is fixed.
    dx,dy = policy.DIRECTIONS[direction]
    axis = np.array([-dy, dx, 0.])
    for pose,angle in zip(poses,np.linspace(0,.07,len(poses))):
        pose[:3,:3] = cv2.Rodrigues(axis*angle)[0]
    return poses


def frames_and_geometry(world, poses):
    # For a rotation reproject the centre image by its homography. Out-of-reference
    # pixels have unknown depth and cannot supply exact correspondences.
    if np.allclose(poses[:,:3,:3], np.eye(3)):
        return [controlled.render(world,-pose[:3,3]) for pose in poses]
    K=controlled.K
    rgb, depth, ids=controlled.render(world,[0,0])
    px=np.stack([controlled.X,controlled.Y,np.ones_like(depth)],axis=-1)
    rays=px @ np.linalg.inv(K).T
    frames=[]
    for pose in poses:
        world_ray=rays @ pose[:3,:3]
        homogeneous=world_ray @ K.T
        xy=(homogeneous[...,:2]/homogeneous[...,2:]).astype(np.float32)
        image=cv2.remap(rgb,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        mapped_depth=cv2.remap(depth,xy,None,cv2.INTER_NEAREST) / world_ray[...,2]
        labels=cv2.remap(ids,xy,None,cv2.INTER_NEAREST)
        frames.append((image,mapped_depth,labels))
    return frames


def exact_tracker(poses, layers, K):
    inv_K=np.linalg.inv(K)
    def track(gray, seed, points):
        uv=np.asarray(points)
        stacked=np.full((len(poses),len(uv),2),np.nan)
        if not len(uv):
            return stacked
        # controlled scenes contain frontoparallel planes in the reference frame.
        # Lift a subpixel ray using the seed layer's exact world-z.
        nearest=np.rint(uv).astype(int)
        u,v=nearest.T
        depth=layers[seed][1][v,u]
        labels=layers[seed][2][v,u]
        rot,trans=poses[seed,:3,:3],poses[seed,:3,3]
        center=-rot.T @ trans
        nearest_ray=np.c_[nearest,np.ones(len(uv))] @ inv_K.T @ rot
        z_world=center[2]+depth*nearest_ray[:,2]
        ray=np.c_[uv,np.ones(len(uv))] @ inv_K.T @ rot
        xyz=center+ray*((z_world-center[2])/ray[:,2])[:,None]
        for j,pose in enumerate(poses):
            q,z=project(xyz,K,pose)
            inside=readout._inside(q,gray[j].shape) & (z>0) & (labels>0)
            ids=np.flatnonzero(inside)
            x,y=np.rint(q[ids]).astype(int).T
            # At occlusion boundaries the analytic material label, not texture
            # similarity or depth prediction, decides visibility.
            keep=ids[layers[j][2][y,x]==labels[ids]]
            stacked[j,keep]=q[keep]
        return stacked
    return track


def run_unit(job):
    root,turn,card,kind,seed=job
    cv2.setNumThreads(1)
    folder=root / f"turn{turn}-{'card' if card else 'empty'}-{kind}"
    folder.mkdir(parents=True,exist_ok=True)
    codefiles=[Path(__file__),Path(readout.__file__),Path(policy.__file__),Path(controlled.__file__),
               Path(initialize.__file__),Path(evaluate.__file__),Path(__file__).with_name("replay_geometry.py")]
    manifest=dict(turn=turn,card=card,motion=kind,seed=seed,cv2=cv2.__version__,numpy=np.__version__,
                  source={p.name:sha(p) for p in codefiles})
    receipt=folder/"complete.json"
    if receipt.exists():
        rec=read_json(receipt)
        if rec["manifest"]!=manifest or any(sha(folder/p)!=h for p,h in rec["products"].items()):
            raise ValueError("Control receipt mismatches inputs or outputs")
        return read_json(folder/"metrics.json")
    if (folder/"manifest.json").is_file() and read_json(folder/"manifest.json")!=manifest:
        raise ValueError("Different version or configuration in partial control")
    write_json(folder/"manifest.json",manifest)
    event(folder,"start")
    start=time.perf_counter()
    try:
        world=dict(turns=turn,seed=seed,weak_z=1.90 if card else 2.38,has_card=card)
        scene=controlled.observations(world)
        init=initialize.initialize(**{k:scene[k] for k in ("images","K","w2c","matches","mono","labels")})
        direction=policy.plan(scene,init,.38)[0]
        K=scene["K"][0]
        poses=motion(direction,kind)
        renders=frames_and_geometry(world,poses)
        ref=controlled.render(world,[0,0])
        assert np.array_equal(ref[0],scene["images"][0])
        clip=np.stack([view[0] for view in renders])
        known_checks=[dict(reason="ok",held_p90_px=0.,provenance="known_render_camera") for _ in poses]
        analytic=exact_tracker(np.concatenate((np.eye(4)[None],poses)),[ref,*renders],K)
        u,v=np.rint(init["anchor_uv"]).astype(int).T
        bg=~scene["weak"][v,u]
        targets=policy.target_features(scene)
        args=(ref[0],clip,K,init["anchor_xyz"][bg],init["anchor_uv"][bg],targets,scene["hidden_box"])
        save(folder/"inputs.npz",images=clip,reference=ref[0],K=K,known_w2c=poses,target_uv=targets)
        result=dict(turn=turn,world="card" if card else "empty",motion=kind,chosen_direction=direction,
            reference_sha256=hashlib.sha256(ref[0].tobytes()).hexdigest(),
            frames_sha256=hashlib.sha256(clip.tobytes()).hexdigest(),modes={})
        products=["inputs.npz"]
        for mode in MODES:
            cv2.setRNGSeed(seed)
            kwargs=dict(trace_tracks=True,reference_depth=init["depth"])
            if mode!="estimated":
                kwargs.update(verified_camera=(poses,known_checks))
            if mode=="exact":
                kwargs.update(target_tracker=analytic)
            read=readout.read_video(*args,**kwargs)
            diag=read.pop("diagnostics")
            layer={}
            pred,actions=policy.update(scene,init,read,hidden_diagnostics=layer)
            save(folder/f"{mode}-prediction.npz",**pred)
            save(folder/f"{mode}-tracks.npz",**read)
            write_json(folder/f"{mode}-diagnostics.json",dict(readout=diag,surface=layer,actions=actions))
            products += [f"{mode}-prediction.npz",f"{mode}-tracks.npz",f"{mode}-diagnostics.json"]
            event(folder,"prediction_frozen",mode=mode,prediction_sha256=sha(folder/f"{mode}-prediction.npz"))
            scores=evaluate.score(scene,init,pred,*evaluate.audit_targets(scene,world),.05)
            tracks=diag["target_tracks"]
            result["modes"][mode]=dict(valid=diag["valid_poses"],pose_source="estimated" if mode=="estimated" else "known",
                anchor_reasons=dict(Counter(c["reason"] for c in diag["frame_checks"])),
                weak_seeds=len(targets),hidden_seeds=diag.get("discovery",{}).get("seeds",0),
                tri_reasons={k:dict(Counter(t["reason"] for t in tracks if t["kind"]==k)) for k in ("weak","hidden")},
                weak_points=len(read["weak_xyz"]),hidden_points=len(read["hidden_xyz"]),
                hidden_cells=len(pred["hidden_xyz"]),actions=actions,scores=scores,
                surface_reason=layer["reason"],protected=surface_audit(scene,init,pred))
        result["seconds"]=time.perf_counter()-start
        write_json(folder/"metrics.json",result)
        products.append("metrics.json")
        write_json(receipt,dict(manifest=manifest,products={p:sha(folder/p) for p in products}))
        event(folder,"complete")
        return result
    except Exception as exc:
        event(folder,"failure",error=repr(exc))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--turns",type=int,nargs="+",choices=range(4),default=list(range(4)))
    p.add_argument("--motions",nargs="+",choices=MOTIONS,default=MOTIONS)
    p.add_argument("--seed",type=int,default=23)
    args=p.parse_args()
    if args.workers<1: p.error("workers must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(args.out,turn,card,kind,args.seed) for turn,card,kind in product(
        sorted(set(args.turns)),(True,False),dict.fromkeys(args.motions))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[]
        for record in pool.map(run_unit,jobs):
            rows.append(record)
            print(record["turn"],record["world"],record["motion"],
                  [(mode,data["weak_points"],data["hidden_cells"]) for mode,data in record["modes"].items()],flush=True)
    tag="_".join(sorted(set(args.motions)))+"-"+"".join(str(i) for i in sorted(set(args.turns)))
    write_json(args.out/f"summary-{tag}.json",dict(scope="analytic fixtures",seed=args.seed,
        count=len(rows),modes=list(MODES),rows=rows))


if __name__=="__main__":
    main()
