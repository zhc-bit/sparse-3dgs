"""Replay target matching under authenticated frozen cameras, candidates and E1 writeback."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from e1 import evaluate, policy, readout
from e1.io import load_npz, read_json, sha, write_json
from . import calibrated_video_control as control, cami_interface as frontend
from . import interface_geometry as geo, pose_probe, pose_refine, real, replay_geometry as replay
from . import stability, verified_visibility

MODES = ("chain", "direct", "learned", "refined")
WEIGHT = "e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2"


def identity(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def check_files(folder, mapping):
    if any(sha(folder/key)!=value for key,value in mapping.items()):
        raise ValueError(f"Frozen inputs or output files changed in {folder}")


def prepare(a, key):
    """Authenticate the exact clip and original chain-target geometry for this pose source."""
    if a.source=="archive":
        batch, slot, route=key
        run=a.assets/"runs"/batch/f"slot-{slot}"
        state=read_json(run/"run.json")
        scene_file=a.assets/f"cases/c{slot}/input/scene.npz"
        src=state["policies"][route]
        clip=run/src["directory"]/"clip"
        frames,digest=pose_probe.load_frames(clip)
        parent=a.pose_root/batch/a.pose_reader/f"slot{slot}-{route}"
        receipt=parent/"complete.json"
        rec=read_json(receipt); reg=rec["identity"]
        if (reg["batch"]!=batch or reg["policy"]!=route or reg["slot"]!=slot or reg["reader"]!=a.pose_reader
                or reg["frames_sha256"]!=digest or reg["input_sha256"]!=sha(scene_file)
                or reg["initial_sha256"]!=sha(run/"initial.npz") or reg["run_sha256"]!=sha(run/"run.json")):
            raise ValueError("Archived RGB, run and pose identities differ")
        scene,init=load_npz(scene_file),load_npz(run/"initial.npz")
        check_files(parent,rec["outputs"])
        checks=read_json(parent/"readout.json")["frame_checks"]
        segments=("archive",batch,f"slot{slot}-{route}",a.pose_reader)
    else:
        scene,init,source=frontend.reference(a)
        protocol=geo.real_surface(a,scene,init,source) if a.reference!="controlled" else None
        if a.source=="interface":
            motion=key
            seg=(a.reference,a.entry,f"seed{a.seed}",motion)
            point=a.interface.joinpath(*seg)
            finished=read_json(point/"complete.json")
            generation=read_json(point/"generated.json")
            if finished["generated"]!=sha(point/"generated.json") or finished["metrics"]!=sha(point/"metrics.json"):
                raise ValueError("Source interface unit has changed")
            frames,digest=pose_probe.load_frames(point/generation["folder"])
            if (finished["identity"]["reference_sha256"]!=geo.digest(scene["images"][0])
                    or finished["identity"]["input_sha256"]!=source or digest!=read_json(point/"metrics.json")["frame_digest"]):
                raise ValueError("Source video refers to different images")
            parent=a.pose_root.joinpath(*seg,a.pose_reader)
            receipt=parent/"geometry-complete.json"
            rec=read_json(receipt)
            if rec["manifest"]!=sha(parent/"manifest.json"):
                raise ValueError("Frozen geometry manifest hash mismatch")
            reg=read_json(parent/"manifest.json")
            if (reg["reader"]!=a.pose_reader or reg["frames"]!=digest or reg["source"]!=source
                    or reg["generated"]!=sha(point/"generated.json") or reg["motion"]!=motion
                    or reg["reference"]!=a.reference or reg["entry"]!=a.entry or reg["seed"]!=a.seed):
                raise ValueError("Frozen cameras refer to different generated samples")
            check_files(parent,rec["outputs"])
            snap=load_npz(parent/"initial-and-targets.npz")
            now=dict(K=scene["K"],w2c=scene["w2c"],depth=init["depth"],anchor_uv=init["anchor_uv"],
                     anchor_xyz=init["anchor_xyz"],weak=scene["weak"],hidden_box=scene["hidden_box"],
                     target_uv=policy.target_features(scene))
            issue=replay.compare_arrays(now,snap)
            if issue:
                raise ValueError("Initial geometry or target seeds differ: "+issue)
            checks=read_json(parent/"diagnostics.json")["readout"]["frame_checks"]
            segments=("interface",*seg,a.pose_reader)
        else:
            frames,known,source_type=control.views(a,scene)
            stamp=a.reference+"-"+"-".join(map(str,a.cameras))
            base=a.pose_root/"calibrated"/stamp
            reg=read_json(base/"manifest.json")
            parent=base/a.pose_reader;receipt=parent/"frozen.json";rec=read_json(receipt)
            if (reg["camera_ids"]!=a.cameras or reg["source"]!=source or reg["frames"]!=geo.digest(frames)
                    or reg["poses"]!=geo.digest(known) or reg["protocol"]!=protocol
                    or reg["source_type"]!=source_type or rec["manifest"]!=sha(base/"manifest.json")):
                raise ValueError("Side images or calibration differ from frozen control")
            check_files(parent,rec["outputs"])
            if read_json(parent/"geometry.json")["reader"]!=a.pose_reader:
                raise ValueError("Wrong source of poses")
            checks=read_json(parent/"diagnostics.json")["read"]["frame_checks"]
            segments=("calibrated",stamp,a.pose_reader)
    poses=load_npz(parent/"tracks.npz")["poses"]
    if a.source=="calibrated" and a.pose_reader=="known" and not np.array_equal(poses,known):
        raise ValueError("Expected the original calibrated poses")
    return SimpleNamespace(scene=scene,init=init,frames=frames,poses=poses,checks=checks,parent=parent,
            receipt=receipt,out=a.out.joinpath(*segments),key=key,unit="/".join(segments))


class TargetTracker:
    """All points have the same seed; independently pair that RGB frame with every other frame."""
    def __init__(self, mode, rgb, config, model, folder):
        self.mode=mode
        self.rgb=rgb
        self.frame_hash=geo.digest(np.stack(rgb))
        self.config=config
        self.model=model
        self.folder=folder
        self.calls=[]
        self.match_code=sha(pose_probe.__file__)

    def __call__(self, gray, seed, uv):
        uv=np.asarray(uv)
        if len(gray)!=len(self.rgb) or not 0<=seed<len(gray):
            raise ValueError("Unexpected frame sequence for target matching")
        if self.mode=="chain":
            xy=readout._tracks(gray,seed,uv)
        else:
            xy=np.full((len(gray),len(uv),2),np.nan)
            keep=readout._inside(uv,gray[seed].shape)
            p=uv[keep]
            xy[seed,keep]=p
            ids=[j for j in range(len(gray)) if j!=seed]
            if len(p) and self.mode=="direct":
                for j in ids:
                    xy[j,keep]=readout._tracks([gray[seed],gray[j]],0,p)[1]
            elif len(p):
                # Offline cache pins ordered RGB frame bytes, seed pixels, matcher code and weight.
                cache_key=identity(dict(pixels=self.frame_hash,seed=int(seed),uv=geo.digest(p),
                                        matcher=self.match_code,cache=sha(geo.__file__),weight=WEIGHT))
                pairs=geo.cached_matches(self.config,self.rgb[seed],[self.rgb[j] for j in ids],
                                         p,cache_key,self.model)
                for j,q in zip(ids,pairs):
                    xy[j,keep]=pose_refine.refine(self.rgb[seed],self.rgb[j],p,q) if self.mode=="refined" else q
        number=len(self.calls)
        file=self.folder/f"target-observations-{number:02d}.npz"
        real.save(file,seed_uv=uv,xy=xy,seed=np.array(seed))
        self.calls.append(dict(seed=int(seed),kind="weak" if seed==0 else "hidden",
                points=len(uv),seed_uv_sha256=geo.digest(uv),file=file.name,
                finite_per_frame=np.isfinite(xy).all(2).sum(1).tolist()))
        return xy


def predict(a,unit,mode,models):
    scene,init=unit.scene,unit.init
    folder=unit.out/mode;folder.mkdir(parents=True,exist_ok=True)
    target=policy.target_features(scene)
    fixed=dict(unit=unit.unit,pose_reader=a.pose_reader,source_receipt=sha(unit.receipt),
               ref_rgb=geo.digest(scene["images"][0]),frames=geo.digest(unit.frames),
               poses=geo.digest(unit.poses),pose_checks=identity(unit.checks),depth=geo.digest(init["depth"]),
               weak=geo.digest(scene["weak"]),hidden=geo.digest(scene["hidden_box"]),target=geo.digest(target),
               libraries={Path(p).name:sha(p) for p in (__file__,readout.__file__,policy.__file__,geo.__file__,
                          replay.__file__,pose_probe.__file__,pose_refine.__file__)},
               numpy=np.__version__,cv2=cv2.__version__,weight=WEIGHT)
    manifest=dict(**fixed,target_reader=mode)
    if (folder/"manifest.json").exists() and read_json(folder/"manifest.json")!=manifest:
        raise ValueError("Different frozen inputs or candidate protocol")
    write_json(folder/"manifest.json",manifest)
    done=folder/"geometry-complete.json"
    if done.exists():
        r=read_json(done)
        if r["manifest"]!=sha(folder/"manifest.json"):
            raise ValueError("Unexpected completed target protocol")
        check_files(folder,r["outputs"])
        return read_json(folder/"geometry.json")
    replay.event(folder,"start",target_reader=mode,pose_reader=a.pose_reader)
    model_cfg=SimpleNamespace(assets=a.assets,out=a.cache or a.out/"target-cache",
                              mast_repo=a.mast_repo,mast_weights=a.mast_weights)
    tracker=TargetTracker(mode,[scene["images"][0],*unit.frames],model_cfg,models,folder)
    u,v=np.rint(init["anchor_uv"]).astype(int).T
    bg=~scene["weak"][v,u]
    read=readout.read_video(scene["images"][0],unit.frames,scene["K"][0],init["anchor_xyz"][bg],
        init["anchor_uv"][bg],target,scene["hidden_box"],reference_depth=init["depth"],
        verified_camera=(unit.poses,unit.checks),trace_tracks=True,target_tracker=tracker)
    diagnostic=read.pop("diagnostics")
    layer={}
    pred,actions=policy.update(scene,init,read,hidden_diagnostics=layer)
    seeds=[{k:c[k] for k in ("seed","kind","points","seed_uv_sha256")} for c in tracker.calls]
    if mode=="chain":
        issues=dict(tracks=replay.compare_arrays(read,load_npz(unit.parent/"tracks.npz")),
                    prediction=replay.compare_arrays(pred,load_npz(unit.parent/"prediction.npz")))
        if any(issues.values()):
            write_json(folder/"chain-mismatch.json",issues)
            raise ValueError("Chain-target replay failed to reproduce the frozen original: "+str(issues))
    else:
        original=read_json(unit.out/"chain"/"geometry.json")
        if original["fixed"]!=identity(fixed) or original["seed_sets"]!=seeds:
            raise ValueError("A target reader changed the frozen pose stream or target seed library")
    if not np.array_equal(read["poses"],unit.poses,equal_nan=True):
        raise ValueError("Target matcher changed camera poses")
    denom={k:dict(Counter(t["reason"] for t in diagnostic["target_tracks"] if t["kind"]==k))
           for k in ("weak","hidden")}
    row=dict(unit=unit.unit,reader=a.pose_reader,target_reader=mode,fixed=identity(fixed),
        valid_poses=diagnostic["valid_poses"],frame_positions=len(unit.frames),
        weak_seed_candidates=len(target),weak_triangulated=len(read["weak_xyz"]),
        hidden_seed_candidates=diagnostic.get("discovery",{}).get("seeds",0),
        hidden_proposals=len(read["hidden_xyz"]),hidden_cells=len(pred["hidden_xyz"]),
        seed_sets=seeds,triangulation_reasons=denom,protected=replay.surface_audit(scene,init,pred),
        actions=actions)
    write_json(folder/"target-calls.json",tracker.calls)
    write_json(folder/"diagnostics.json",dict(readout=diagnostic,surface=layer,actions=actions))
    real.save(folder/"tracks.npz",**read)
    real.save(folder/"prediction.npz",**pred)
    write_json(folder/"geometry.json",row)
    files=["geometry.json","diagnostics.json","tracks.npz","prediction.npz","target-calls.json",
           *(c["file"] for c in tracker.calls)]
    write_json(done,dict(manifest=sha(folder/"manifest.json"),outputs={k:sha(folder/k) for k in files}))
    replay.event(folder,"prediction_frozen",hash=sha(done))
    return row


def score(a,unit,mode):
    folder=unit.out/mode
    done=folder/"geometry-complete.json"
    rec=read_json(done)
    if rec["manifest"]!=sha(folder/"manifest.json") or read_json(folder/"manifest.json")["source_receipt"]!=sha(unit.receipt):
        raise ValueError("Posthoc score refers to a different frozen geometry")
    check_files(folder,rec["outputs"])
    pred=load_npz(folder/"prediction.npz")
    if a.source=="archive":
        slot=unit.key[1]
        scores=replay.audit_worlds(a.assets,slot,unit.scene,unit.init,pred,sha(a.assets/f"cases/c{slot}/input/scene.npz"))
        truth_id=dict(scope="opposite-labels",worlds=[sha(a.assets/f"cases/{prefix}{slot}/audit/world.json")
                                                       for prefix in ("c","alt")])
    elif a.reference=="controlled":
        scores={}
        for lab,z,card in (("card",1.90,True),("empty",2.38,False)):
            world=dict(turns=0,seed=23,weak_z=z,has_card=card)
            scores[lab]=evaluate.score(unit.scene,unit.init,pred,*evaluate.audit_targets(unit.scene,world),.05)
        truth_id=dict(scope="controlled-opposite-labels",seed=23)
    else:
        views,held=verified_visibility.depth_views(a,unit.scene)
        truth_id=dict(views={str(i):geo.digest(depth) for i,(_,_,depth) in sorted(views.items())},held=held)
        scores=verified_visibility.score(unit.scene,unit.init,pred,views,held)
    truth_id.update(evaluator=sha(evaluate.__file__),visibility=sha(verified_visibility.__file__))
    score_file=folder/f"scores-{identity(truth_id)[:16]}.json"
    result=dict(frozen_geometry=sha(done),scores=scores,truth=truth_id)
    write_json(score_file,result)
    replay.event(folder,"scored",file=score_file.name,sha256=sha(score_file))
    return score_file.name


def keys(a):
    if a.source=="archive":
        if a.pose_reader not in MODES:
            raise ValueError("An archived generated clip needs an estimated pose source")
        return [(b,s,p) for b in a.batches for s in a.slots for p in a.policies]
    if a.source=="interface":
        if a.pose_reader not in MODES or not a.interface:
            raise ValueError("Generated samples require an estimated pose source and --interface")
        return a.motions
    if a.reference not in frontend.DEVELOPMENT_REFERENCES or set(a.cameras)!={23,24,26,27} or len(a.cameras)!=4:
        raise ValueError("Calibrated positive controls use four held-out RGB views of a development scene")
    return [a.reference]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",choices=("archive","interface","calibrated"))
    for k in ("assets","pose-root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--cache",type=Path,help="Shared offline per-template/frame correspondence cache")
    p.add_argument("--stage",choices=("predict","score","both"),default="both")
    p.add_argument("--pose-reader",required=True,choices=("known",*MODES))
    p.add_argument("--targets",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--reference",choices=("controlled",*frontend.DEVELOPMENT_REFERENCES),default="controlled")
    p.add_argument("--interface",type=Path)
    p.add_argument("--entry",choices=frontend.ENTRIES,default="official")
    p.add_argument("--motions",nargs="+",choices=("stationary","positive","negative"),default=["stationary","positive","negative"])
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--cameras",type=int,nargs="+",default=[23,24,26,27])
    p.add_argument("--heldout-root",type=Path)
    p.add_argument("--batches",nargs="+",choices=replay.BATCH_NAMES,default=replay.BATCH_NAMES[:3])
    p.add_argument("--slots",nargs="+",type=int,choices=range(4),default=list(range(4)))
    p.add_argument("--policies",nargs="+",choices=("fixed","active"),default=["fixed","active"])
    f=p.add_mutually_exclusive_group()
    f.add_argument("--raw-scan",type=Path);f.add_argument("--features",type=Path)
    for k in ("surface-depth","mast-repo","mast-weights"):
        p.add_argument("--"+k,type=Path)
    truth=p.add_mutually_exclusive_group()
    truth.add_argument("--truth",type=Path);truth.add_argument("--reference-pfm",type=Path)
    a=p.parse_args()
    a.fetch_heldout=None
    if a.source=="calibrated" and not a.heldout_root:
        a.heldout_root=a.pose_root/"heldout-inputs"
    modes=list(dict.fromkeys(("chain",*a.targets)))
    models=[]
    cv2.setNumThreads(1)
    for key in keys(a):
        unit=prepare(a,key)
        with stability.writer(unit.out):
            try:
                if a.stage!="score":
                    for mode in modes:
                        row=predict(a,unit,mode,models)
                        print(unit.unit,mode,"poses",row["valid_poses"],"weak",row["weak_triangulated"],
                              "proposals",row["hidden_proposals"],"cells",row["hidden_cells"],flush=True)
                if a.stage!="predict":
                    for mode in modes:
                        score(a,unit,mode)
                # Rebuild from all previously completed readers in this unit, including partial runs.
                summary={}
                for mode in MODES:
                    folder=unit.out/mode
                    receipt=folder/"geometry-complete.json"
                    if receipt.is_file():
                        rec=read_json(receipt)
                        if rec["outputs"]["geometry.json"]!=sha(folder/"geometry.json"):
                            raise ValueError("Completed row changed")
                        summary[mode]=dict(geometry=read_json(folder/"geometry.json"),receipt_sha=sha(receipt),
                                           scores=[f.name for f in sorted(folder.glob("scores-*.json"))])
                write_json(unit.out/"paired-summary.json",dict(unit=unit.unit,source_receipt=sha(unit.receipt),
                           expected=list(MODES),completed=list(summary),rows=summary))
            except Exception as exc:
                replay.event(unit.out,"failed",error=repr(exc))
                raise


if __name__=="__main__":
    main()

