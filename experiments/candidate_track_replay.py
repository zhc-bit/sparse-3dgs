"""Re-read frozen R13 weak-seed tracks against actual spatial/joint depth pairs on DTU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from e1.io import load_npz,read_json,sha
from e1.prepare import _calibration
from . import candidate_track_choice as method
from .audit import read_depth
from .dtu import SCANS,verify_truth
from .heldout_surface_truth import atomic_json
from .interface_geometry import digest
from .target_heldout_audit import original_inputs


def ident(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def checked(folder,name,hashes):
    path=folder/name
    if name!=Path(name).name or name not in hashes or sha(path)!=hashes[name]:
        raise ValueError("Frozen file differs: "+str(path))
    return path


def put_npz(path,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name);np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def field(path,key):
    with np.load(path,allow_pickle=False) as ar:
        return ar[key]


def inputs(a,scene):
    src=a.assets/"runs/dtu_e1"/scene
    features=src/"features.npz";h=sha(features);info=read_json(src/"features.json")
    if info["sha256"]!=h or int(info["scan"])!=int(scene[4:]) or info["ids"]!=[25,22,28] or info["stage"]!="complete":
        raise ValueError("Unverified source features for "+scene)
    f=load_npz(features);orig=original_inputs(a.assets,scene)
    if (not np.allclose(f["K"],orig["K"],rtol=1e-6,atol=.005) or
        not np.allclose(f["w2c"],orig["w2c"],rtol=1e-6,atol=1e-5) or digest(f["images"][0])!=orig["ref_rgb"]):
        raise ValueError("Three-view inputs differ from their original calibration")
    pairs={}
    if a.candidate_root:
        for fit in (22,28):
            d=a.candidate_root/scene/f"fit{fit}";note=read_json(d/"frozen.json");reg=note["identity"]
            if (reg["scan"]!=int(scene[4:]) or reg["train"]!=fit or reg["source"]!=h
                     or reg["source_receipt"]!=sha(src/"features.json") or reg["verifier"]!=50-fit):
                raise ValueError("Candidate fold and frozen input identity differ")
            p=checked(d,"prediction.npz",{"prediction.npz":note["sha"]})
            pairs[f"fit{fit}"]=(np.stack([field(p,k) for k in ("base","prop")],-1),
                         dict(candidate_file=note["sha"],candidate_receipt=sha(d/"frozen.json"),fit_camera=fit))
    if a.full_weighted:
        folder=a.assets/"runs/weighted"/scene;meta=read_json(folder/"summary.json")
        if meta["source"]!=h or int(meta["scan"])!=int(scene[4:]):
            raise ValueError("Full candidate source differs")
        files=[folder/(n+"_median.npz") for n in ("spatial","joint")]
        pairs["three_input"]=(np.stack([field(p,"depth") for p in files],-1),
                              dict(candidate_file=[sha(p) for p in files],candidate_receipt=sha(folder/"summary.json")))
    for _,(z,_) in pairs.items():
        if z.shape!=(256,256,2) or not np.isfinite(z).all() or z.min()<=0:
            raise ValueError("Invalid frozen metric depth candidate")
    return f,h,orig,pairs


def discover(a):
    records={};libraries={};parents={}
    for s in a.scans:
        scene=f"scan{s}"
        for root in a.pose_root:
            for snap in sorted((root/scene).glob("*/seed*/*/*/initial-and-targets.npz")):
                done=snap.parent/"geometry-complete.json"
                if not done.is_file():continue
                r=read_json(done);path=checked(snap.parent,snap.name,r["outputs"]);uv=field(path,"target_uv")
                libraries[scene,digest(uv)]=uv;parents[sha(done)]=sha(path)
        for root in a.targets_root:
            pattern=(f"interface/{scene}/*/seed*/*/*/*/geometry-complete.json",f"calibrated/{scene}-*/known/*/geometry-complete.json")
            for glob in pattern:
                for done in sorted(root.glob(glob)):
                    d=done.parent;parts=d.relative_to(root).parts
                    key="/".join(parts)
                    if key in records:
                        if records[key]["receipt"]!=sha(done):raise ValueError("Conflicting duplicate "+key)
                        continue
                    r=read_json(done);files=r["outputs"]
                    m=read_json(checked(d,"manifest.json",{"manifest.json":r["manifest"]}))
                    row=read_json(checked(d,"geometry.json",files))
                    if (m["unit"]!="/".join(parts[:-1]) or row["unit"]!=m["unit"] or
                        m["target_reader"]!=parts[-1] or m["pose_reader"]!=parts[-2] or row["reader"]!=m["pose_reader"] or
                        row["target_reader"]!=m["target_reader"] or row["fixed"]!=ident({k:v for k,v in m.items() if k!="target_reader"})):
                        raise ValueError("Target identities differ at "+key)
                    if parts[0]=="calibrated" and sorted(map(int,parts[1].split("-")[1:]))!=[23,24,26,27]:
                        continue
                    calls=read_json(checked(d,"target-calls.json",files))
                    calls=[c for c in calls if c["kind"]=="weak" and c["seed"]==0]
                    if len(calls)>1 or not calls and row["valid_poses"]>=3:
                        raise ValueError("Ambiguous or unexpectedly missing original weak-seed tracks")
                    obs=None
                    if calls:
                        c=calls[0];obs=checked(d,c["file"],files);uv=field(obs,"seed_uv")
                        if (int(field(obs,"seed"))!=0 or len(uv)!=c["points"] or
                                digest(uv)!=c["seed_uv_sha256"] or digest(uv)!=m["target"]):
                            raise ValueError("Original reference weak seed set differs")
                        libraries[scene,m["target"]]=uv
                    records[key]=dict(scene=scene,d=d,mode=parts[0],m=m,row=row,files=files,obs=obs,receipt=sha(done))
    return records,libraries,parents


def predict(a):
    records,libs,parents=discover(a)
    if not records:raise ValueError("No completed generated or calibrated target readouts")
    method_sha=ident([sha(__file__),sha(method.__file__)])
    cohort=[];unavailable=[]
    for scene in sorted({r["scene"] for r in records.values()}):
        f,features,orig,pairs=inputs(a,scene);K=f["K"]
        for key,r in records.items():
            if r["scene"]!=scene:continue
            m=r["m"];d=r["d"];files=r["files"];uv=libs.get((scene,m["target"]))
            if uv is None:
                unavailable.append(dict(unit=key,reason="No authenticated copy of original seed library",target_hash=m["target"]))
                continue
            if m["ref_rgb"]!=orig["ref_rgb"] or "K" in m and m["K"]!=digest(K) or "input_w2c" in m and m["input_w2c"]!=digest(f["w2c"]):
                raise ValueError("Wrong chart in target readout")
            xy=np.rint(uv).astype(int)
            if np.any(xy<0) or np.any(xy>=256) or len(np.unique(xy,axis=0))!=len(uv):
                raise ValueError("Unexpected original weak pixel coordinates")
            poses=field(checked(d,"tracks.npz",files),"poses");nf=len(poses)
            diag=read_json(checked(d,"diagnostics.json",files))["readout"];checks=diag["frame_checks"]
            if digest(poses)!=m["poses"] or ident(checks)!=m["pose_checks"] or len(checks)!=nf or r["row"]["weak_seed_candidates"]!=len(uv):
                raise ValueError("Pose stream, frame checks, or target count differ")
            noise=np.array([c["held_p90_px"] if c["reason"]=="ok" else np.nan for c in checks])
            if not np.array_equal(np.isfinite(poses).all((1,2)),np.isfinite(noise)):
                raise ValueError("Pose acceptance and noise fields disagree")
            if r["mode"]=="calibrated":
                with np.load(a.assets/"data"/scene/"cameras.npz",allow_pickle=False) as cc:
                    raw=[]
                    for i in (25,*map(int,key.split("/")[1].split("-")[1:])):
                        e=_calibration(dict(camera_id=i),cc)[1];e[:3,3]*=.001;raw.append(e)
                    expected=np.stack(raw[1:])@np.linalg.inv(raw[0])
                if poses.shape!=expected.shape or not np.allclose(poses,expected,rtol=1e-6,atol=1e-5):
                    raise ValueError("Known-side positive control differs from original DTU calibration")
            if r["obs"] is not None:
                tracks=field(r["obs"],"xy")
                if tracks.shape!=(nf+1,len(uv),2):
                    raise ValueError("Weak observation stream shape differs")
                finite=np.isfinite(tracks[0]).all(1)
                if not np.allclose(tracks[0,finite],uv[finite],atol=1e-6):
                    raise ValueError("Observation zero is not the reference")
                tracks=tracks[1:]
            else:
                tracks=np.full((nf,len(uv),2),np.nan)
            for fold,(image,reg) in pairs.items():
                z=image[xy[:,1],xy[:,0]]
                src=dict(method=method_sha,unit=key,scene=scene,fold=fold,target_receipt=r["receipt"],source_receipt=m["source_receipt"],
                    parent_snapshot=parents.get(m["source_receipt"]),features=features,reference_rgb=m["ref_rgb"],
                    original_grid=orig["camera_archive_sha256"],target_seed=m["target"],frame_digest=m["frames"],
                    raw_observation_sha=sha(r["obs"]) if r["obs"] else None,pose_digest=m["poses"],**reg)
                folder=a.out/"decisions"/fold/key/ident(src)[:16];done=folder/"frozen.json"
                if not done.exists():
                    original=method.input_checks(uv,z,K,f["w2c"],f["matches"])
                    result=method.choose(uv,z,K[0],poses,tracks,noise,original)
                    put_npz(folder/"choice.npz",dict(uv=uv,candidates_m=z,**result))
                    atomic_json(done,dict(identity=src,choice_sha=sha(folder/"choice.npz")))
                note=read_json(done)
                if note["identity"]!=src or note["choice_sha"]!=sha(folder/"choice.npz"):
                    raise ValueError("Existing frozen choice differs")
                cohort.append(dict(path=str(done.resolve()),sha=sha(done)))
    reg=dict(units=cohort,unavailable=unavailable,requested_scans=list(a.scans),
        protocol="Four terminal quartile exposures, >=2 consistent votes and zero opposite, measured joint input conflicts veto; empty correspondence is unknown.")
    path=a.out/f"cohort-{ident(reg)[:16]}.json";atomic_json(path,reg)
    print("FROZEN",len(cohort),"unavailable",len(unavailable),path,flush=True)
    return path


def group_key(src):
    p=src["unit"].split("/")
    if p[0]=="interface":
        return (src["fold"],p[0],p[2],p[3],p[4],p[5],p[6])
    return (src["fold"],p[0],"-".join(p[1].split("-")[1:]),"known","known",p[2],p[3])


def group_report(scored,requested):
    groups={}; controls={};unique=set()
    for src,s,points in scored:
        g=group_key(src);scene=src["scene"]
        per=groups.setdefault(g,{})
        if scene in per:raise ValueError("Duplicate scene/configuration; refusing to pool repeated readers")
        per[scene]=(s,points)
        for row in points:unique.add((scene,row["x"],row["y"]))
        if g[1]=="calibrated":
            ctrl=(g[0],scene,g[-1])
            if ctrl in controls:raise ValueError("Multiple side controls for the same fold and target reader")
            controls[ctrl]=points
    mean=lambda v:float(np.mean(v)) if len(v) else None
    out=[]
    for g,per in sorted(groups.items()):
        means={}
        for k in ("spatial_mae_mm","joint_only_mae_mm","selected_mae_mm","strict_selected_mae_mm","two_candidate_oracle_mae_mm",
                  "coverage","net_benefit_mm","winner_accuracy_excluding_ties","decided_coverage_on_unequal"):
            xs=[v[k] for v,_ in per.values() if v[k] is not None]
            means[k]=mean(xs)
        shared={}
        if g[1]=="interface":
            for scene,(_,pts) in per.items():
                ctrl=controls.get((g[0],scene,g[-1]))
                if ctrl is None:continue
                index={(p["x"],p["y"]):p for p in ctrl}
                keep=[(p,index[(p["x"],p["y"])]) for p in pts if (p["x"],p["y"]) in index]
                if any(not np.allclose([p["spatial_error_mm"],p["joint_error_mm"]],[q["spatial_error_mm"],q["joint_error_mm"]])
                       for p,q in keep):raise ValueError("Paired points have different actual candidates or true depth")
                shared[scene]=dict(points=len(keep),spatial_mae_mm=mean([p["spatial_error_mm"] for p,q in keep]),
                    generated_mae_mm=mean([p["selected_error_mm"] for p,q in keep]),
                    known_real_mae_mm=mean([q["selected_error_mm"] for p,q in keep]))
        common={k:mean([v[k] for v in shared.values() if v[k] is not None]) for k in
                  ("spatial_mae_mm","generated_mae_mm","known_real_mae_mm")}
        scored_scenes=[name for name,(s,_) in per.items() if s["valid_gt"]>0]
        exposure_matched=g[1]=="calibrated" or g[-2]!="chain" and g[-1]!="chain"
        paired_primary=(g[1]=="interface" and exposure_matched and any(v["points"] for v in shared.values()))
        out.append(dict(configuration=g,per_scene={s:v for s,(v,_) in per.items()},scene_equal=means,
            four_input_readout_budget_matched=exposure_matched,primary_paired_real_vs_generated=paired_primary,
            scored_scenes=scored_scenes,all_requested_scenes=set(scored_scenes)=={f"scan{i}" for i in requested},
            matched_known_control_same_pixels=shared,matched_known_control_scene_equal=common))
    return dict(configurations=out,unique_scored_scene_pixels=len(unique),
                exposure_note="Four fixed frames score every clip. A generated chain pose or chain target tracker may depend on intermediate frames and is secondary. Frozen videos were generated jointly at 16 frames.",
                interpretation="Each configuration has one result per scene. Folds, poses, routes and target readers sharing pixels are not independent replicates.")


def score_all(a,path):
    manifest=read_json(path);h=sha(path);truth={};scored=[];code=ident([sha(__file__),sha(method.__file__)])
    for item in manifest["units"]:
        frozen=Path(item["path"]);d=frozen.parent
        if sha(frozen)!=item["sha"]:raise ValueError("Frozen cohort changed")
        rec=read_json(frozen);config=rec["identity"];scene=config["scene"]
        if config["method"]!=code:
            raise ValueError("Scoring code differs from frozen predictor; use its version or create a new cohort.")
        if scene not in truth:
            if a.truth_root:
                t=a.truth_root/scene/"truth.json";reg=read_json(t)
                if reg["scan"]!=int(scene[4:]) or reg["cameras_sha256"]!=config["original_grid"]:
                    raise ValueError("PFM associated with a different scan/calibration")
                views=[v for v in reg["views"] if int(v["camera"])==25]
                if len(views)!=1:raise ValueError("Missing or duplicate reference PFM")
                v=views[0];pfm=checked(t.parent,v["pfm"],{v["pfm"]:v["sha256"]})
            else:
                pfm=a.assets/"data/audit"/(scene+"_25.pfm");verify_truth(pfm,int(scene[4:]))
            truth[scene]=(read_depth(pfm)[0],sha(pfm))
        data=load_npz(checked(d,"choice.npz",{"choice.npz":rec["choice_sha"]}))
        s,points=method.score(data,truth[scene][0]);scored.append((config,s,points))
        original=data["original_input_state"]
        theoretical=data["separation_without_target_track_px"]
        valid=theoretical[np.isfinite(theoretical)]
        diff=abs(np.diff(data["candidates_m"],axis=1).ravel())*1000
        sp=(data["votes"]==-1).sum(1);jp=(data["votes"]==1).sum(1)
        feasibility=dict(seed_count=len(data["uv"]),distinct_depths=int((data["candidates_m"][:,0]!=data["candidates_m"][:,1]).sum()),
            any_original_side_match=int((original!=0).any((1,2)).sum()),both_original_sides_matched=int((original!=0).any(2).all(1).sum()),
            both_candidates_supported_both_sides=int(data["certified_pair"].sum()),at_least_two_separable=int((data["separable_frames"]>=2).sum()),
            at_least_two_tracked=int((data["tracked_pose_frames"]>=2).sum()),choice_joint=int(data["select_joint"].sum()),
            at_least_two_separable_before_tracking=int((data["theoretically_separable_frames"]>=2).sum()),
            max_separation_px_before_tracking=float(valid.max()) if len(valid) else None,
            median_separation_px_before_tracking=float(np.median(valid)) if len(valid) else None,
            median_absolute_candidate_difference_mm=float(np.median(diff)) if len(diff) else None,
            max_absolute_candidate_difference_mm=float(diff.max()) if len(diff) else None,
            single_witness_only=int(((sp+jp)==1).sum()),opposing_witnesses=int(((sp>0)&(jp>0)).sum()),
            side_camera_ids=[22,28],state_codes={"0":"unmeasured","1":"all measured reprojections within 1.5 px","-1":"conflicting measured reprojection"})
        s["feasibility"]=feasibility
        stamp=ident([item["sha"],truth[scene][1],sha(method.__file__)])[:16]
        atomic_json(d/f"score-{stamp}.json",dict(source=config,cohort_sha=h,freeze=item["sha"],ref25_pfm_sha=truth[scene][1],
             metrics=s,points=points,exposure_ids=data["exposure_ids"].tolist()))
        print(config["unit"],config["fold"],"seeds/valid/switch",s["seeds"],s["valid_gt"],s["effective_switches"],
              "better/worse/abstain",s["switched_better"],s["switched_worse"],s["video_abstained"],
              "MAE spatial/selected",s["spatial_mae_mm"],s["selected_mae_mm"],flush=True)
    report=group_report(scored,manifest["requested_scans"])
    summary=path.parent/f"summary-{ident([h,sorted((k,v[1]) for k,v in truth.items()),sha(__file__)])[:16]}.json"
    atomic_json(summary,dict(cohort=str(path),cohort_sha=h,completed=len(scored),unavailable=manifest["unavailable"],**report))
    print("SUMMARY",summary,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--candidate-root",type=Path,help="Frozen DTU scanXX/fit22|fit28/prediction.npz root")
    p.add_argument("--full-weighted",action="store_true",help="Also evaluate the original 3-input weighted depth candidates")
    p.add_argument("--targets-root",type=Path,nargs="+",default=[])
    p.add_argument("--pose-root",type=Path,nargs="+",default=[],help="Parent snapshots for original weak seeds when a target readout had <3 poses")
    p.add_argument("--truth-root",type=Path,help="Post-freeze PFM manifest root; default uses first-round data/audit/scanXX_25.pfm")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scans",nargs="+",type=int,choices=SCANS,default=SCANS)
    p.add_argument("--stage",choices=("predict","score","both"),default="both")
    p.add_argument("--cohort",type=Path,help="Immutable cohort-*.json from --stage predict")
    a=p.parse_args()
    if a.stage!="score":
        if not a.targets_root or not (a.candidate_root or a.full_weighted):
            p.error("Prediction needs frozen targets and at least one candidate source")
        for root in a.targets_root+a.pose_root+[r for r in [a.candidate_root,a.truth_root] if r]:
            if not root.is_dir() or a.out.resolve().is_relative_to(root.resolve()):
                p.error("Expected source directory distinct from output: "+str(root))
        path=predict(a)
    else:
        if not a.cohort or a.cohort.resolve().parent!=a.out.resolve():p.error("Use a cohort from the selected output directory")
        path=a.cohort
    if a.stage!="predict":score_all(a,path)


if __name__=="__main__":
    main()
