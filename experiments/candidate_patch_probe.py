"""Audit the old seed denominator and compare dense patch evidence on real and generated views."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from e1 import policy
from e1.io import backproject,project,read_json,sha
from e1.prepare import _calibration,_roi
from . import calibrated_video_control as side,candidate_patch_match as match,candidate_track_choice as choice
from . import candidate_track_replay as old,heldout_surface_audit as depth,pose_probe,verified_visibility
from .dtu import SCANS
from .heldout_surface_truth import HELD,atomic_json
from .interface_geometry import digest


def seed_audit(a,scene,f,features):
    banks={};parents={}
    for root in a.pose_root:
        for p in sorted((root/scene).glob("*/seed*/*/*/geometry-complete.json")):
            d=p.parent;r=read_json(p);m=read_json(old.checked(d,"manifest.json",{"manifest.json":r["manifest"]}))
            if m["reference"]!=scene or m["source"]!=features:raise ValueError("Unexpected geometry source")
            snap=old.checked(d,"initial-and-targets.npz",r["outputs"])
            with np.load(snap,allow_pickle=False) as pack:
                mask=pack["weak"].astype(bool);uv=pack["target_uv"];key=(digest(mask),digest(uv))
                if key not in banks:
                    if not np.allclose(f["K"],pack["K"],atol=.005) or not np.allclose(f["w2c"],pack["w2c"],atol=1e-5):
                        raise ValueError("Original coordinate calibration differs from parent")
                    got=policy.target_features(dict(weak=mask,images=f["images"]))
                    if not np.array_equal(got,uv):
                        raise ValueError("Stored target seeds differ from re-running original selector")
                    eroded=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))
                    banks[key]=dict(weak=mask,uv=uv,record=dict(weak_pixels=int(mask.sum()),eroded_pixels=int(eroded.sum()),
                        stored_seeds=len(uv),recomputed_seeds=len(got),coordinates=uv.tolist(),weak_sha=key[0],target_sha=key[1],
                        weak_window=m["protocol"].get("weak_window")))
            parents[str(d)]=sha(p)
    if len(banks)!=1:raise ValueError(f"Expected one distinct seed bank for {scene}; found {len(banks)}")
    return next(iter(banks.values())),parents


def old_denominators(a,scene,uv):
    if not a.r20_cohort:return None
    before=set();after=set();labels=0;units=0;item_ids=[]
    for item in a.r20_registry["units"]:
        f=Path(item["path"])
        if sha(f)!=item["sha"]:raise ValueError("R20 prediction cohort changed")
        r=read_json(f);src=r["identity"]
        if src["scene"]!=scene:continue
        units+=1;item_ids.append(item["sha"])
        file=old.checked(f.parent,"choice.npz",{"choice.npz":r["choice_sha"]})
        old_uv=old.field(file,"uv");before.update(map(tuple,old_uv.tolist()))
        for path in sorted(f.parent.glob("score-*.json")):
            s=read_json(path)
            if s["freeze"]!=item["sha"]:continue
            after.update((v["x"],v["y"]) for v in s["points"]);labels+=1
            break
    expected=set(map(tuple,uv.tolist()))
    return dict(r20_units=units,r20_scored_units=labels,pretruth_unique=len(before),posttruth_unique=len(after),
        lost_before_scoring=sorted(expected-before),unexpected_before_scoring=sorted(before-expected),
        omitted_by_gt_or_missing_score=sorted(before-after),r20_freeze_id=old.ident(item_ids))


def real_views(a,scene,f):
    cfg=SimpleNamespace(reference=scene,assets=a.assets,raw_scan=None,heldout_root=a.heldout_root,
                        out=a.out,fetch_heldout=None,cameras=list(HELD))
    ims,p,kind=side.views(cfg,f)
    if kind!="held_out_rgb" or len(ims)!=4:raise ValueError("Wrong calibrated side inputs")
    return ims,p,np.zeros(4),dict(source="real",unit="known",frames=digest(ims),poses=digest(p),cameras=list(HELD))


def generated_views(a,scene,features,parent):
    for folder,h in sorted(parent.items()):
        d=Path(folder);reader=d.name
        if reader not in a.pose_readers:continue
        r=read_json(d/"geometry-complete.json");m=read_json(d/"manifest.json")
        rel=Path(scene)/m["entry"]/f"seed{m['seed']}"/m["motion"]
        dirs=[root/rel for root in a.interface if (root/rel/"complete.json").is_file()]
        hits=[x for x in dirs if sha(x/"generated.json")==m["generated"]]
        if not hits:raise ValueError("Frozen RGB missing for "+str(rel))
        base=hits[0];done=read_json(base/"complete.json")
        if done["generated"]!=m["generated"] or sha(base/"metrics.json")!=done["metrics"] or done["identity"]["input_sha256"]!=features:
            raise ValueError("Generated RGB source differs from frozen input")
        gen=read_json(base/"generated.json");clip=base/gen["folder"]
        if sha(clip/"generation.json")!=gen["generation_sha256"]:raise ValueError("Generation receipt changed")
        ims,frame_id=pose_probe.load_frames(clip)
        if frame_id!=m["frames"]:raise ValueError("Source frame stack differs")
        poses=old.field(old.checked(d,"tracks.npz",r["outputs"]),"poses")
        checks=read_json(old.checked(d,"diagnostics.json",r["outputs"]))["readout"]["frame_checks"]
        noise=np.array([c["held_p90_px"] if c["reason"]=="ok" else np.nan for c in checks])
        if len(ims)!=16 or len(poses)!=16 or not np.array_equal(np.isfinite(noise),np.isfinite(poses).all((1,2))):
            raise ValueError("Wrong pose/noise alignment")
        idx=[3,7,11,15]
        yield ims[idx],poses[idx],noise[idx],dict(source="generated",unit=(rel/reader).as_posix(),
            frames=frame_id,poses=digest(poses),parent_receipt=h,frame_indices=idx,
            four_frame_endpoints_only=reader=="chain")


def predict(a):
    plans=[];oldseed={}
    for scan in a.scans:
        scene=f"scan{scan}";f,h,orig,pairs=old.inputs(a,scene)
        bank,parents=seed_audit(a,scene,f,h)
        rec=dict(**bank["record"],r20=old_denominators(a,scene,bank["uv"]) if a.mode=="audit" else None)
        uv,layers=match.seed_bank(bank["weak"],bank["uv"])
        rec.update(dense_cohort_sizes={k:int(v.sum()) for k,v in layers.items()},unique_dense_union=len(uv))
        oldseed[scene]=rec
        atomic_json(a.out/"seed-audit"/scene/(old.ident(rec)[:16]+".json"),rec)
        print(scene,"weak pixels/eroded/seeds",rec["weak_pixels"],rec["eroded_pixels"],rec["stored_seeds"],
            "R20",rec["r20"],"dense",rec["dense_cohort_sizes"],flush=True)
        if a.mode=="audit":continue
        xy=uv.astype(int);K=f["K"];image=match.gray(f["images"][0]);candidates={}
        for tag,(z,meta) in pairs.items():
            points=z[xy[:,1],xy[:,0]]
            candidates[tag]=(points,choice.input_checks(uv,points,K,f["w2c"],f["matches"]),meta)
        stream=([real_views(a,scene,f)] if a.mode=="real" else generated_views(a,scene,h,parents))
        for rgb,poses,noise,meta in stream:
            frames=[match.gray(im) for im in rgb]
            for tag,(z,input_state,reg) in candidates.items():
                identity=dict(scene=scene,candidate=tag,candidate_identity=reg,seed_bank=old.ident(rec["coordinates"]),
                    shared_coordinates_sha=digest(uv),source_features=h,camera_file=orig["camera_archive_sha256"],
                    matcher=sha(match.__file__),driver=sha(__file__),source=meta)
                d=a.out/"predictions"/scene/tag/meta["unit"]/old.ident(identity)[:16]
                done=d/"frozen.json"
                if not done.is_file():
                    obs=match.classify(image,frames,uv,z,K[0],poses,noise,input_state)
                    old.put_npz(d/"decision.npz",dict(**obs,**layers))
                    atomic_json(done,dict(identity=identity,decision_sha=sha(d/"decision.npz")))
                row=read_json(done)
                if row["identity"]!=identity or row["decision_sha"]!=sha(d/"decision.npz"):
                    raise ValueError("Different archived patch prediction")
                plans.append(dict(path=str(done.resolve()),sha=sha(done)))
                print("FROZEN",scene,tag,meta["unit"],flush=True)
    if not plans and a.mode!="audit":raise ValueError("No eligible frozen camera sequences")
    reg=dict(mode=a.mode,requested_scans=list(a.scans),units=plans,seed_audits=oldseed)
    path=a.out/f"cohort-{a.mode}-{old.ident(reg)[:16]}.json";atomic_json(path,reg)
    return path


def truth_diagnostic(a,scene,f,uv,views):
    """Post-freeze only. Test known coordinate convention, first-surface visibility and image appearance."""
    xy=uv.astype(int);z=views[25][2][xy[:,1],xy[:,0]]
    measured=np.isfinite(z)&(z>0);safe=np.where(measured,z,1.)
    K=f["K"][0];xyz=backproject(uv,safe,K)
    cfg=SimpleNamespace(reference=scene,assets=a.assets,raw_scan=None,heldout_root=a.heldout_root,
                        out=a.out,fetch_heldout=None,cameras=list(HELD))
    images,poses,_=side.views(cfg,f)
    truth_state=np.full((len(uv),4),-1,np.int8)
    true=np.full((len(uv),4),np.nan);shifted=true.copy();roundtrip=[]
    raw=a.assets/"data"/scene/"cameras.npz";_,crop=_roi(dict(size=[1600,1200]),(1200,1600))
    reference=match.gray(f["images"][0])
    with np.load(raw,allow_pickle=False) as cams:
        ref=_calibration(dict(camera_id=25),cams)[1]
        world=(1000*xyz-ref[:3,3])@ref[:3,:3]
        for j,cid in enumerate(HELD):
            view=views[cid];cam=poses[j]
            if not np.allclose(cam,view[1],rtol=1e-6,atol=1e-5):raise ValueError("RGB/PFM view-pose mismatch")
            raw_projection=crop@cams[f"world_mat_{cid}"][:3,:4]
            h=np.c_[world,np.ones(len(world))]@raw_projection.T
            expected=h[:,:2]/h[:,2:]
            q,cz=project(xyz,K,cam);valid=measured&(cz>0)
            roundtrip.append(float(np.max(np.linalg.norm(q[valid]-expected[valid],axis=1))) if valid.any() else None)
            truth_state[measured,j]=depth.camera_evidence(xyz[measured],view)["state"]
            im=match.gray(images[j])
            true[:,j]=match.hypotheses(reference,im,uv,safe,K,cam)[1]
            shifted[:,j]=match.hypotheses(reference,im,uv,safe,K,cam,extra_shift=(12,0))[1]
    true[~measured]=np.nan;shifted[~measured]=np.nan
    return dict(measured=measured,state=truth_state,true_zncc=true,shifted_zncc=shifted,
                roundtrip_max_px_by_camera=roundtrip)


def subset_score(data,s,ref25,geo):
    pts={k:data[k][s] for k in ("uv","candidates_m","verdict","select_joint","certified_pair","joint_input_contradiction")}
    metrics,_=choice.score(pts,ref25)
    votes=data["votes"][s];gap=data["center_gap_px"][s]
    separated=gap>=2*data["eps_px"];both=np.isfinite(data["zncc"][s]).all(2)
    metrics["stages"]=dict(seeds=int(s.sum()),textured_reference=int((data["reference_std"][s]>=5).sum()),
        both_warps_in_bounds_two_views=int((np.isfinite(gap).sum(1)>=2).sum()),
        separated_two_views=int((separated.sum(1)>=2).sum()),separated_and_textured_two_views=int(((separated&both).sum(1)>=2).sum()),
        any_photo_vote=int((votes!=0).any(1).sum()),at_least_two_same_sign=int((((votes==1).sum(1)>=2)|((votes==-1).sum(1)>=2)).sum()),
        opposing_views=int(((votes==1).any(1)&(votes==-1).any(1)).sum()),net_decided=int((data["verdict"][s]!=0).sum()))
    if geo is None:return metrics
    states=geo["state"][s];true=geo["true_zncc"][s];shifted=geo["shifted_zncc"][s]
    vis=states==0;behind=states==2;paired=vis&np.isfinite(true)&np.isfinite(shifted)
    metrics["geometry_check"]=dict(raw_projection_max_px_by_camera=geo["roundtrip_max_px_by_camera"],
        known_depth_points=int(geo["measured"][s].sum()),
        true_ref_surface_visible_in_at_least_two=int((vis.sum(1)>=2).sum()),
        true_ref_surface_behind_front_in_at_least_two=int((behind.sum(1)>=2).sum()),
        first_hit_by_view={str(c):dict(Counter(depth.CATEGORIES[int(n)] if n>=0 else "no_ref_depth" for n in states[:,j])) for j,c in enumerate(HELD)},
        visible_patch_pairs=int(paired.sum()),true_zncc_median=float(np.median(true[paired])) if paired.any() else None,
        shifted12px_zncc_median=float(np.median(shifted[paired])) if paired.any() else None,
        fraction_true_higher_than_shifted=float(np.mean(true[paired]>shifted[paired])) if paired.any() else None,
        visible_strong_as_fraction_of_paired=float(np.mean(true[paired]>=.80)) if paired.any() else None,
        true_visible_two_with_separable=int(((vis&separated).sum(1)>=2).sum()),
        both_visible_separable_and_voted_twice=int(((vis&separated&(votes!=0)).sum(1)>=2).sum()))
    return metrics


def evaluate(a,paths):
    truth_cache={};diag_cache={};rows=[];seen=set()
    for path in paths:
        cohort=read_json(path)
        for item in cohort["units"]:
            receipt=Path(item["path"])
            if sha(receipt)!=item["sha"]:raise ValueError("Changed frozen patch prediction")
            if item["sha"] in seen:continue
            seen.add(item["sha"]);r=read_json(receipt);identity=r["identity"];scene=identity["scene"]
            if identity["driver"]!=sha(__file__) or identity["matcher"]!=sha(match.__file__):raise ValueError("Incompatible frozen software")
            p=old.checked(receipt.parent,"decision.npz",{"decision.npz":r["decision_sha"]})
            with np.load(p,allow_pickle=False) as pack:data={k:pack[k] for k in pack}
            if scene not in truth_cache:
                feature=a.assets/"runs/dtu_e1"/scene/"features.npz"
                if sha(feature)!=identity["source_features"]:raise ValueError("Frozen features changed")
                with np.load(feature,allow_pickle=False) as pack:f={k:pack[k] for k in ("images","K","w2c")}
                t=a.truth_root/scene/"truth.json"
                opts=SimpleNamespace(raw_scan=None,assets=a.assets,reference=scene,truth=t,reference_pfm=None)
                views,held=verified_visibility.depth_views(opts,f)
                if set(held)!=set(HELD) or 25 not in views:raise ValueError("Need all four side PFMs and reference")
                truth_cache[scene]=(views,sha(t),f)
            views,gt_hash,f=truth_cache[scene]
            source=identity["source"];dg=None
            if source["source"]=="real":
                k=scene,identity["shared_coordinates_sha"]
                if k not in diag_cache:diag_cache[k]=truth_diagnostic(a,scene,f,data["uv"],views)
                dg=diag_cache[k]
            subsets={k:subset_score(data,data[k],views[25][2]*1000,dg) for k in ("original_sparse","weak_dense","global_grid")}
            row=dict(scene=scene,fold=identity["candidate"],source=source,seed_coordinates_sha=identity["shared_coordinates_sha"],
                     truth_manifest_sha=gt_hash,freeze_sha=item["sha"],subsets=subsets)
            dst=receipt.parent/f"scores-{gt_hash[:12]}.json";atomic_json(dst,row);rows.append(row)
            s=subsets["global_grid"]
            print("SCORED",scene,row["fold"],source["unit"],"grid/valid/decided/wins/losses",s["seeds"],s["valid_gt"],s["decided"],
                s["correct_verdict"],s["incorrect_verdict"],"MAE spatial/selected",s["spatial_mae_mm"],s["selected_mae_mm"],flush=True)
    groups={};unique={}
    for r in rows:
        src=r["source"];tag="known" if src["source"]=="real" else "/".join(src["unit"].split("/")[1:])
        for subset,s in r["subsets"].items():
            k=(r["fold"],src["source"],tag,subset)
            per=groups.setdefault(k,{})
            if r["scene"] in per:raise ValueError("Duplicate source/scene/fold unit in one comparison")
            per[r["scene"]]=s
            prior=unique.setdefault(r["scene"],r["seed_coordinates_sha"])
            if prior!=r["seed_coordinates_sha"]:raise ValueError("Real and generated cohorts use different seed coordinates")
    sums=[]
    for k,per in sorted(groups.items()):
        totals={f:sum(v[f] for v in per.values()) for f in ("seeds","valid_gt","decided","correct_verdict","incorrect_verdict",
                 "effective_switches","harm_gt5mm","harm_gt20mm","switched_better","switched_worse")}
        macro={}
        for f in ("spatial_mae_mm","joint_only_mae_mm","selected_mae_mm","strict_selected_mae_mm","coverage","winner_accuracy_excluding_ties"):
            v=[r[f] for r in per.values() if r[f] is not None]
            macro[f]=float(np.mean(v)) if v else None
        sums.append(dict(configuration=k,scenes=sorted(per),all_four_scenes=len(per)==4,counts=totals,scene_equal=macro))
    dst=a.out/f"summary-{old.ident([sha(p) for p in paths])[:16]}.json"
    atomic_json(dst,dict(rows=rows,groups=sums,individual_cohorts=[str(p) for p in paths],shared_seed_digest_by_scene=unique,
        scope="Reference-visible local correspondence. Grid, weak patch, and original sparse subsets overlap. Results sharing scene/pixel are paired, not independent."))
    return dst


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("audit","real","generated","score"))
    for k in ("assets","out"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("candidate-root","r20-cohort","heldout-root","truth-root"):p.add_argument("--"+k,type=Path)
    p.add_argument("--pose-root",nargs="+",type=Path,default=[])
    p.add_argument("--interface",nargs="+",type=Path,default=[])
    p.add_argument("--pose-readers",nargs="+",choices=("direct","learned","refined","chain"),default=["direct","learned","refined"])
    p.add_argument("--cohort",nargs="+",type=Path)
    p.add_argument("--scans",nargs="+",type=int,choices=SCANS,default=SCANS)
    p.add_argument("--full-weighted",action="store_true");p.add_argument("--predict-only",action="store_true")
    a=p.parse_args();cv2.setNumThreads(1)
    if a.mode!="score" and (not a.pose_root or not (a.candidate_root or a.full_weighted)):
        p.error("Supply original parent snapshots and frozen candidates")
    if a.mode=="generated" and not a.interface:p.error("Generated replay needs interface archive root(s)")
    if a.mode!="audit" and not a.predict_only and not a.truth_root:p.error("Post-freeze scoring needs verified PFM root")
    if a.mode=="score" and not a.cohort:p.error("Supply previously frozen cohort files")
    for root in a.pose_root+a.interface+[x for x in (a.truth_root,a.candidate_root,a.heldout_root) if x]:
        if not root.is_dir() or a.out.resolve().is_relative_to(root.resolve()):p.error("Require separate existing source: "+str(root))
    a.r20_registry=read_json(a.r20_cohort) if a.r20_cohort else None
    paths=a.cohort if a.mode=="score" else [predict(a)]
    if a.mode!="audit" and not a.predict_only:print("SUMMARY",evaluate(a,paths),flush=True)


if __name__=="__main__":main()
