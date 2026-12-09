"""Preregister seed repeats of one discovered condition and manipulate pixel order at fixed camera poses."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from e1.io import backproject,load_npz,read_json,sha
from . import candidate_patch_match as matcher,candidate_patch_probe as patch,heldout_surface_audit as dep
from . import candidate_track_choice as choice
from . import sequence_pose as stream,verified_visibility
from .candidate_track_replay import checked,ident,put_npz
from .dtu import SCANS
from .heldout_surface_truth import HELD,atomic_json
from .interface_geometry import digest


ORDERS={"ordered":[0,1,2,3],"static_first":[0,0,0,0],"reverse":[3,2,1,0]}
SEEDS=(23,42,71)


def grid_files(roots,scene,source):
    hits=[]
    for root in roots:
        for p in (root/"predictions"/scene/"three_input").glob("**/frozen.json"):
            reg=read_json(p);i=reg["identity"];s=i["source"]
            if s["source"]!=source:continue
            if source=="generated" and s["unit"]!=f"{scene}/official/seed23/positive/learned":continue
            if i["scene"]!=scene or i["candidate"]!="three_input" or i["matcher"]!=sha(matcher.__file__):
                raise ValueError("R23 matcher, candidates or chart differ")
            hits.append((p,sha(p),i))
    if not hits or len({r[1] for r in hits})!=1:raise ValueError(f"Expect a unique R23 {source} freeze for {scene}")
    p,h,i=hits[0];return dict(path=str(p.resolve()),sha=h,source=i)


def chart(pointer):
    p=Path(pointer["path"])
    if sha(p)!=pointer["sha"]:raise ValueError("Registered R23 freeze changed")
    note=read_json(p);d=load_npz(checked(p.parent,"decision.npz",{"decision.npz":note["decision_sha"]}))
    mask=d["global_grid"].astype(bool)
    if mask.sum()!=900:raise ValueError("Expected fixed R23 900-point grid")
    return {k:d[k][mask] for k in ("uv","candidates_m","original_input_state","verdict",
                                    "select_joint","zncc","votes","center_gap_px")}


def scene_data(a,scene,pointer):
    path=a.assets/"runs/dtu_e1"/scene/"features.npz"
    if sha(path)!=pointer["source"]["source_features"]:raise ValueError("Scene features differ from registered inputs")
    with np.load(path,allow_pickle=False) as obj:return {k:obj[k] for k in ("K","w2c","images")}


def maps(a,scene,features):
    t=a.truth_root/scene/"truth.json";cfg=SimpleNamespace(assets=a.assets,raw_scan=None,reference=scene,truth=t,reference_pfm=None)
    views,held=verified_visibility.depth_views(cfg,features)
    if set(held)!=set(HELD) or 25 not in views:raise ValueError("Four registered side depths and reference are required")
    return views,sha(t)


def true_depth(g,views):
    x,y=g["uv"].astype(int).T
    return views[25][2][y,x]*1000


def register(a):
    scenes={};positive=[];negative=[]
    for s in SCANS:
        scene=f"scan{s}";real=grid_files(a.r23_root,scene,"real");synthetic=grid_files(a.r23_root,scene,"generated")
        rc,gc=chart(real),chart(synthetic)
        for k in ("uv","candidates_m","original_input_state"):
            if not np.array_equal(rc[k],gc[k]):raise ValueError("Real and generated discovery grids differ")
        rgb,src=stream.source(a.interface,scene,23)
        if src["pixels"]!=synthetic["source"]["source"]["frames"]:raise ValueError("Discovery clip identity differs")
        f=scene_data(a,scene,synthetic);views,truth_sha=maps(a,scene,f);gt=true_depth(gc,views)
        valid=np.isfinite(gt)&(gt>0);z=gc["candidates_m"]*1000;err=abs(z-gt[:,None]);benefit=err[:,0]-err[:,1]
        def items(mask):
            return [dict(scene=scene,xy=gc["uv"][j].astype(int).tolist(),spatial_mm=z[j,0],joint_mm=z[j,1],
                    ref25_mm=float(gt[j]),joint_over_spatial_benefit_mm=float(benefit[j])) for j in np.flatnonzero(mask&valid)]
        positive+=items(gc["select_joint"]&(benefit>20))
        negative+=items(rc["select_joint"]&(benefit<0))
        scenes[scene]=dict(real=real,generated=synthetic,condition=src["condition"],discovery_sample=src,
            gt_hash=truth_sha,valid_ref25=int(valid.sum()),eligible_grid_sha=digest(valid),coordinates_sha=digest(gc["uv"]))
    if sorted(p["scene"] for p in positive)!=["scan106","scan40"] or len(negative)!=3:
        raise ValueError(f"Registered R23 result does not reproduce. Discovery improvements={positive}, real harms={negative}")
    p=a.out/"protocol.json"
    reg=dict(scenes=scenes,development_scenes=list(SCANS),seeds=list(SEEDS),entry="official",motion="positive",
        readout="learned",opencv_seed=23,primary_candidates="three_input",primary_grid="900 fixed R23 points, valid reference PFM only",
        matcher=sha(matcher.__file__),driver=sha(__file__),orders=ORDERS,generated_input_indices=[3,7,11,15],
        discovery_targets=positive,real_harm_targets=negative,
        endpoints="Seed 23 is selection. Separately report seed 42 and 71 at the two locked coordinates and all four complete matched grids; no pooling as independent scenes.")
    if p.exists():
        prev=read_json(p)
        if prev["protocol"]!=reg:raise ValueError("Different registered protocol in output directory")
    else:atomic_json(p,dict(time_utc=datetime.now(timezone.utc).isoformat(),protocol=reg,sha256=ident(reg)))
    print("REGISTERED",ident(reg),"sites",positive,"real_harms",negative,flush=True)


def protocol(a):
    rec=read_json(a.out/"protocol.json");reg=rec["protocol"]
    if (ident(reg)!=rec["sha256"] or reg["driver"]!=sha(__file__) or reg["matcher"]!=sha(matcher.__file__)
            or reg["orders"]!=ORDERS):raise ValueError("Registered protocol/software changed")
    return reg,rec["sha256"]


def frames(a,scene,seed,reg,f):
    if seed=="real":
        ims,p,noise,info=patch.real_views(a,scene,f)
        original=reg["real"]["source"]["source"]
        if info["frames"]!=original["frames"] or info["poses"]!=original["poses"]:raise ValueError("Calibrated controls differ")
        return ims,p,noise,info
    rgb,sample=stream.source(a.interface,scene,seed)
    if sample["condition"]!=reg["condition"]:raise ValueError("Changed sampling settings / input across seeds")
    if seed==23:
        d,r,m=stream.base(a.pose_root,scene)
        p=load_npz(checked(d,"tracks.npz",r["outputs"]))["poses"]
        checks=read_json(checked(d,"diagnostics.json",r["outputs"]))["readout"]["frame_checks"]
        if (sample["pixels"]!=m["frames"] or digest(p)!=reg["generated"]["source"]["source"]["poses"] or
            sha(d/"geometry-complete.json")!=reg["generated"]["source"]["source"]["parent_receipt"]):
            raise ValueError("Original learned poses differ from registered R23 geometries")
        pose_receipt=sha(d/"geometry-complete.json")
    else:
        d=stream.locate(a.new_pose_root,Path(scene)/f"seed{seed}","frozen.json")
        note=read_json(d/"frozen.json");i=note["identity"]
        if (i["sample"]!=sample or i["opencv_seed"]!=23 or i["discovery_parent"]!=reg["generated"]["source"]["source"]["parent_receipt"] or
            i["code"]!=sha(stream.__file__)):raise ValueError("Different new-seed learned pose stream")
        p=load_npz(checked(d,"poses.npz",note["outputs"]))["poses"]
        checks=read_json(checked(d,"checks.json",note["outputs"]));pose_receipt=sha(d/"frozen.json")
    noise=np.array([c["held_p90_px"] if c["reason"]=="ok" else np.nan for c in checks])
    if p.shape!=(16,4,4) or not np.array_equal(np.isfinite(noise),np.isfinite(p).all((1,2))):raise ValueError("Pose gate changed")
    ids=[3,7,11,15]
    return rgb[ids],p[ids],noise[ids],dict(sample=sample,pose_freeze=pose_receipt,frame_indices=ids)


def freeze(a,scene,seed,reg,h):
    sc=reg["scenes"][scene];ref=sc["real" if seed=="real" else "generated"];g=chart(ref);f=scene_data(a,scene,ref)
    ims,poses,noise,info=frames(a,scene,seed,sc,f)
    for name,indices in ORDERS.items():
        folder=a.out/"predictions"/scene/str(seed)/name
        record=dict(protocol=h,scene=scene,seed=seed,order=name,indices=indices,
             input_images=[digest(im) for im in ims],applied_images=[digest(ims[j]) for j in indices],
             poses=digest(poses),noise=digest(noise),geometry_control=info,discovery_grid=ref["sha"])
        done=folder/"frozen.json"
        if done.exists():
            old=read_json(done)
            if old["identity"]!=record:raise ValueError("Original freeze differs")
            checked(folder,"decision.npz",{"decision.npz":old["decision_sha"]})
            continue
        # Only the RGB frames are reordered. Neither PnP nor descriptor matching is rerun.
        data=matcher.classify(matcher.gray(f["images"][0]),[matcher.gray(ims[j]) for j in indices],
                              g["uv"],g["candidates_m"],f["K"][0],poses,noise,g["original_input_state"])
        if name=="ordered" and seed in (23,"real"):
            if any(not np.allclose(data[k],g[k],rtol=1e-6,atol=1e-6,equal_nan=True)
                   for k in ("uv","candidates_m","select_joint","votes","verdict","zncc","center_gap_px")):
                raise ValueError("Registered positive/real control failed exact R23 classification replay")
        put_npz(folder/"decision.npz",data);atomic_json(done,dict(identity=record,decision_sha=sha(folder/"decision.npz")))
        print("FROZEN",scene,seed,name,"grid",len(g["uv"]),"switch",int(data["select_joint"].sum()),flush=True)


def finite(v):
    return float(v) if np.isfinite(v) else None


def evidence(data,j):
    return dict(verdict=int(data["verdict"][j]),selected_joint=bool(data["select_joint"][j]),
                votes=data["votes"][j].tolist(),zncc_spatial_joint=[[finite(k) for k in pair] for pair in data["zncc"][j]],
                separation_px=[finite(x) for x in data["center_gap_px"][j]],required_separation_px=[finite(2*x) for x in data["eps_px"]],
                joint_blocked_by_input=bool(data["joint_input_contradiction"][j]))


def visibility(f,views,uv,depths):
    xyz=backproject(np.tile(uv,(3,1)),np.asarray(depths)*.001,f["K"][0])
    cameras={}
    for c in HELD:
        ee=dep.camera_evidence(xyz,views[c]);labels={}
        for j,lab in enumerate(("ref25_surface","spatial","joint")):
            labels[lab]=dict(state=dep.CATEGORIES[ee["state"][j]],uv=ee["uv"][j].tolist(),
                camera_z_mm=finite(ee["predicted_mm"][j]),first_hit_mm=finite(ee["first_hit_mm"][j]),
                residual_mm=finite(ee["signed_residual_mm"][j]),depth_range_3x3_mm=finite(ee["local_depth_range_mm"][j]))
        cameras[str(c)]=labels
    return cameras


def score(a,scene,seed,reg,h):
    sc=reg["scenes"][scene]
    pointer=sc["real" if seed=="real" else "generated"]
    f=scene_data(a,scene,pointer);views,t=maps(a,scene,f)
    if t!=sc["gt_hash"]:raise ValueError("PFM manifest differs from discovery registration")
    base=a.out/"predictions"/scene/str(seed);rows={};stats={};inputs=None
    for name in ORDERS:
        d=base/name;rec=read_json(d/"frozen.json");cfg=rec["identity"]
        if cfg["protocol"]!=h or cfg["scene"]!=scene or cfg["seed"]!=seed or cfg["order"]!=name or cfg["indices"]!=ORDERS[name]:
            raise ValueError("Mismatched registered decision")
        fixed={k:v for k,v in cfg.items() if k not in ("order","indices","applied_images")}
        if inputs is None:inputs=fixed
        if fixed!=inputs or [cfg["input_images"][j] for j in ORDERS[name]]!=cfg["applied_images"]:
            raise ValueError("A temporal control changed its cameras, noise, or image identities")
        data=load_npz(checked(d,"decision.npz",{"decision.npz":rec["decision_sha"]}))
        rows[name]=data
        if digest(data["uv"])!=sc["coordinates_sha"]:raise ValueError("Evaluation grid changed")
        metrics,_=choice.score(data,views[25][2]*1000)
        stats[name]=dict(metrics=metrics,decision_sha=rec["decision_sha"])
    uv=rows["ordered"]["uv"];z=rows["ordered"]["candidates_m"]*1000;gt=true_depth(rows["ordered"],views)
    valid=np.isfinite(gt)&(gt>0)
    if digest(valid)!=sc["eligible_grid_sha"]:raise ValueError("Scored pixel subset differs")
    err=abs(z-gt[:,None]);gain=err[:,0]-err[:,1]
    locked=reg["real_harm_targets"] if seed=="real" else reg["discovery_targets"]
    lock={tuple(p["xy"]) for p in locked if p["scene"]==scene}
    points=[]
    for j,xy in enumerate(uv.astype(int)):
        if not valid[j] or (tuple(xy) not in lock and all(data["verdict"][j]==0 for data in rows.values())):continue
        states={}
        for name,data in rows.items():
            e=evidence(data,j);e.update(selected_error_mm=float(err[j,int(e["selected_joint"])]),
                improvement_vs_spatial_mm=float(gain[j]) if e["selected_joint"] else 0.)
            states[name]=e
        pt=dict(xy=xy.tolist(),registered=tuple(xy) in lock,truth_mm=float(gt[j]),spatial_mm=float(z[j,0]),joint_mm=float(z[j,1]),
                abs_spatial_error_mm=float(err[j,0]),abs_joint_error_mm=float(err[j,1]),orders=states)
        if seed=="real" and pt["registered"]:
            pt["calibrated_side_pfm_visibility"]=visibility(f,views,uv[j],[gt[j],*z[j]])
            pt["static_reproduces_ordered_verdict"]=(states["static_first"]["verdict"]==states["ordered"]["verdict"])
            pt["reverse_reproduces_ordered_verdict"]=(states["reverse"]["verdict"]==states["ordered"]["verdict"])
        points.append(pt)
    if sum(p["registered"] for p in points)!=len(lock):raise ValueError("Registered target excluded from eligible evaluation")
    result=dict(protocol=h,scene=scene,seed=seed,input=inputs,truth_manifest_sha=t,matching_valid_points=int(valid.sum()),orders=stats,points=points)
    atomic_json(base/"paired-scores.json",result)
    print("SCORED",scene,seed,[(name,s["metrics"]["decided"],s["metrics"]["effective_switches"],s["metrics"]["harm_gt20mm"])
                                for name,s in stats.items()],"locked",[(p["xy"],[(n,e["verdict"]) for n,e in p["orders"].items()])
                                for p in points if p["registered"]],flush=True)


def report(a,reg,h):
    data={};absent=[]
    for s in SCANS:
        scene=f"scan{s}"
        for seed in (*SEEDS,"real"):
            path=a.out/"predictions"/scene/str(seed)/"paired-scores.json"
            if not path.is_file():
                absent.append([scene,seed]);continue
            r=read_json(path)
            if r["protocol"]!=h or r["scene"]!=scene or r["seed"]!=seed:raise ValueError("Different score protocol")
            data[scene,seed]=r
        samples=[r["input"]["geometry_control"]["sample"]["pixels"] for (ss,sd),r in data.items() if ss==scene and sd!="real"]
        if len(samples)!=len(set(samples)):raise ValueError("Duplicate generated video across registered sampling seeds")
    aggregates=[];locked=[];real_errors=[]
    for seed in (*SEEDS,"real"):
        available=[r for (scene,sd),r in data.items() if sd==seed]
        if not available:continue
        for name in ORDERS:
            metrics=[r["orders"][name]["metrics"] for r in available]
            counts={k:sum(v[k] for v in metrics) for k in ("valid_gt","decided","correct_verdict","incorrect_verdict","effective_switches",
                     "switched_better","switched_worse","benefit_gt20mm","harm_gt20mm")}
            aggregates.append(dict(seed=seed,order=name,scenes=[r["scene"] for r in available],four_matched_scenes=len(available)==4,
                counts=counts,scene_equal_spatial_mae_mm=float(np.mean([v["spatial_mae_mm"] for v in metrics])),
                scene_equal_selected_mae_mm=float(np.mean([v["selected_mae_mm"] for v in metrics]))))
        for r in available:
            for p in r["points"]:
                if p["registered"]:
                    (real_errors if seed=="real" else locked).append(dict(scene=r["scene"],seed=seed,**p))
    tag=ident(sorted((scene,str(seed),ident(r)) for (scene,seed),r in data.items()))[:16]
    path=a.out/f"summary-{tag}.json"
    atomic_json(path,dict(registered_protocol=h,aggregates=aggregates,registered_generated_pixels=locked,
        real_error_sites=real_errors,missing=absent,complete=len(absent)==0,
        note="Seed 23 selected this condition and the two sites; report seeds 42 and 71 individually. All controls compare identical frozen recovered poses and same reference-visible development pixels."))
    print("SUMMARY",path,"missing",absent,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","run","report"))
    p.add_argument("--out",type=Path,required=True);p.add_argument("--assets",type=Path)
    for k in ("r23-root","pose-root","new-pose-root","interface"):p.add_argument("--"+k,type=Path,nargs="+",default=[])
    for k in ("truth-root","heldout-root"):p.add_argument("--"+k,type=Path)
    p.add_argument("--source",choices=("generated","real"),default="generated")
    p.add_argument("--scans",nargs="+",type=int,choices=SCANS,default=SCANS)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--predict-only",action="store_true")
    a=p.parse_args();cv2.setNumThreads(1)
    if a.stage!="report" and (not a.assets or not a.truth_root):p.error("Supply asset and truth roots")
    if a.stage=="register":
        if not a.r23_root or not a.interface:p.error("Supply original R23 patch and interface roots")
        register(a);return
    reg,h=protocol(a)
    if a.stage=="run":
        if a.source=="generated" and (not a.interface or 23 in a.seeds and not a.pose_root or
                                        any(v!=23 for v in a.seeds) and not a.new_pose_root):p.error("Supply sources for listed seeds")
        jobs=[(f"scan{s}",seed) for s in a.scans for seed in (["real"] if a.source=="real" else a.seeds)]
        for scene,seed in jobs:freeze(a,scene,seed,reg,h)
        if a.predict_only:return
        for scene,seed in jobs:score(a,scene,seed,reg,h)
    report(a,reg,h)


if __name__=="__main__":main()
