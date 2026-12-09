"""Select a virtual path before generation; then test its incremental geometry against held-out truth."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from e1.io import load_npz, read_json, sha
from . import candidate_patch_match as patch, candidate_patch_probe as patch_probe, candidate_track_replay as cache
from . import cami_interface, interface_geometry as geometry, pose_probe, route3_methods as method
from . import sequence_pose, sequence_repeat
from .dtu import SCANS
from .heldout_surface_truth import atomic_json


NEW = (101,137)
TIERS = ("uncontradicted", "photometric", "strict")


def register(a):
    scenes = {}
    code = {Path(m.__file__).name:sha(m.__file__) for m in (method,patch,sequence_pose,geometry,pose_probe)}
    code["route3_video.py"] = sha(__file__)
    for n in SCANS:
        scene = f"scan{n}"
        f,h,orig,pairs = cache.inputs(SimpleNamespace(assets=a.assets,candidate_root=None,full_weighted=True),scene)
        maps,meta = pairs["three_input"]
        b = method.bank(scene,f,maps)
        selected,table = method.scores_for_routes(b,maps,f["K"][0],patch.gray(f["images"][0]))
        folder = a.out/"plans"/scene
        bank_path = folder/"questions.npz"
        # Verify archived numeric content independently of npz ZIP times.
        if bank_path.exists():
            prior=load_npz(bank_path)
            if set(prior)!=set(b) or any(not np.array_equal(prior[k],v,equal_nan=True) for k,v in b.items()):
                raise ValueError("Existing question bank differs")
        else:
            cache.put_npz(bank_path,b)
        scenes[scene] = dict(features=h,source=meta,camera=orig["camera_archive_sha256"],
            questions=sha(bank_path),selected=selected,ranking=table,grid=len(b["uv"]),
            primary=int(b["primary"].sum()),source_both_matched=int((b["primary"]&b["strict"]).sum()),
            photo_compatible=int((b["primary"]&b["photometric"]).sum()))
    protocol=dict(code=code,scenes=scenes,scans=list(SCANS),replication_seeds=list(NEW),
                  exposures=method.FRAMES.tolist(),orders=method.ORDERS,baseline_m=.38,
                  formal_scope="reference-visible depth only; complete hidden surfaces require an independent structural audit")
    file=a.out/"protocol.json"
    if file.exists() and read_json(file)["protocol"]!=protocol:raise ValueError("Choose another output for changed protocol")
    atomic_json(file,dict(protocol=protocol,sha256=cache.ident(protocol)))
    for s,v in scenes.items():print("PLAN",s,v["selected"],"primary/strict/photo",v["primary"],v["source_both_matched"],v["photo_compatible"],flush=True)


def protocol(a):
    file=a.out/"protocol.json";rec=read_json(file);p=rec["protocol"]
    if rec["sha256"]!=cache.ident(p) or p["code"]["route3_video.py"]!=sha(__file__):
        raise ValueError("Changed registered protocol")
    for m in (method,patch,sequence_pose,geometry,pose_probe):
        if p["code"][Path(m.__file__).name]!=sha(m.__file__):raise ValueError("Changed registered source")
    return p,rec["sha256"]


def question(a,p,scene):
    d=a.out/"plans"/scene;f=cache.checked(d,"questions.npz",{"questions.npz":p["scenes"][scene]["questions"]})
    return load_npz(f)


def sample(roots,scene,seed,motion):
    rel=Path(scene)/"official"/f"seed{seed}"/motion
    path=sequence_pose.locate(roots,rel,"complete.json");note=read_json(path/"complete.json");cfg=note["identity"]
    if (cfg["entry"],cfg["reference"],cfg["seed"],cfg["motion"])!=("official",scene,seed,motion):
        raise ValueError("Wrong query identity")
    g=read_json(cache.checked(path,"generated.json",{"generated.json":note["generated"]}))
    m=read_json(cache.checked(path,"metrics.json",{"metrics.json":note["metrics"]}))
    if Path(g["folder"]).name!=g["folder"]:raise ValueError("Invalid frame directory")
    clip=path/g["folder"]
    for key,name in (("conditioned_sha256","conditioned.npz"),("generation_sha256","generation.json"),("caption_sha256","conditioning.json")):
        cache.checked(clip,name,{name:g[key]})
    rgb,rgb_hash=pose_probe.load_frames(clip)
    if len(rgb)!=16 or rgb_hash!=m["frame_digest"]:raise ValueError("Incomplete sample")
    fixed=dict(cfg={k:v for k,v in cfg.items() if k not in ("seed","script")},
        model_inputs={k:geometry.digest(v) for k,v in load_npz(clip/"conditioned.npz").items()},
        caption_sampler=read_json(clip/"conditioning.json"),commands=sha(clip/"camera.txt"))
    return rgb,dict(identity=cfg,frame_hash=rgb_hash,query_receipt=sha(path/"complete.json"),
                    conditions_sha=cache.ident(fixed),generation=note["generated"])


def fit_or_load(a,scene,seed,motion,rgb,sample_info,p,folder,models):
    known,rec,man=sequence_pose.base(a.pose_root,scene)
    h=p["scenes"][scene]["features"]
    src=a.assets/"runs/dtu_e1"/scene/"features.npz"
    if sha(src)!=h or h!=sample_info["identity"]["input_sha256"] or man["source"]!=h:
        raise ValueError("Sample, planned questions and source features do not match")
    f=load_npz(src)
    frozen=load_npz(cache.checked(known,"initial-and-targets.npz",rec["outputs"]))
    f["weak"]=frozen["weak"]
    uv,xyz,held=pose_probe.anchors(f,frozen)
    original=load_npz(cache.checked(known,"anchors.npz",rec["outputs"]))
    if any(not np.array_equal(x,original[k]) for k,x in (("anchor_uv",uv),("anchor_xyz",xyz),("held",held))):
        raise ValueError("Changed held/fitted real anchor partition")
    pose_file=folder/"pose.json"
    identity=dict(sample=sample_info,reference=sha(known/"geometry-complete.json"),
                  anchor_sha=geometry.digest(xyz),held_sha=geometry.digest(held),ransac=23)
    if not pose_file.exists():
        # Previously sealed old streams can be reused when their exact RGB and original anchors agree.
        old=known.parents[2]/f"seed{seed}"/motion/"learned"
        used=False
        if (old/"geometry-complete.json").is_file():
            prior=read_json(old/"geometry-complete.json");mi=read_json(cache.checked(old,"manifest.json",{"manifest.json":prior["manifest"]}))
            if (mi["seed"]==23 and mi["frames"]==sample_info["frame_hash"] and mi["source"]==h
                and mi["generated"]==sample_info["generation"]):
                orig=load_npz(cache.checked(old,"anchors.npz",prior["outputs"]))
                if all(np.array_equal(orig[k],original[k]) for k in ("anchor_uv","anchor_xyz","held")):
                    mat=load_npz(cache.checked(old,"tracks.npz",prior["outputs"]))["poses"]
                    checks=read_json(cache.checked(old,"diagnostics.json",prior["outputs"]))["readout"]["frame_checks"]
                    used=True
        if not used:
            args=SimpleNamespace(assets=a.assets,out=a.out,seed=23,mast_repo=None,mast_weights=None)
            mat,checks,_=geometry.pose_for(args,"learned",f,frozen,rgb,models)
        noise=np.array([x["held_p90_px"] if x["reason"]=="ok" else np.nan for x in checks])
        if mat.shape!=(16,4,4) or not np.array_equal(np.isfinite(mat).all((1,2)),np.isfinite(noise)):
            raise ValueError("Pose and uncertainty differ")
        cache.put_npz(folder/"poses.npz",dict(poses=mat,noise=noise))
        atomic_json(pose_file,dict(identity=identity,archive=sha(folder/"poses.npz"),checks=checks,old=used))
    note=read_json(pose_file)
    if note["identity"]!=identity:raise ValueError("Changed pose source")
    bundle=load_npz(cache.checked(folder,"poses.npz",{"poses.npz":note["archive"]}))
    return f,bundle["poses"],bundle["noise"],sha(pose_file)


def predictions(b,reference,k,rgb,poses,noise):
    out={}
    for order,idx in method.ORDERS.items():
        images=[patch.gray(rgb[j]) for j in idx]
        result=patch.classify(reference,images,b["uv"],b["candidates_m"],k,poses,noise,b["original_input_state"])
        out[order]=method.independent_votes(b,k,poses,noise,images,result)
        out[order+"_legacy"]=result["verdict"]
        out[order+"_votes"]=result["votes"]
        if order=="ordered":
            out["gap_px"]=result["center_gap_px"];out["noise_px"]=result["eps_px"]
    # Report raw results for every order as well as this primary time-specific preference.
    v=out["ordered"]
    out["time_specific"]=np.where((v!=out["reverse"]) & (v!=out["static_first"]),v,0)
    return out


def freeze(a):
    p,h=protocol(a);models=[]
    for n in a.scans:
        scene=f"scan{n}";b=question(a,p,scene)
        for seed in a.seeds:
            for motion in a.motions:
                folder=a.out/"queries"/scene/str(seed)/motion
                rgb,source=sample(a.interface,scene,seed,motion)
                f,poses,noise,pose_sha=fit_or_load(a,scene,seed,motion,rgb,source,p,folder,models)
                note=folder/"frozen.json"
                ident=dict(protocol=h,sample=source,pose_sha=pose_sha,questions=p["scenes"][scene]["questions"])
                if not note.exists():
                    ids=method.FRAMES
                    arr=predictions(b,patch.gray(f["images"][0]),f["K"][0],rgb[ids],poses[ids],noise[ids])
                    cache.put_npz(folder/"readout.npz",arr)
                    atomic_json(note,dict(identity=ident,readout_sha=sha(folder/"readout.npz"),
                                          valid_pose_exposures=int(np.isfinite(noise[ids]).sum())))
                saved=read_json(note)
                if saved["identity"]!=ident:raise ValueError("Changed frozen stream")
                cache.checked(folder,"readout.npz",{"readout.npz":saved["readout_sha"]})
                print("FROZEN",scene,seed,motion,"valid_pose_exposures",saved["valid_pose_exposures"],flush=True)


def calibrated(a):
    p,h=protocol(a)
    for n in a.scans:
        scene=f"scan{n}";b=question(a,p,scene);src=a.assets/"runs/dtu_e1"/scene/"features.npz"
        if sha(src)!=p["scenes"][scene]["features"]:raise ValueError("Calibrated control inputs changed")
        f=load_npz(src);rgb,poses,noise,description=patch_probe.real_views(a,scene,f)
        folder=a.out/"calibrated"/scene;receipt=folder/"frozen.json"
        identity=dict(protocol=h,questions=p["scenes"][scene]["questions"],source=description)
        if not receipt.exists():
            out=predictions(b,patch.gray(f["images"][0]),f["K"][0],rgb,poses,noise)
            cache.put_npz(folder/"readout.npz",out)
            atomic_json(receipt,dict(identity=identity,readout_sha=sha(folder/"readout.npz")))
        rec=read_json(receipt)
        if rec["identity"]!=identity:raise ValueError("Changed real control")
        cache.checked(folder,"readout.npz",{"readout.npz":rec["readout_sha"]})
        print("CALIBRATED",scene,flush=True)


def site_scores(b,truth,verdict,tier):
    x,y=b["uv"].astype(int).T;gt=truth[y,x]*1000
    valid=b["primary"]&np.isfinite(gt)&(gt>0)
    eligible={"uncontradicted":b["no_conflict"],"strict":b["strict"],"photometric":b["photometric"]}[tier]
    decided=valid&eligible&(verdict!=0)
    swap=decided & (verdict==1)
    error=np.abs(1000*b["candidates_m"]-gt[:,None])
    benefit=error[:,0]-error[:,1]
    delta=np.where(swap,benefit,0.)
    correct=decided&(((verdict==1)&(benefit>0))|((verdict==-1)&(benefit<0)))
    wrong=decided&(((verdict==1)&(benefit<0))|((verdict==-1)&(benefit>0)))
    return dict(total=int(b["primary"].sum()),valid=int(valid.sum()),eligible=int((valid&eligible).sum()),
        certified=int((valid&b["strict"]).sum()),decided=int(decided.sum()),correct=int(correct.sum()),wrong=int(wrong.sum()),
        switch=int(swap.sum()),better=int((delta>0).sum()),worse=int((delta<0).sum()),regained5=int((delta>5).sum()),
        damaged5=int((delta< -5).sum()),regained20=int((delta>20).sum()),damaged20=int((delta< -20).sum()),
        mean_gain_mm=float(delta[valid].mean()) if valid.any() else None,
        useful_cells=np.flatnonzero(delta>5).tolist(),harm_cells=np.flatnonzero(delta< -5).tolist())


def readout_stages(b,out):
    gap=out["gap_px"]
    sep=(gap>=2*out["noise_px"]).sum(1)>=2
    available=np.isfinite(gap).sum(1)>=2
    result={}
    for name,eligible in (("all",np.ones(len(gap),bool)),("strict",b["strict"]),("photometric",b["photometric"])):
        m=b["primary"]&eligible
        result[name]=dict(targets=int(m.sum()),two_valid_camera_projections=int((m&available).sum()),
            two_resolved_projections=int((m&sep).sum()),
            original_patch_verdicts=int((m&(out["ordered_legacy"]!=0)).sum()),
            independent_camera_verdicts=int((m&(out["ordered"]!=0)).sum()),
            survive_temporal_controls=int((m&(out["time_specific"]!=0)).sum()))
    return result


def gate(records):
    outcomes={};sets=[]
    for seed in NEW:
        rows=[r for r in records if r["seed"]==seed and r["tier"]=="strict" and r["order"]=="time_specific"]
        totals={}
        for name in method.POLICIES:
            rr=[r for r in rows if r["policy"]==name]
            if len(rr)!=len(SCANS):raise ValueError("Incomplete matched seed")
            totals[name]=dict(net=sum(r["regained5"]-r["damaged5"] for r in rr),
                gained=sum(r["regained5"] for r in rr),damaged=sum(r["damaged5"] for r in rr),
                severe=sum(r["damaged20"] for r in rr),wrong=sum(r["wrong"] for r in rr),
                mean_gain_mm=float(np.mean([r["mean_gain_mm"] for r in rr])))
        own=totals["competition"]
        cells={(r["scene"],j) for r in rows if r["policy"]=="competition" for j in r["useful_cells"]}
        beats=all(own["net"]>t["net"] and own["damaged"]<=t["damaged"] for k,t in totals.items() if k!="competition")
        ok=len({n for n,j in cells})>=2 and own["mean_gain_mm"]>0 and own["severe"]==0 and beats
        outcomes[str(seed)]=dict(passes=ok,regions_with_gain=len({n for n,j in cells}),policies=totals)
        sets.append(cells)
    common=sets[0]&sets[1]
    repeated_scenes=sorted({n for n,j in common})
    passed=all(o["passes"] for o in outcomes.values()) and len(repeated_scenes)>=2
    return dict(seed_results=outcomes,repeated_gain_cells=sorted(common),repeated_gain_scenes=repeated_scenes,
        reference_depth_screen_passed=passed,E3_status=("candidate_requires_structure_verification" if passed else "not_met"),
        reason=("Independent 3D structural evidence and protected first-hit area still required."
                if passed else "No reproducible strict advantage over all equal-budget controls on two scenes."))


def score(a):
    p,h=protocol(a)
    # Resolve every requested prediction and check the entire cohort before opening any PFM.
    units={};cohort={};controls={}
    for n in a.scans:
        scene=f"scan{n}"
        d=a.out/"calibrated"/scene;receipt=d/"frozen.json"
        if receipt.exists():
            rec=read_json(receipt)
            if rec["identity"]["protocol"]!=h:raise ValueError("Calibrated control changed")
            controls[scene]=cache.checked(d,"readout.npz",{"readout.npz":rec["readout_sha"]})
            cohort[scene+"/calibrated"]=sha(receipt)
        for seed in a.seeds:
            for m in a.motions:
                d=a.out/"queries"/scene/str(seed)/m;note=read_json(d/"frozen.json")
                if note["identity"]["protocol"]!=h:raise ValueError("Unregistered query output")
                units[(scene,seed,m)]=(cache.checked(d,"readout.npz",{"readout.npz":note["readout_sha"]}),note)
                cohort[f"{scene}/{seed}/{m}"]=sha(d/"frozen.json")
    signature=cache.ident(cohort);directory=a.out/"scores"/signature[:16]
    atomic_json(directory/"prediction-sources.json",dict(protocol=h,cohort=cohort))
    for n in a.scans:
        for m in a.motions:
            scenesame=[units[f"scan{n}",s,m][1]["identity"]["sample"] for s in a.seeds if s in NEW]
            if len(scenesame)==2 and (scenesame[0]["conditions_sha"]!=scenesame[1]["conditions_sha"] or
                    scenesame[0]["frame_hash"]==scenesame[1]["frame_hash"]):
                raise ValueError("New seed pair changed model inputs or repeated identical generated RGB")
    rows=[];actual_routes={};known_controls={};stages={};truth_hash={}
    for n in a.scans:
        scene=f"scan{n}";b=question(a,p,scene)
        src=a.assets/"runs/dtu_e1"/scene/"features.npz"
        if sha(src)!=p["scenes"][scene]["features"]:raise ValueError("Feature provenance changed")
        feat=load_npz(src);views,truth_hash[scene]=sequence_repeat.maps(a,scene,feat);truth=views[25][2]
        selected=p["scenes"][scene]["selected"]
        if scene in controls:
            out=load_npz(controls[scene])
            stages[scene+"/calibrated"]=readout_stages(b,out)
            known_controls[scene]={tier:{k:site_scores(b,truth,out[k],tier) for k in
                ("ordered_legacy","ordered","time_specific","static_first","reverse")} for tier in TIERS}
        for seed in a.seeds:
            for m in a.motions:
                path,note=units[scene,seed,m];out=load_npz(path)
                sid=f"{scene}/{seed}/{m}"
                stages[sid]=readout_stages(b,out)
                actual_routes[sid]={k:site_scores(b,truth,out[k],"uncontradicted") for k in ("ordered_legacy","ordered","time_specific")}
            for policy,m in selected.items():
                if m is not None and (scene,seed,m) not in units:continue
                out=load_npz(units[scene,seed,m][0]) if m is not None else {}
                for order in ("ordered","static_first","reverse","time_specific"):
                    for tier in TIERS:
                        v=out[order] if m else np.zeros(len(b["uv"]),np.int8)
                        rows.append(dict(scene=scene,seed=seed,policy=policy,motion=m,order=order,tier=tier,
                                         **site_scores(b,truth,v,tier)))
    formal=all(set(a.__dict__[k])==set(v) for k,v in (("scans",SCANS),("seeds",NEW),("motions",method.MOTIONS)))
    result=dict(protocol=h,cohort=signature,independent_new_seed_grid=formal,rows=rows,by_actual_route=actual_routes,
                calibrated=known_controls,readout_stages=stages,
                truth_sha=truth_hash,query_budget="One clip per scene, seed and video policy; 0 for no video. One equal-area vote per cell.",
                gate=gate(rows) if formal else dict(E3_status="not_evaluable",reason="Incomplete or retrospective cohort"))
    atomic_json(directory/"summary.json",result)
    print("RESULT",directory/"summary.json",result["gate"],flush=True)


def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument("stage",choices=("register","freeze","calibrated","score"))
    for k in ("assets","out"):arg.add_argument("--"+k,type=Path,required=True)
    arg.add_argument("--pose-root",type=Path,nargs="+",default=[])
    arg.add_argument("--interface",type=Path,nargs="+",default=[])
    arg.add_argument("--truth-root",type=Path)
    arg.add_argument("--heldout-root",type=Path)
    arg.add_argument("--scans",type=int,nargs="+",choices=SCANS,default=SCANS)
    arg.add_argument("--seeds",type=int,nargs="+",choices=(23,42,71,*NEW),default=NEW)
    arg.add_argument("--motions",nargs="+",choices=method.MOTIONS,default=method.MOTIONS)
    a=arg.parse_args();cv2.setNumThreads(1)
    if any(len(set(x))!=len(x) for x in (a.scans,a.seeds,a.motions)):arg.error("Duplicate evaluation units")
    if a.stage=="freeze" and (not a.pose_root or not a.interface):arg.error("Supply original pose and generated RGB roots")
    if a.stage=="score" and not a.truth_root:arg.error("Supply frozen truth for the scoring stage")
    if a.stage=="calibrated" and not a.heldout_root:arg.error("Supply four registered side RGB views")
    {"register":register,"freeze":freeze,"calibrated":calibrated,"score":score}[a.stage](a)


if __name__=="__main__":main()
