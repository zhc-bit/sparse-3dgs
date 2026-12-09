"""Read frozen target-reader predictions; score independent side views and protected input rays."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from e1.io import load_npz,read_json,sha
from e1.prepare import _calibration,_read,_resize,_roi
from . import heldout_surface_audit as audit, verified_visibility
from .dtu import HASHES,SCANS,VIEWS
from .heldout_surface_truth import HELD,INPUTS,atomic_json
from .interface_geometry import digest
from .replay_geometry import compare_arrays,surface_audit


def authenticated(folder,names=None):
    receipt=folder/"geometry-complete.json"
    r=read_json(receipt)
    files={"manifest.json":r["manifest"],**r["outputs"]}
    if names is not None:
        files={n:files[n] for n in names}
    for n,h in files.items():
        if n!=Path(n).name or sha(folder/n)!=h:
            raise ValueError(f"Frozen file changed: {folder/n}")
    return sha(receipt),read_json(folder/"manifest.json"),files


def original_inputs(assets,scene):
    folder=assets/"data"/scene
    files=[folder/"cameras.npz",*(folder/"image"/f"{i:06d}.png" for i in VIEWS)]
    fingerprints=[sha(p) for p in files]
    if tuple(fingerprints)!=tuple(HASHES[int(scene[4:])]):
        raise ValueError("Original three-view camera archive or RGB hash differs from pinned DTU data")
    reference=_read(folder/"image"/"000025.png",3)
    roi,transform=_roi(dict(size=[1600,1200]),reference.shape)
    K=[];poses=[]
    with np.load(files[0],allow_pickle=False) as cameras:
        for i in INPUTS:
            k,e,_,_=_calibration(dict(camera_id=i),cameras)
            e[:3,3]*=.001
            K.append(transform@k);poses.append(e)
    return dict(K=np.stack(K),w2c=np.stack(poses)@np.linalg.inv(poses[0]),
                ref_rgb=digest(_resize(reference,roi)),camera_archive_sha256=fingerprints[0],
                input_rgb_sha256={str(i):v for i,v in zip(VIEWS,fingerprints[1:])})


def scene_snapshot(roots,rel,manifest,original,chain,chain_row):
    for root in roots:
        folder=root/rel
        receipt=folder/"geometry-complete.json"
        if receipt.is_file() and sha(receipt)==manifest["source_receipt"]:
            _,m,files=authenticated(folder,["manifest.json","initial-and-targets.npz","diagnostics.json","tracks.npz","prediction.npz"])
            if ("/".join(("interface",m["reference"],m["entry"],f"seed{m['seed']}",m["motion"],m["reader"]))!=manifest["unit"]
                    or m["frames"]!=manifest["frames"]):
                raise ValueError("Parent pose unit or RGB does not match target unit")
            snap=load_npz(folder/"initial-and-targets.npz")
            for old,new in (("hidden_box","hidden"),("weak","weak"),("depth","depth"),("target_uv","target")):
                if digest(snap[old])!=manifest[new]:
                    raise ValueError("Frozen target and parent inputs differ: "+old)
            optional=(("K","K"),("w2c","input_w2c"),("anchor_xyz","anchor_xyz"),("anchor_uv","anchor_uv"))
            if any(new in manifest and digest(snap[old])!=manifest[new] for old,new in optional):
                raise ValueError("Extended target manifest does not match authenticated parent arrays")
            if (snap["K"].shape!=(3,3,3) or snap["w2c"].shape!=(3,4,4)
                    or not np.allclose(snap["K"],original["K"],rtol=1e-6,atol=.005)
                    or not np.allclose(snap["w2c"],original["w2c"],rtol=1e-6,atol=1e-5)
                    or manifest["ref_rgb"]!=original["ref_rgb"]):
                raise ValueError("Original DTU three-view calibration or reference RGB differs from frozen inputs")
            pose_checks=read_json(folder/"diagnostics.json")["readout"]["frame_checks"]
            if hashlib.sha256(json.dumps(pose_checks,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()!=manifest["pose_checks"]:
                raise ValueError("Frozen per-frame pose checks differ from parent")
            with np.load(folder/"tracks.npz",allow_pickle=False) as t:
                if digest(t["poses"])!=manifest["poses"]:
                    raise ValueError("Supplied parent has different camera estimates")
            # Older target_replay checked these arrays before writing but did not save baseline_check.
            for name in ("prediction.npz","tracks.npz"):
                issue=compare_arrays(load_npz(chain/name),load_npz(folder/name))
                if issue:
                    raise ValueError(f"Chain differs from authenticated parent: {name} {issue}")
            if "baseline_check" in chain_row:
                ref=chain_row["baseline_check"]
                if ref["parent_receipt"]!=manifest["source_receipt"] or not ref["prediction_equal"] or not ref["tracks_equal"]:
                    raise ValueError("Chain baseline record disagrees with its parent")
            provenance=dict(camera_ids=list(INPUTS),camera_archive_sha256=original["camera_archive_sha256"],
                input_rgb_sha256=original["input_rgb_sha256"],parent_array_sha256={new:digest(snap[old]) for old,new in optional},
                target_manifest_array_hashes_present=[new for _,new in optional if new in manifest],
                baseline_record_present="baseline_check" in chain_row,chain_tracks_and_prediction_rechecked=True)
            return snap,files,provenance
    raise ValueError(f"No parent pose receipt matching target {rel}")


def protected(snap,pred,original):
    check=surface_audit(snap,snap,pred)
    if (check["first_hit_by_input_view"]!=original["first_hit_by_input_view"]
         or any(not np.isclose(check[k],original[k],rtol=1e-6,atol=1e-12)
                for k in ("weak_abstained_fraction","protected_changed_m2"))):
        raise ValueError("Protected-ray recomputation differs from frozen target geometry")
    rays=check["first_hit_by_input_view"]
    return dict(**check,checked_view_anchor_rays=sum(r["visible_anchor_rays"] for r in rays),
                damaged_view_anchor_rays=sum(r["newly_occluded"] for r in rays))


def compare_chain(current,baseline):
    current={tuple(r["grid_xy"]):r for r in current}
    baseline={tuple(r["grid_xy"]):r for r in baseline}
    def states(rows,keys):
        return dict(Counter(rows[k]["heldout_state"] for k in keys))
    overlap=current.keys()&baseline.keys()
    added=current.keys()-baseline.keys();removed=baseline.keys()-current.keys()
    residual=[abs(current[k]["xyz_reference_m"][2]-baseline[k]["xyz_reference_m"][2])*1000 for k in overlap]
    return dict(shared_cells=len(overlap),added_cells=len(added),removed_cells=len(removed),
        added_heldout=states(current,added),removed_heldout=states(baseline,removed),
        shared_changed_by_over_5mm=sum(d>5 for d in residual),shared_max_depth_difference_mm=max(residual,default=None))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets-root",type=Path,required=True,nargs="+")
    p.add_argument("--pose-root",type=Path,required=True,nargs="+")
    for k in ("assets","truth-root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scans",nargs="+",type=int,choices=SCANS,default=SCANS)
    a=p.parse_args()
    for root in [*a.targets_root,*a.pose_root,a.assets,a.truth_root]:
        if not root.is_dir():
            p.error(f"Missing input directory: {root}")
    for root in [*a.targets_root,*a.pose_root,a.truth_root,a.assets/"data"]:
        if a.out.resolve().is_relative_to(root.resolve()):
            p.error(f"Require a separate score output outside {root}")
    groups={}
    for root in a.targets_root:
        for cid in a.scans:
            for receipt in sorted((root/"interface"/f"scan{cid}").glob("*/seed*/*/*/*/geometry-complete.json")):
                folder=receipt.parent;rel=folder.parent.relative_to(root/"interface");mode=folder.name
                unit=groups.setdefault(rel,{})
                if mode in unit and sha(unit[mode]/"geometry-complete.json")!=sha(receipt):
                    raise ValueError(f"Different target freezes supplied for {rel}/{mode}")
                unit[mode]=folder
    if not groups:
        p.error("No generated development target-reader receipts found below an interface/ subdirectory")
    version=hashlib.sha256((sha(__file__)+sha(audit.__file__)+sha(verified_visibility.__file__)).encode()).hexdigest()
    views_cache={};summary=[];missing_readers={};inputs_cache={}
    for rel,units in sorted(groups.items()):
        scene=rel.parts[0]; truth=a.truth_root/scene/"truth.json"; truth_sha=sha(truth)
        missing_readers[rel.as_posix()]=[x for x in ("chain","direct","learned","refined") if x not in units]
        if "chain" not in units:
            raise ValueError(f"Frozen chain target required for paired comparison: {rel}")
        baseline=None
        for mode in sorted(units,key=lambda n:(n!="chain",n)):
            folder=units[mode];h,m,files=authenticated(folder);row=read_json(folder/"geometry.json")
            if (m["unit"]!="interface/"+rel.as_posix() or m["target_reader"]!=mode or m["pose_reader"]!=rel.name or
                (row["unit"],row["reader"],row["target_reader"])!=(m["unit"],rel.name,mode)):
                raise ValueError("Target receipt identity differs from path")
            fixed=dict(m);fixed.pop("target_reader")
            fixed_sha=hashlib.sha256(json.dumps(fixed,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
            if fixed_sha!=row["fixed"]:
                raise ValueError("Target frozen configuration differs from geometry record")
            if mode=="chain":
                if scene not in inputs_cache:
                    inputs_cache[scene]=original_inputs(a.assets,scene)
                snap,parent_files,provenance=scene_snapshot(a.pose_root,rel,m,inputs_cache[scene],folder,row)
            elif row["fixed"]!=baseline["fixed"] or row["seed_sets"]!=baseline["seeds"]:
                raise ValueError("Different seeds or frozen poses in paired target comparison")
            key=(scene,provenance["parent_array_sha256"]["K"],provenance["parent_array_sha256"]["input_w2c"],truth_sha)
            if key not in views_cache:
                cfg=SimpleNamespace(assets=a.assets,raw_scan=None,truth=truth,reference=scene,reference_pfm=None)
                views,held=verified_visibility.depth_views(cfg,snap)
                if set(held)!=set(HELD) or len(held)!=len(HELD):
                    raise ValueError("Require all four independent held-out cameras")
                alignment=audit.alignment(a,int(scene[4:]),views)
                views_cache[key]=(views,alignment)
            views,alignment=views_cache[key]
            pred=load_npz(folder/"prediction.npz");points=pred["hidden_xyz"]
            if len(points)!=row["hidden_cells"] or not np.isfinite(points).all():
                raise ValueError("Submitted hidden positions differ from frozen count")
            stats,cells=audit.evaluate_cells(points,snap["hidden_box"],views,None)
            damages=protected(snap,pred,row["protected"])
            if mode=="chain":
                baseline=dict(cells=cells,fixed=row["fixed"],seeds=row["seed_sets"],damage=damages,freeze=h)
            paired=compare_chain(cells,baseline["cells"])
            paired["damaged_rays_delta"]=damages["damaged_view_anchor_rays"]-baseline["damage"]["damaged_view_anchor_rays"]
            align_sha=hashlib.sha256(json.dumps(alignment,sort_keys=True).encode()).hexdigest()
            dst=a.out/rel/mode/(h[:12]+"-"+truth_sha[:12]+"-"+version[:12]+"-"+align_sha[:8])
            atomic_json(dst/"cells.json",dict(heldout=HELD,cells=cells))
            if sha(folder/"geometry-complete.json")!=h or sha(folder/"prediction.npz")!=files["prediction.npz"] or sha(truth)!=truth_sha:
                raise ValueError("Frozen receipt, prediction, or PFM manifest changed while scoring")
            data=dict(unit=m["unit"],target_reader=mode,pose_reader=rel.name,frame_sha256=m["frames"],
                pose_sha256=m["poses"],source_receipt=m["source_receipt"],target_receipt_sha256=h,
                chain_receipt_sha256=baseline["freeze"],parent_files=parent_files,source_files=files,input_verification=provenance,
                truth_manifest_sha256=truth_sha,truth_manifest=str(truth.resolve()),registration=alignment,
                code_sha256=version,valid_poses=row["valid_poses"],hidden_proposals=row["hidden_proposals"],
                submitted=len(points),by_camera=stats["by_camera"],by_cell=stats["by_cell"],
                protected=damages,paired_vs_chain=paired,cells_sha256=sha(dst/"cells.json"))
            atomic_json(dst/"results.json",data)
            c=stats["by_cell"]
            summary.append(dict(result=str(dst/"results.json"),**{k:data[k] for k in
                ("unit","target_reader","submitted","hidden_proposals","by_cell","protected","paired_vs_chain","target_receipt_sha256")}))
            print(rel.as_posix(),mode,"n",len(points),"supported/free/conflict/inconclusive",
                *[c[k] for k in ("heldout_surface_only","heldout_free_only","heldout_surface_free_conflict","heldout_inconclusive")],
                "rays_damaged/checked",damages["damaged_view_anchor_rays"],damages["checked_view_anchor_rays"],
                "added/removed",paired["added_cells"],paired["removed_cells"],"alignment",alignment["status"],flush=True)
    sid=hashlib.sha256(json.dumps([r["result"] for r in summary],sort_keys=True).encode()).hexdigest()[:16]
    covered={r["unit"].split("/")[1] for r in summary}
    atomic_json(a.out/f"summary-{sid}.json",dict(units=summary,count=len(summary),scans_requested=a.scans,
        scans_scored=sorted(covered),missing_requested_scenes=sorted({f"scan{i}" for i in a.scans}-covered),
        missing_target_readers={k:v for k,v in missing_readers.items() if v},code_sha256=version))


if __name__=="__main__":
    main()
