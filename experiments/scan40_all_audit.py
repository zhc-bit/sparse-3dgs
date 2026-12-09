"""Post-hoc scan40 first-hit audit using the complete held-out camera pool and frozen submissions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from e1.io import load_npz, read_json, sha
from e1.prepare import _projection
from . import audit as raw_geometry, heldout_surface_audit as audit, target_heldout_audit as source
from . import verified_visibility
from .dtu import HASHES, hashes, verify_truth
from .heldout_surface_truth import HELD, INPUTS, atomic_json

EXPECTED = (171,191,206,215)
GROUP_STATES = ("surface_only","free_only","conflict","inconclusive")
NAMES = audit.CATEGORIES


def frozen_submissions(summary, roots, previous_truth, original):
    master=read_json(summary)
    nonempty=[r for r in master["units"] if r["unit"].startswith("interface/scan40/") and r["submitted"]]
    if sorted(r["submitted"] for r in nonempty)!=list(EXPECTED) or master["count"]!=len(master["units"]):
        raise ValueError("Expected exactly the four original nonempty scan40 submissions")
    selected={}
    for row in nonempty:
        unit,reader=row["unit"],row["target_reader"]
        if ".." in Path(unit).parts or Path(reader).name!=reader:
            raise ValueError("Invalid target unit path")
        result=Path(row["result"])
        # Allow same frozen artifacts to have been moved under a different server mount.
        if not result.resolve().is_relative_to(summary.parent.resolve()) or not result.is_file():
            result=summary.parent/Path(unit).relative_to("interface")/reader/result.parent.name/"results.json"
        if not result.resolve().is_relative_to(summary.parent.resolve()):
            raise ValueError("Prior result outside the supplied audit")
        old=read_json(result)
        if any(old[k]!=row[k] for k in ("unit","target_reader","submitted","by_cell","target_receipt_sha256")):
            raise ValueError("Prior summary disagrees with original scored unit")
        cells_path=result.with_name("cells.json")
        if sha(cells_path)!=old["cells_sha256"] or old["truth_manifest_sha256"]!=sha(previous_truth):
            raise ValueError("Original four-view cells or truth manifest changed")
        cells=read_json(cells_path)
        if set(cells["heldout"])!=set(HELD) or len(cells["heldout"])!=len(HELD):
            raise ValueError("Prior score did not use the same four held-out cameras")
        found=[]
        for root in roots:
            folder=root/unit/reader
            receipt=folder/"geometry-complete.json"
            if receipt.exists() and sha(receipt)==old["target_receipt_sha256"]:
                found.append(folder)
        if not found:
            raise ValueError("Missing original prediction matching "+unit+"/"+reader)
        h,manifest,files=source.authenticated(found[0])
        provenance=old["input_verification"]
        if (files!=old["source_files"] or not provenance["chain_tracks_and_prediction_rechecked"]
            or provenance["camera_archive_sha256"]!=original["camera_archive_sha256"]
            or provenance["input_rgb_sha256"]!=original["input_rgb_sha256"]
            or (manifest["unit"],manifest["target_reader"],manifest["source_receipt"],manifest["frames"],manifest["poses"])
            !=(unit,reader,old["source_receipt"],old["frame_sha256"],old["pose_sha256"])):
            raise ValueError("Frozen proposal or input linkage changed")
        points=load_npz(found[0]/"prediction.npz")["hidden_xyz"]
        details=cells["cells"]
        xy=np.array([c["grid_xy"] for c in details],dtype=int)
        if (points.shape!=(old["submitted"],3) or not np.isfinite(points).all()
            or not np.array_equal(points,np.array([c["xyz_reference_m"] for c in details]))
            or np.any((xy<0)|(xy>=32)) or len(np.unique(xy,axis=0))!=len(points)):
            raise ValueError("Prior cell xyz do not match all original predicted points")
        tag=unit.removeprefix("interface/")+"/"+reader
        if tag in selected:
            raise ValueError("Duplicate nonempty submission")
        selected[tag]=dict(points=points,prior_cells=details,old=old,box_hash=manifest["hidden"],
                           receipts=dict(result_sha=sha(result),cells_sha=sha(cells_path),target=h,
                                         prediction=files["prediction.npz"],old_summary=sha(summary)))
    return selected


def truth_and_groups(assets,folder,old_path,original):
    path=folder/"truth.json"
    registration=folder/"preregistered-cameras.json"
    spec=read_json(registration);record=read_json(path);prior=read_json(old_path)
    ids=record["held_out"]
    before,extra=spec["pool"]["initial_four"],spec["pool"]["additional"]
    expected=sorted((set(spec["pool"]["calibrated"])&set(spec["pool"]["archived"]))-set(INPUTS))
    if (not record["complete"] or record["pool_sha256"]!=sha(registration)
        or spec["cameras_sha256"]!=HASHES[40][0] or record["cameras_sha256"]!=HASHES[40][0]
        or spec["prior_truth_sha256"]!=sha(old_path) or spec["zip_directory_sha256"]!=prior["zip_directory_sha256"]
        or record["zip_directory_sha256"]!=spec["zip_directory_sha256"] or before!=list(HELD)
        or ids!=before+extra or not extra or len(set(ids))!=len(ids) or sorted(ids)!=expected
        or sorted(v["camera"] for v in record["views"])!=expected):
        raise ValueError("Incomplete pre-enumerated held-out camera pool or changed truth provenance")
    old={v["camera"]:v for v in prior["views"]}
    for item in record["views"]:
        name=item["pfm"];cid=item["camera"]
        if Path(name).name!=name:
            raise ValueError("Unexpected PFM path")
        file=folder/name
        digest,crc=hashes(file)
        if (item["sha256"],item["crc32"],item["bytes"])!=(digest,crc,file.stat().st_size):
            raise ValueError("Invalid PFM hash/CRC/size for camera "+str(cid))
        if cid in HELD and any(item[k]!=old[cid][k] for k in ("sha256","crc32","entry","bytes")):
            raise ValueError("Original four view checksum changed")
    cfg=SimpleNamespace(assets=assets,raw_scan=None,reference="scan40",truth=path,reference_pfm=None)
    views,loaded=verified_visibility.depth_views(cfg,original)
    if set(loaded)!=set(ids):
        raise ValueError("Camera list differs after calibrated depth loading")
    return views,dict(original_four=before,additional=extra)


def stl_registration(assets,views):
    from scipy.spatial import cKDTree
    ply=assets/"data/audit/scan40.ply"
    digest=verify_truth(ply,40)
    tree=cKDTree(raw_geometry.read_points(ply))
    rows={}
    with np.load(assets/"data/scan40/cameras.npz",allow_pickle=False) as cams:
        reference=_projection(cams["world_mat_25"])[1]
        for cid,(K,_,front) in views.items():
            y,x=np.where(np.isfinite(front)&(front>0))
            k=np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int)
            E=_projection(cams[f"world_mat_{cid}"])[1]
            if len(k):
                p=raw_geometry.world_points(K,E,x[k],y[k],front[y[k],x[k]]*1000)
                distances=tree.query(p)[0]
                med,p90=map(float,np.percentile(distances,[50,90]))
            else:
                med=p90=None
            rows[cid]=dict(sampled=len(k),median_mm=med,p90_mm=p90,verified=med is not None and med<2.)
    return tree,reference,dict(stl_sha256=digest,cameras=rows,all_registered=all(r["verified"] for r in rows.values()),
                rule="original raw coordinates; deterministic <=2048 PFM samples per camera; median <2 mm, no alignment fit")


def world_xyz(points,reference):
    return (1000*points-reference[:3,3])@reference[:3,:3]


def categorize(states):
    """One observation per distinct camera, one classification per submitted XYZ."""
    counts=Counter(states)
    s,f=counts["surface"],counts["free"]
    label="conflict" if s and f else "surface_only" if s else "free_only" if f else "inconclusive"
    return dict(state=label,cameras=len(states),support=s,free=f,behind=counts["behind"],
                outside=counts["outside"],invalid_front=counts["invalid_front"],depth_edge=counts["depth_edge"])


def view_value(row,j):
    return dict(state=NAMES[row["state"][j]],uv=row["uv"][j].tolist(),
                z_mm=audit.finite(row["predicted_mm"][j]),front_mm=audit.finite(row["first_hit_mm"][j]),
                residual_mm=audit.finite(row["signed_residual_mm"][j]),range_3x3_mm=audit.finite(row["local_depth_range_mm"][j]))


def summarize_cells(rows,field):
    labels=Counter(r[field]["state"] for r in rows)
    return dict(submitted=len(rows),**{k:labels[k] for k in GROUP_STATES},
                support_only_at_least_two_cameras=sum(r[field]["state"]=="surface_only" and r[field]["support"]>=2 for r in rows),
                free_only_at_least_two_cameras=sum(r[field]["state"]=="free_only" and r[field]["free"]>=2 for r in rows),
                all_cameras_behind=sum(r[field]["cameras"]>0 and r[field]["cameras"]==r[field]["behind"] for r in rows),
                no_registered_observation=sum(r[field]["cameras"]==0 for r in rows))


def score_unit(unit,views,groups,reg,dist):
    points=unit["points"]
    cc={i:audit.camera_evidence(points,v) for i,v in views.items()}
    by_camera={str(i):dict(audit.count_states(v["state"]),registration=reg["cameras"][i]) for i,v in cc.items()}
    details=[]
    for j,old in enumerate(unit["prior_cells"]):
        cams={i:view_value(v,j) for i,v in cc.items()}
        for i in HELD:
            frozen=old["camera_evidence"][str(i)]
            if cams[i]["state"]!=frozen["state"] or any(
                (frozen[k] is None)!=(cams[i][k] is None) or
                (frozen[k] is not None and not np.allclose(frozen[k],cams[i][k],rtol=1e-8,atol=1e-7))
                for k in ("uv","z_mm","front_mm","residual_mm","range_3x3_mm")):
                raise ValueError(f"Original four-view readout mismatch for cell {j}, camera {i}")
        item=dict(grid_xy=old["grid_xy"],xyz_reference_m=points[j].tolist(),nearest_stl_mm=float(dist[j]),
                  camera_evidence=cams)
        for label,ids in groups.items():
            item[label]=categorize([cams[i]["state"] for i in ids])
            item[label+"_registered"]=categorize([cams[i]["state"] for i in ids if reg["cameras"][i]["verified"]])
        prior_label={"heldout_surface_only":"surface_only","heldout_free_only":"free_only",
                     "heldout_conflict":"conflict","heldout_inconclusive":"inconclusive"}[old["heldout_state"]]
        if item["original_four"]["state"]!=prior_label:
            raise ValueError("Original four-view cell classification changed")
        details.append(item)
    names=[k+s for k in groups for s in ("","_registered")]
    transition=Counter(r["original_four_registered"]["state"]+" -> "+r["additional_registered"]["state"] for r in details)
    return details,dict(by_camera=by_camera,by_group={k:summarize_cells(details,k) for k in names},
                 transitions_registered=dict(transition),
                 stl_proximity_mm=dict(q0_q25_q50_q75_q90_q100=np.percentile(dist,[0,25,50,75,90,100]).tolist(),
                                      within_5mm=int((dist<=5).sum()),within_20mm=int((dist<=20).sum())))


def overlap(submissions):
    # Same XY but different depth proposals may have different outcomes. Never pool their camera votes.
    bins=defaultdict(list)
    for name,(box,rows) in submissions.items():
        for row in rows:
            bins[(box,*row["grid_xy"])].append(dict(unit=name,z_m=row["xyz_reference_m"][2],xy_m=row["xyz_reference_m"][:2],
                nearest_stl_mm=row["nearest_stl_mm"],original_four=row["original_four_registered"],
                additional=row["additional_registered"]))
    multiplicity=Counter();shared=[]
    for (box,x,y),observations in bins.items():
        if not all(np.allclose(v["xy_m"],observations[0]["xy_m"],rtol=0,atol=1e-7) for v in observations):
            raise ValueError("One shared grid identity refers to different metric XY centres")
        multiplicity[len(observations)]+=1
        shared.append(dict(box=box,grid_xy=[x,y],submissions=observations,
                           submitted_z_span_mm=float(1000*np.ptp([v["z_m"] for v in observations]))))
    return dict(unique_box_xy=len(bins),shared_by_at_least_two=sum(n for k,n in multiplicity.items() if k>=2),
                shared_all_four=multiplicity[4],by_submission_multiplicity=dict(multiplicity),
                total_submitted=sum(k*n for k,n in multiplicity.items()),cells=shared)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","old-summary","prior-truth","expanded-truth","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--targets-root",type=Path,nargs="+",required=True)
    a=p.parse_args()
    out=a.out.resolve()
    if any(out.is_relative_to(f.resolve()) for f in [a.assets/"data",*a.targets_root,a.old_summary.parent,
                                                      a.prior_truth.parent,a.expanded_truth.parent]):
        p.error("Use a separate audit output outside inputs or prior results")
    out.mkdir(parents=True,exist_ok=True)
    original=source.original_inputs(a.assets,"scan40")
    units=frozen_submissions(a.old_summary,a.targets_root,a.prior_truth,original)
    frozen=dict(units={name:u["receipts"] for name,u in units.items()},summary=sha(a.old_summary),old_truth=sha(a.prior_truth),
                new_truth=sha(a.expanded_truth),code={Path(m.__file__).name:sha(m.__file__) for m in
                    (audit,source,verified_visibility,raw_geometry)},runner=sha(__file__))
    receipt=out/"frozen-before.json"
    if receipt.exists() and read_json(receipt)!=frozen:
        raise ValueError("Use a new output directory for changed inputs")
    atomic_json(receipt,frozen)
    if a.expanded_truth.name!="truth.json":
        p.error("Pass the expanded scan40/truth.json")
    views,groups=truth_and_groups(a.assets,a.expanded_truth.parent,a.prior_truth,original)
    tree,E,reg=stl_registration(a.assets,views)
    atomic_json(out/"stl-registration.json",reg)
    collected={};summaries={}
    for name,unit in units.items():
        dst=out/name
        dist=tree.query(world_xyz(unit["points"],E))[0]
        rows,report=score_unit(unit,views,groups,reg,dist)
        atomic_json(dst/"cells.json",rows)
        report.update(submitted=len(rows),sources=unit["receipts"],cells_sha256=sha(dst/"cells.json"))
        atomic_json(dst/"result.json",report)
        print(name,"submitted",len(rows),"additional registered",report["by_group"]["additional_registered"],flush=True)
        collected[name]=(unit["box_hash"],rows)
        summaries[name]=report
    shared=overlap(collected)
    atomic_json(out/"overlap.json",shared)
    atomic_json(out/"summary.json",dict(scope="scan40 post-hoc; camera groups disjoint; no independent-scene replication",
          proximity="Nearest STL distance measures proximity only. A distant scan point does not certify free space.",
          units=summaries,groups=groups,registration_sha=sha(out/"stl-registration.json"),all_cameras_registered=reg["all_registered"],
          overlap={k:v for k,v in shared.items() if k!="cells"},overlap_sha=sha(out/"overlap.json"),frozen=sha(receipt)))


if __name__=="__main__":
    main()
