"""Audit already-submitted local surface cells using independent DTU side-camera PFM first hits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from e1.io import load_npz,project,read_json,sha
from e1.policy import lattice
from e1.prepare import _projection
from . import audit,verified_visibility
from .dtu import SCANS,verify_truth
from .heldout_surface_truth import HELD,INPUTS,atomic_json


MARGIN=.005
ENTRIES=("official","adapter","adapter-caption")
MOTIONS=("stationary","positive","negative")
READERS=("chain","direct","learned","refined")
CATEGORIES=("surface","free","behind","outside","invalid_front","depth_edge")


def camera_evidence(points,view):
    """Classify each submitted cell centre using the original frozen 5-mm/3x3 rule."""
    K,E,front=view
    uv,z=project(points,K,E)
    inside=(z>0)&((uv>=1)&(uv<254)).all(1)
    codes=np.full(len(points),CATEGORIES.index("outside"),np.int8)
    observed=np.full(len(points),np.nan);spread=np.full(len(points),np.nan)
    ids=np.flatnonzero(inside)
    if len(ids):
        x,y=np.rint(uv[ids]).astype(int).T
        patch=np.stack([front[y+dy,x+dx] for dy in (-1,0,1) for dx in (-1,0,1)],1)
        ok=np.all(np.isfinite(patch)&(patch>0),axis=1)
        codes[ids]=CATEGORIES.index("invalid_front")
        known=ids[ok];values=patch[ok]
        observed[known]=values[:,4];spread[known]=np.ptp(values,axis=1)
        codes[known]=CATEGORIES.index("depth_edge")
        valid=known[spread[known]<=2*MARGIN];delta=z[valid]-observed[valid]
        codes[valid]=np.where(np.abs(delta)<=MARGIN,0,np.where(delta < -MARGIN,1,2))
    return dict(uv=uv,predicted_mm=z*1000,first_hit_mm=observed*1000,
                signed_residual_mm=(z-observed)*1000,local_depth_range_mm=spread*1000,state=codes)


def alignment(args,scan,views):
    """Check PFM units/camera against the independent structured-light coordinates."""
    ply=args.assets/"data/audit"/f"scan{scan}.ply"
    if not ply.is_file():
        return dict(status="STL_unavailable",cameras={})
    from scipy.spatial import cKDTree
    h=verify_truth(ply,scan);tree=cKDTree(audit.read_points(ply))
    rows={}
    with np.load(args.assets/f"data/scan{scan}/cameras.npz",allow_pickle=False) as cameras:
        for i,(K,_,d) in views.items():
            y,x=np.nonzero(np.isfinite(d)&(d>0))
            if not len(y):
                rows[i]=dict(sampled=0,median_mm=None,p90_mm=None,median_below_2mm=False)
                continue
            idx=np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int);x=x[idx];y=y[idx]
            E=_projection(cameras[f"world_mat_{i}"])[1]
            world=audit.world_points(K,E,x,y,d[y,x]*1000)
            delta=tree.query(world)[0]
            rows[i]=dict(sampled=len(x),median_mm=float(np.median(delta)),p90_mm=float(np.percentile(delta,90)),
                         median_below_2mm=bool(np.median(delta)<2.))
    return dict(status="verified" if all(r["median_below_2mm"] for r in rows.values()) else "alignment_check_failed",
                cameras=rows,stl_sha256=h,method="deterministic up to 2048 valid points per camera, no post-alignment")


def freeze(folder,scene,entry,motion,reader,seed):
    receipt=folder/"geometry-complete.json"
    if not receipt.exists():
        return None
    r=read_json(receipt);manifest=folder/"manifest.json"
    files={"geometry-complete.json":sha(receipt),"manifest.json":sha(manifest)}
    if files["manifest.json"]!=r["manifest"]:
        raise ValueError("Manifest mismatch at "+str(folder))
    required={"prediction.npz","initial-and-targets.npz","geometry.json"}
    if not required.issubset(r["outputs"]) or any(Path(key).name!=key for key in r["outputs"]):
        raise ValueError("Missing or invalid frozen output path")
    for name in r["outputs"]:
        files[name]=sha(folder/name)
        if files[name]!=r["outputs"].get(name):
            raise ValueError("Changed frozen "+str(folder/name))
    g=read_json(folder/"geometry.json");m=read_json(manifest)
    if (g["reference"],g["entry"],g["motion"],g["reader"],m["seed"])!=(scene,entry,motion,reader,seed):
        raise ValueError("Source unit mismatch")
    return dict(folder=str(folder),files=files,hidden_cells=g["hidden_cells"],hidden_proposals=g["hidden_proposals"],
                weak_points=g["weak_points"],frame_sha256=g["framehash"])


def finite(number):
    return float(number) if np.isfinite(number) else None


def count_states(values):
    return dict(zip(CATEGORIES,map(int,np.bincount(values.astype(int),minlength=len(CATEGORIES)))))


def confirmed_grid(box, views):
    grid=verified_visibility.hidden_grid(box,views,list(HELD),MARGIN)
    if grid is None:
        return None
    xy,_=lattice(box)
    ids=np.flatnonzero(np.isfinite(grid))
    centers=np.c_[xy[ids],grid[ids]]
    held=np.stack([camera_evidence(centers,views[i])["state"] for i in HELD])
    original=np.stack([camera_evidence(centers,views[i])["state"] for i in INPUTS])
    consistent=(held==0).any(0)&~(held==1).any(0)&(original==2).all(0)
    grid[ids[~consistent]]=np.nan
    return grid


def evaluate_cells(points,box,views,gt):
    xy,step=lattice(box);cell_area=float(np.prod(step))
    cells=np.floor((points[:,:2]-box[0,:2])/step).astype(int)
    if np.any(cells<0) or np.any(cells>=32) or len(np.unique(cells,axis=0))!=len(cells):
        raise ValueError("Duplicate/out-of-range submitted (x,y) cells")
    ids=32*cells[:,1]+cells[:,0]
    if not np.allclose(points[:,:2],xy[ids],rtol=1e-5,atol=1e-7):
        raise ValueError("Frozen cells differ from recorded grid centres")
    evidence={i:camera_evidence(points,view) for i,view in views.items()}
    if not all(i in evidence for i in HELD):
        raise ValueError("All four independently held-out views are required")
    counts={i:count_states(v["state"]) for i,v in evidence.items()}
    n=len(points);details=[]
    fully=np.ones(n,bool) if all(i in evidence for i in INPUTS) else None
    if fully is not None:
        for i in INPUTS:
            fully &= evidence[i]["state"]==2
    held=np.stack([evidence[i]["state"] for i in HELD])
    n_support=(held==0).sum(0);n_free=(held==1).sum(0)
    conclusive=(n_support+n_free)>0
    input_free=np.logical_or.reduce([evidence[i]["state"]==1 for i in INPUTS if i in evidence]
                                   ) if any(i in evidence for i in INPUTS) else np.zeros(n,bool)
    clean=(n_support>0)&(n_free==0)
    counts_by_cell=dict(heldout_surface_only=int(clean.sum()),heldout_free_only=int(((n_free>0)&(n_support==0)).sum()),
        heldout_surface_free_conflict=int(((n_free>0)&(n_support>0)).sum()),
        heldout_inconclusive=int((~conclusive).sum()),surface_only_with_two_or_more_heldout_supports=int((clean&(n_support>=2)).sum()),
        surface_supported_but_free_in_an_input=int((clean&input_free).sum()),
        original_three_behind=int(fully.sum()) if fully is not None else None,
        supported_and_behind_all_three=int((clean&fully).sum()) if fully is not None else None)
    per_cell_keys=("heldout_surface_only","heldout_free_only","heldout_surface_free_conflict","heldout_inconclusive")
    if sum(counts_by_cell[k] for k in per_cell_keys)!=n:
        raise ValueError("Incomplete partition of submitted cells")
    for key in per_cell_keys:
        counts_by_cell[key+"_fraction_of_all_submitted"]=(counts_by_cell[key]/n if n else None)
        counts_by_cell[key+"_xy_m2"]=counts_by_cell[key]*cell_area
    for j,X in enumerate(points):
        if n_free[j] and n_support[j]:status="heldout_conflict"
        elif n_free[j]:status="heldout_free_only"
        elif n_support[j]:status="heldout_surface_only"
        else:status="heldout_inconclusive"
        img={}
        for i,v in evidence.items():
            img[i]=dict(state=CATEGORIES[v["state"][j]],uv=v["uv"][j].tolist(),
                z_mm=finite(v["predicted_mm"][j]),front_mm=finite(v["first_hit_mm"][j]),
                residual_mm=finite(v["signed_residual_mm"][j]),range_3x3_mm=finite(v["local_depth_range_mm"][j]))
        details.append(dict(grid_xy=cells[j].tolist(),xyz_reference_m=X.tolist(),heldout_state=status,
           input_all_behind=bool(fully[j]) if fully is not None else None,camera_evidence=img))
    certified=None
    if gt is not None:
        valid=np.isfinite(gt);prediction=np.full(len(xy),np.nan)
        eligible=clean&fully
        prediction[ids[eligible]]=points[eligible,2]
        correct=valid&(np.abs(gt-prediction)<=MARGIN)
        certified=dict(audited_gt_cells=int(valid.sum()),recovered_gt_cells=int(correct.sum()),
            recall=float(correct.sum()/valid.sum()) if valid.any() else None,
            recovered_xy_m2=float(correct.sum()*cell_area),audited_xy_m2=float(valid.sum()*cell_area))
    return dict(submitted=n,cell_xy_area_m2=cell_area,by_camera=counts,by_cell=counts_by_cell,
                restricted_hidden_recall=certified),details


def main():
    from .replay_geometry import event
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","geometry","truth-root","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--scans",type=int,nargs="+",choices=SCANS,default=SCANS)
    p.add_argument("--entries",nargs="+",choices=ENTRIES,default=ENTRIES)
    p.add_argument("--motions",nargs="+",choices=MOTIONS,default=MOTIONS)
    p.add_argument("--readers",nargs="+",choices=READERS,default=READERS)
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--expect-cells",type=int,help="Verify one predeclared unit's submitted count")
    args=p.parse_args();args.out=args.out.resolve();args.geometry=args.geometry.resolve()
    if args.out==args.geometry or args.geometry in args.out.parents:
        p.error("Place independent scores outside the frozen geometry directory")
    if args.expect_cells is not None and any(len(x)!=1 for x in (args.scans,args.entries,args.motions,args.readers)):
        p.error("--expect-cells applies to one explicit unit")
    args.out.mkdir(parents=True,exist_ok=True)
    summary=[];pending=[]
    code_hash=hashlib.sha256((sha(__file__)+sha(verified_visibility.__file__)).encode()).hexdigest()
    for scan in args.scans:
        name=f"scan{scan}"; checked=[]
        for entry in args.entries:
            for motion in args.motions:
                for reader in args.readers:
                    rel=Path(name)/entry/f"seed{args.seed}"/motion/reader
                    old=freeze(args.geometry/rel,name,entry,motion,reader,args.seed)
                    if old is None:
                        pending.append(str(rel));continue
                    if args.expect_cells is not None and old["hidden_cells"]!=args.expect_cells:
                        raise ValueError(f"Expected {args.expect_cells}, found {old['hidden_cells']} cells in {rel}")
                    checked.append((rel,old))
        if not checked:
            if args.expect_cells is not None:
                raise FileNotFoundError("The requested unit has no frozen receipt")
            continue
        # Snapshot the frozen outputs before loading any side-camera depth.
        freeze_id=hashlib.sha256(json.dumps([old for _,old in checked],sort_keys=True).encode()).hexdigest()[:16]
        atomic_json(args.out/name/f"frozen-before-{freeze_id}.json",dict(units=[old for _,old in checked]))
        manifest=args.truth_root/name/"truth.json"
        truth_hash=sha(manifest)
        assets=argparse.Namespace(assets=args.assets,reference=name,raw_scan=None,truth=manifest,reference_pfm=None)
        views=None;registration=None;gt_cache={}
        for rel,old in checked:
            parent=Path(old["folder"]);initial=load_npz(parent/"initial-and-targets.npz")
            if views is None:
                views,held=verified_visibility.depth_views(assets,initial)
                if len(held)!=4 or set(held)!=set(HELD):
                    raise ValueError("Require all four independent side views")
                registration=alignment(args,scan,views)
                atomic_json(args.out/name/f"alignment-{truth_hash[:16]}.json",registration)
            # Different camera/crop configurations must not silently share the first unit's PFM mapping.
            for j,i in enumerate((25,22,28)):
                if i in views and (not np.allclose(views[i][0],initial["K"][j],atol=.005)
                                   or not np.allclose(views[i][1],initial["w2c"][j],atol=1e-5)):
                    raise ValueError("Distinct input calibration inside one scan")
            box=initial["hidden_box"]; bkey=box.tobytes()
            if bkey not in gt_cache:
                gt_cache[bkey]=confirmed_grid(box,views)
            pred=load_npz(parent/"prediction.npz");points=pred["hidden_xyz"]
            if len(points)!=old["hidden_cells"] or not np.isfinite(points).all():
                raise ValueError("Submitted cells differ from recorded geometry")
            unit_hash=old["files"]["geometry-complete.json"]
            dst=args.out/rel/(truth_hash[:12]+"-"+unit_hash[:12]+"-"+code_hash[:8])
            dst.mkdir(exist_ok=True,parents=True)
            event(dst,"start",frozen=unit_hash)
            stats,details=evaluate_cells(points,box,views,gt_cache[bkey])
            atomic_json(dst/"cells.json",dict(independent_cameras=HELD,input_cameras=INPUTS,
                  tolerance_mm=5.,rule="3x3 finite positive depths, max range 10 mm; behind is occluded, not empty",
                  rows=details))
            after={f:sha(parent/f) for f in old["files"]}
            if after!=old["files"] or sha(manifest)!=truth_hash:
                raise ValueError("Frozen input or depth manifest changed while scoring")
            c=stats["by_cell"];rec=stats["restricted_hidden_recall"]
            qualified=dict(supported_and_behind_all_three=c["supported_and_behind_all_three"],
                           restricted_hidden_recall=rec) if registration["status"]=="verified" else None
            record=dict(unit=str(rel),truth_manifest=str(manifest.resolve()),truth_sha256=truth_hash,
                code_sha256=code_hash,source_before=old["files"],source_after=after,
                weak_points=old["weak_points"],hidden_proposals=old["hidden_proposals"],frame_sha256=old["frame_sha256"],
                registration_status=registration["status"],qualified_confirmation=qualified,results=stats,cells=str(dst/"cells.json"),
                cells_sha256=sha(dst/"cells.json"),scope="Local XY cell centres, DTU cropped depth with 5 mm tolerance; no full-scene mesh score")
            atomic_json(dst/"results.json",record)
            event(dst,"complete",score_sha256=sha(dst/"results.json"))
            summary.append(dict(unit=str(rel),submitted=len(points),source_points=old["hidden_proposals"],
               source_sha256=unit_hash,truth_sha256=truth_hash,registration=registration["status"],cells=c,
               restricted_hidden_recall=rec,qualified_confirmation=qualified,result=str(dst/"results.json")))
            print(str(rel),f'tracks={old["hidden_proposals"]} cells={len(points)}',
                  f'supported={c["heldout_surface_only"]} free={c["heldout_free_only"]}',
                  f'conflict={c["heldout_surface_free_conflict"]} inconclusive={c["heldout_inconclusive"]}',
                  f'all3_behind_and_side_support={c["supported_and_behind_all_three"]} restricted={rec} registration={registration["status"]}',flush=True)
    tag=hashlib.sha256(json.dumps([list(args.scans),list(args.entries),list(args.motions),
                                  list(args.readers),args.seed],sort_keys=True).encode()).hexdigest()[:12]
    atomic_json(args.out/f"summary-{tag}.json",dict(units=summary,missing_frozen_units=pending,
        completed=len(summary),expected=len(summary)+len(pending),tolerance_mm=5.,code_sha256=code_hash))


if __name__=="__main__":
    main()
