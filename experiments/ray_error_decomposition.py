"""Decompose frozen camera-25 first-hit errors; the full-scan DTU metric has a different sample space."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from . import round2_results as results


PAIRS=(("shared_native","full_spatial"),("full_spatial","full_selected"),
       ("shared_native","depth_spatial"),("depth_spatial","depth_selected"),
       ("depth_spatial","full_spatial"),("depth_selected","full_selected"))
THRESHOLDS=(5,20)
SHAPE=(256,256)


def count(mask):
    return int(np.count_nonzero(mask))


def mean(a):
    return float(a.mean()) if a.size else None


def frac(n,d):
    return n/d if d else None


def distribution(signed):
    absolute=np.abs(signed)
    n=len(signed)
    quantiles=np.percentile(absolute,[50,90,95,99]).tolist() if n else [None]*4
    return dict(n=n,mae_mm=mean(absolute),signed_mean_mm=mean(signed),p50_90_95_99_mm=quantiles,
                tail={str(t):dict(abs_gt=count(absolute>t),nearer_than_gt=count(signed < -t),
                                 farther_than_gt=count(signed>t),denominator=n) for t in THRESHOLDS})


def validate_hits(x):
    x=np.asarray(x)
    if not np.issubdtype(x.dtype,np.floating) or np.isinf(x).any() or (x[np.isfinite(x)]<=0).any():
        raise ValueError("First-hit maps must contain positive metric depths or NaN")
    return x.astype(np.float64)


def masks(ref):
    spatial=np.asarray(ref["spatial"])
    anchor=np.asarray(ref["anchor"])
    if (anchor.shape!=spatial.shape or not np.isin(anchor,[0,1]).all()
            or not np.isfinite(spatial).all() or spatial.min()<=0):
        raise ValueError("Invalid original anchor or spatial reference depths")
    anchor=anchor.astype(bool)
    all_pixels=np.ones_like(anchor)
    layers={"all":all_pixels,"original_anchor":anchor}
    if "selected" not in ref:
        layers["other_nonanchor"]=~anchor
        return layers
    selected=np.asarray(ref["selected"])
    if selected.shape!=spatial.shape or not np.isfinite(selected).all() or selected.min()<=0:
        raise ValueError("Invalid 9-window selected depths")
    replaced=selected!=spatial
    if (replaced & anchor).any():
        raise ValueError("Selected reference changed a protected original anchor")
    layers.update(nine_window_replaced=replaced,other_nonanchor=~anchor & ~replaced)
    if "joint" in ref:
        joint=np.asarray(ref["joint"])
        if joint.shape!=spatial.shape or not np.isfinite(joint).all() or joint.min()<=0:
            raise ValueError("Invalid joint candidate depths")
        eligible=(joint!=spatial)&~anchor
        if (replaced & ~eligible).any() or (selected[replaced]!=joint[replaced]).any():
            raise ValueError("Replacement does not select the recorded joint proposal")
        # These two finer strata partition other_nonanchor and overlap that parent.
        layers["other_eligible_unreplaced"]=eligible & ~replaced
        layers["other_no_alternative"]=~anchor & ~eligible
    return layers


def decompose(gt,am,bm,region):
    valid=np.isfinite(gt)&(gt>0)&region
    ah=valid & np.isfinite(am)
    bh=valid & np.isfinite(bm)
    common=ah & bh
    gained=bh & ~ah
    lost=ah & ~bh
    n,na,nb,c,g,l=map(count,(valid,ah,bh,common,gained,lost))
    sa,sb=1000.*am-gt,1000.*bm-gt
    ea,eb=np.abs(sa[common]),np.abs(sb[common])
    delta=eb-ea
    stats_a=distribution(sa[ah])
    stats_b=distribution(sb[bh])
    gained_stats=distribution(sb[gained])
    lost_stats=distribution(sa[lost])
    dc=mean(delta)
    observed=mean(np.abs(sb[bh]))-mean(np.abs(sa[ah])) if na and nb else None
    account=dict(observed_hit_mae_delta_mm=observed,common_geometry_component_mm=dc,
                 gained_composition_component_mm=None,lost_composition_component_mm=None,
                 coverage_composition_total_mm=None,closure_residual_mm=None)
    if c:
        gain=g/nb*(gained_stats["mae_mm"]-mean(eb)) if g else 0.
        loss=-l/na*(lost_stats["mae_mm"]-mean(ea)) if l else 0.
        residue=observed-(dc+gain+loss)
        if not np.isclose(residue,0,atol=max(1.e-8,abs(observed)*1.e-10),rtol=0):
            raise ValueError("Inconsistent disjoint-support MAE decomposition")
        account.update(gained_composition_component_mm=gain,lost_composition_component_mm=loss,
                       coverage_composition_total_mm=gain+loss,closure_residual_mm=residue)
    transitions={}
    for t in THRESHOLDS:
        was=ea>t
        now=eb>t
        transitions[str(t)]=dict(denominator=c,before_gt=count(was),after_gt=count(now),
            newly_exceeds=count(~was & now),rescued=count(was & ~now),persistently_exceeds=count(was & now),
            newly_exceeds_at_risk=c-count(was),rescue_at_risk=count(was),
            neither_exceeds=count(~was & ~now),abs_error_improved_by_gt=count(delta < -t),
            abs_error_worsened_by_gt=count(delta>t))
    return dict(region_pixels=count(region),valid_gt=n,invalid_gt=count(region)-n,hits_before=na,hits_after=nb,
                common=c,gained=g,lost=l,neither=n-c-g-l,coverage_before=frac(na,n),coverage_after=frac(nb,n),
                coverage_delta=frac(g-l,n),coverage_denominator=n,before=stats_a,after=stats_b,
                gained_after=gained_stats,lost_before=lost_stats,
                common_error=dict(denominator=c,before=distribution(sa[common]),after=distribution(sb[common]),
                    improved=count(delta<0),worsened=count(delta>0),equal=count(delta==0),
                    first_hit_depth_changed=count(am[common]!=bm[common]),thresholds_mm=transitions),
                mae_accounting=account)


def anchored_hits(ref,hits,gt):
    anchor=np.asarray(ref["anchor"],bool)
    valid=anchor & np.isfinite(gt) & (gt>0)
    source=np.asarray(ref["spatial"],float)
    present=valid & np.isfinite(hits)
    return dict(original_anchor_pixels=count(anchor),valid_gt_anchor_pixels=count(valid),
                missing_hit=count(valid & ~present),hit_error_to_original_anchor=distribution(
                    1000*(hits[present]-source[present])))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    content=results.encode(obj)
    if path.exists() and path.read_bytes()==content:
        return
    with NamedTemporaryFile(dir=path.parent,prefix=path.name+".partial-",delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def verified_source(run,relative,expected):
    for rel in relative:
        path=run/rel
        if path.is_file():
            if sha(path)!=expected:
                raise ValueError(f"Immutable input differs from renderer receipt: {rel}")
            return path,rel
    raise FileNotFoundError(relative[0])


def scan_stage(run,scan,stage):
    # Reuse the exact center-crop pixel rule and DTU metadata/CRC checks of the source evaluator.
    from . import audit, dtu
    src=results.Sources(run)
    site=results.site(scan)
    viz=f"{site}/metrics/{stage}/visible"
    receipt=src.read(viz+"/metrics.json")
    if receipt is None:
        return dict(status="pending",waiting_for=viz+"/metrics.json")
    summary=results.read_visible(src,scan,stage)
    arrays_path,arrays_rel=verified_source(run,[viz+"/first_hits.npz"],receipt["first_hits_sha"])
    ref_path,ref_rel=verified_source(run,[f"{base}/runs/matcha-views/scan{scan}/ref25/camera25.npz"
                                         for base in ("e2-surface-v2","e2")],receipt["source_sha"])
    pfm,pfm_rel=verified_source(run,[f"{base}/data/audit/scan{scan}_25.pfm" for base in ("e2-surface-v2","e2")],receipt["gt_sha"])
    if dtu.verify_truth(pfm,scan)!=receipt["gt_sha"]:
        raise ValueError("Official PFM receipt differs")
    gt,_=audit.read_depth(pfm)
    gt=gt.astype(np.float64)
    with np.load(ref_path,allow_pickle=False) as data:
        ref={k:data[k] for k in data.files}
    if gt.shape!=SHAPE or ref["spatial"].shape!=SHAPE or list(ref["view_ids"])!=[25,22,28]:
        raise ValueError("Incorrect camera, view order or reference size")
    strata=masks(ref)
    with np.load(arrays_path,allow_pickle=False) as data:
        if set(data.files)!=set(receipt["meshes"]):
            raise ValueError("Rendered array names differ from mesh fingerprints")
        hits={g:validate_hits(data[g]) for g in data.files}
    valid=np.isfinite(gt) & (gt>0)
    n=count(valid)
    scans={}
    for g,x in hits.items():
        check=summary["groups"][g]
        if x.shape!=gt.shape or check["valid_reference"]!=n or check["hit_reference"]!=count(valid & np.isfinite(x)):
            raise ValueError(f"Reference/hit denominators differ for {g}")
        row=results.read_mesh(src,scan,stage,g)
        if row.get("status")=="scored" and row["mesh_sha256"]!=receipt["meshes"][g]:
            raise ValueError(f"Full scan and camera-25 render use different mesh: {g}")
        scans[g]=row
    pairs={}
    for start,end in PAIRS:
        name=end+"_minus_"+start
        if start not in hits or end not in hits:
            pairs[name]=dict(status="pending",missing=[g for g in (start,end) if g not in hits])
            continue
        a,b=scans[start],scans[end]
        scanner=None
        if a["status"]==b["status"]=="scored":
            if a["evaluation_sha256"]!=b["evaluation_sha256"]:
                raise ValueError(f"Incompatible benchmark score inputs for {name}")
            scanner={k:b[k]-a[k] for k in results.FIELDS}
        pairs[name]=dict(status="scored",before=start,after=end,full_scan_delta_mm=scanner,
                         regions={k:decompose(gt,hits[start],hits[end],region) for k,region in strata.items()})
    references={arrays_rel:receipt["first_hits_sha"],ref_rel:receipt["source_sha"],pfm_rel:receipt["gt_sha"],
                pfm_rel+".json":sha(Path(str(pfm)+".json"))}
    for key in ("protocol.json","gaussian_budget.json"):
        rel="e2-surface-v2/runs/round2_matcha_camera_v2/"+key
        src.read(rel)
    references.update({p:v["sha256"] for p,v in src.hashes.items()})
    return dict(status="scored",scan=scan,stage=stage,source_sha256=references,visible_receipt=viz+"/metrics.json",
                source_meshes=receipt["meshes"],scanner_scores=scans,pairs=pairs,
                original_anchor_by_group={g:anchored_hits(ref,x,gt) for g,x in hits.items()},
                mask_note="all is the valid-PFM parent; original_anchor, nine_window_replaced (if available), and other_nonanchor partition it. The two other_* subregions subdivide other_nonanchor.",
                implementation_sha256=sha(Path(__file__)))


def paths_for_watch(run,scan,stage):
    site=results.site(scan)
    paths={f"{site}/metrics/{stage}/visible/"+k for k in ("first_hits.npz","metrics.json")}
    for base in ("e2-surface-v2","e2"):
        paths.add(f"{base}/runs/matcha-views/scan{scan}/ref25/camera25.npz")
        for ext in ("pfm","pfm.json"):
            paths.add(f"{base}/data/audit/scan{scan}_25.{ext}")
    for g in results.GROUPS:
        actual,roots,scores=results.mesh_paths(scan,stage,g)
        paths.update(scores)
        for root in roots:
            paths.add(f"{root}/final_meshes/{actual}/round2-mesh.json" if stage=="final"
                      else f"{root}/initial_meshes/{actual}.json")
            if stage=="initial":
                paths.add(f"{root}/metrics/initial/{actual}/initial-source.json")
    paths.update("e2-surface-v2/runs/round2_matcha_camera_v2/"+k for k in ("protocol.json","gaussian_budget.json"))
    signature=[]
    for path in sorted(paths):
        try:
            s=(run/path).stat()
            signature.append((path,s.st_mtime_ns,s.st_size,s.st_ino))
        except FileNotFoundError:
            signature.append((path,None))
    return signature


def observation(row):
    z=row["regions"]["all"]
    td=z["common_error"]["thresholds_mm"]
    return dict(full_scan_delta_mm=row["full_scan_delta_mm"],visible_gt=z["valid_gt"],
                common=z["common"],gained=z["gained"],lost=z["lost"],common_changed=z["common_error"]["first_hit_depth_changed"],
                added_20mm=td["20"]["newly_exceeds"],rescued_20mm=td["20"]["rescued"],
                **z["mae_accounting"])


def store_unit(out,label,data):
    if data["status"]=="scored":
        content=results.encode(data)
        fingerprint=hashlib.sha256(content).hexdigest()
        unit=out/label/(fingerprint+".json")
        put(unit,data)
        entry=dict(status="scored",source=unit.relative_to(out).as_posix(),sha256=fingerprint,
            pairs={k:(observation(v) if v["status"]=="scored" else v) for k,v in data["pairs"].items()})
    else:
        entry=data
    put(out/label/"latest.json",entry)


def report(out):
    scans,stages=results.SCANS,results.STAGES
    compact={}
    for s in scans:
        for stage in stages:
            label=f"scan{s}/{stage}"
            path=out/label/"latest.json"
            compact[label]=json.loads(path.read_bytes()) if path.exists() else dict(status="pending")
    stats={}
    for stage in stages:
        stats[stage]={}
        for a,b in PAIRS:
            key=b+"_minus_"+a
            eligible={}
            for s in scans:
                unit=compact.get(f"scan{s}/{stage}",{}).get("pairs",{}).get(key,{})
                if "common" in unit:
                    eligible[str(s)]=unit
            stats[stage][key]=dict(n=len(eligible),missing_requested=[s for s in scans if str(s) not in eligible],
                by_quantity={q:results.summarize({s:r[q] for s,r in eligible.items() if r[q] is not None}) for q in
                    ("observed_hit_mae_delta_mm","common_geometry_component_mm","coverage_composition_total_mm",
                     "gained_composition_component_mm","lost_composition_component_mm")})
    saved=dict(expected_scans=list(scans),expected_stages=list(stages),units=compact,macro=stats,
        units_of_depth="Input first hits in metres, PFM and reported errors in millimetres",
        scope="Camera-25 GT-valid central 256-square only. Whole-scan bidirectional DTU distances sample distinct surfaces; a causal coverage-only account of those distances is not identified.",
        accounting="Delta MAE on each method's hits = change on common rays + gain_fraction_after*(added_MAE-common_after_MAE) - lost_fraction_before*(lost_MAE-common_before_MAE). Undefined if no shared hits.",
        strata="Main strata partition the valid-PFM support. Eligible-unreplaced and no-alternative are optional children of other_nonanchor.",
        completed=sum(x["status"]=="scored" for x in compact.values()))
    put(out/"summary.json",saved)
    return saved


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("metrics/ray-error-decomposition-v1"))
    p.add_argument("--scans",nargs="+",type=int,choices=results.SCANS,default=results.SCANS)
    p.add_argument("--stages",nargs="+",choices=results.STAGES,default=results.STAGES)
    p.add_argument("--poll-seconds",type=float,default=0,
                   help="Positive interval follows new first-hit and scanner score receipts")
    a=p.parse_args()
    run=a.run.resolve(strict=True)
    out=(run/a.out).resolve()
    if run not in out.parents or a.poll_seconds<0:
        p.error("Output must be below the job root and polling interval nonnegative")
    a.scans=list(dict.fromkeys(a.scans))
    a.stages=list(dict.fromkeys(a.stages))
    out.mkdir(parents=True,exist_ok=True)
    signatures={}
    records={}
    while True:
        changed=False
        for scan in a.scans:
            for stage in a.stages:
                label=f"scan{scan}/{stage}"
                sig=paths_for_watch(run,scan,stage)
                if signatures.get(label)==sig:
                    continue
                try:
                    data=scan_stage(run,scan,stage)
                except FileNotFoundError as exc:
                    data=dict(status="pending",waiting_for=str(exc).replace(str(run)+os.sep,""))
                except (ValueError,KeyError,OSError,TypeError,IndexError) as exc:
                    data=dict(status="invalid",error=type(exc).__name__,detail=str(exc).replace(str(run)+os.sep,""))
                    error_id=hashlib.sha256(results.encode(data)).hexdigest()[:20]
                    put(out/label/("error-"+error_id+".json"),data)
                signatures[label]=sig
                records[label]=data
                changed=True
                print(json.dumps(dict(unit=label,status=data["status"],detail=data.get("detail"))),flush=True)
                # Keep previously evaluated scenes/stages accessible to subset invocations.
                store_unit(out,label,data)
        if changed:
            with results.lock_report(out/"summary.lock"):
                report(out)
        complete=all(row.get("status")=="scored" and all(
            p.get("status")=="scored" and p["full_scan_delta_mm"] is not None for p in row["pairs"].values())
            for row in records.values())
        if not a.poll_seconds or complete:
            break
        time.sleep(a.poll_seconds)
    if any(d["status"]=="invalid" for d in records.values()):
        raise SystemExit(1)


if __name__=="__main__":
    main()
