"""Report completed camera calls, geometry updates and calibrated controls from their receipts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile


SCENES=("controlled","scan24","scan37","scan40","scan106")
ENTRIES=("official","adapter","adapter-caption")
MOTIONS=("stationary","positive","negative")
READERS=("chain","direct","learned","refined")


def fingerprint(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path,expected=None):
    raw=path.read_bytes()
    if expected and hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("Hash mismatch: "+str(path))
    return json.loads(raw)


def check_products(base,outputs):
    for name,digest in outputs.items():
        if Path(name).name!=name or fingerprint(base/name)!=digest:
            raise ValueError(f"Invalid product {base}/{name}")


def attempts_without_receipt(folders):
    notes=[]
    for folder in folders:
        events=folder/"events.jsonl"
        if not events.is_file():
            continue
        with events.open("rb") as f:
            f.seek(0,os.SEEK_END)
            f.seek(max(0,f.tell()-8192))
            lines=f.read().splitlines()
        for line in reversed(lines):
            try:
                last=json.loads(line)
            except (ValueError,UnicodeDecodeError):
                continue
            notes.append(dict(path=str(events),last_stage=last.get("stage"),time=last.get("time"),
                              error=last.get("error")))
            break
    if not notes:
        return None,[]
    if all(n["last_stage"] in ("failed","failure") for n in notes):
        return "failed",notes
    return "started_without_receipt",notes


def posed(direction):
    frames=direction["rows"]
    x=[f["estimated_mm"][0] for f in frames if f["estimated_mm"] is not None]
    if len(x)!=direction["valid"] or len(frames)!=direction["frames"] or any(not math.isfinite(v) for v in x):
        raise ValueError("Inconsistent pose denominator")
    last=frames[-1]["estimated_mm"] if frames else None
    return {k:v for k,v in direction.items() if k!="rows"} | dict(
        median_x_mm=median(x) if x else None, endpoint_x_mm=last[0] if last else None,
        requested_endpoint_x_mm=frames[-1]["expected_mm"][0] if frames else None)


def interface_unit(folder,scene,entry,motion,seed,deep):
    receipt=folder/"complete.json"
    if not receipt.exists():
        return None
    done=read(receipt); ident=done["identity"]
    if (ident["reference"],ident["entry"],ident["motion"],ident["seed"])!=(scene,entry,motion,seed):
        raise ValueError("Interface identity mismatch at "+str(folder))
    meta=read(folder/"metrics.json",done["metrics"])
    generated=read(folder/"generated.json",done["generated"])
    attempt=generated["folder"]
    if Path(attempt).name!=attempt:
        raise ValueError("Unsafe attempt path in receipt")
    target=folder/attempt
    generation=read(target/"generation.json",generated["generation_sha256"])
    if generation.get("status")!="complete" or generation["frames_sha256"]!=meta["frame_digest"]:
        raise ValueError("Frame fingerprint mismatch at "+str(folder))
    if deep:
        check_products(target,{"conditioned.npz":generated["conditioned_sha256"],
                               "conditioning.json":generated["caption_sha256"]})
        check_products(target,{f"{k}-anchors.npz":v for k,v in done["anchor_files"].items()})
    readers={}
    for k,r in meta["readers"].items():
        frames=[dict(estimated_mm=f["recovered_center_mm"], expected_mm=f["requested_center_mm"])
                for f in r["frames"]]
        readers[k]=posed(dict(rows=frames,frames=meta["n_frames"],valid=r["valid"],
                             max_absolute_displacement_mm=r.get("max_displacement_mm")))
    return dict(source=str(folder),generated_sha256=done["generated"],frame_sha256=meta["frame_digest"],
        reference_sha256=ident["reference_sha256"],readers=readers,frames=meta["n_frames"],
        requested_endpoint_x_m=meta["applied_motion_x_m"][-1],intrinsics=meta["model_input_K"])


def score_variants(folder,receipt,control):
    variants=[]
    for file in sorted(folder.glob("scores-*.json")):
        data=read(file)
        if data["frozen" if control else "frozen_geometry"]!=receipt:
            raise ValueError("Score does not refer to its frozen geometry: "+str(file))
        s=data["scores"]; checksum=fingerprint(file)
        if "card" in s:
            active={}
            for label in ("card","empty"):
                w,h=s[label]["weak"],s[label]["hidden"]
                active[label]=dict(weak_valid=w["paired_pixels"],weak_before_mm=w["mae_before_mm"],
                    weak_after_mm=w["mae_after_mm"],weak_better_m2=w["projected_area_improved_m2"],
                    weak_worse_m2=w["projected_area_harmed_m2"],hidden_recovered_m2=h["recovered_m2"],
                    hidden_false_m2=h["false_m2"],hidden_recall=h["recall"])
            variants.append(dict(path=str(file),sha256=checksum,scope="paired_analytic_worlds",
                                 worlds=active,coverage=["paired"]))
            continue
        weak=s.get("weak") or {}
        valid=weak.get("valid",0)
        hidden=s["proposed_cells"]
        if sum(hidden[k] for k in ("surface_supported","verified_free","unverified","conflicting"))!=hidden["total"]:
            raise ValueError("Hidden proposal partition does not sum to total")
        variants.append(dict(path=str(file),sha256=checksum,scope=s["scope"],
            coverage=[f"depth:{i}" for i in s["camera_ids"]]+[f"held:{i}" for i in s["held_out"]],
            weak_valid=valid,weak_before_mm=weak.get("mae_before_mm"),weak_after_mm=weak.get("mae_after_mm"),
            weak_better_m2=weak.get("better_m2") if valid else None,
            weak_worse_m2=weak.get("worse_m2") if valid else None,
            verified_free_m2=(hidden["verified_free_xy_area_m2"] if s["camera_ids"] else None),
            supported_proposed_cells=hidden["surface_supported"],unverified_proposed_cells=hidden["unverified"],
            conflicting_proposed_cells=hidden["conflicting"],covered_hidden_cells=s["covered_heldout_hidden_cells"],
            hidden_recall=s["hidden_recall"],tolerance_m=s["depth_tolerance_m"]))
    # Multiple retained scores may cover different sets of views. Pick only an
    # unambiguous superset; otherwise publish all variants without ranking them.
    best=[v for v in variants if all(set(q["coverage"]).issubset(v["coverage"]) for q in variants)]
    return variants,best[0] if len(best)==1 else None


def evidence(score):
    if score is None:
        return None
    if "worlds" in score:
        return {name:dict(weak_better=(w["weak_better_m2"] or 0)>0 if w["weak_valid"] else None,
                         weak_worse=(w["weak_worse_m2"] or 0)>0 if w["weak_valid"] else None,
                         hidden_hit=(w["hidden_recovered_m2"]>0) if name=="card" else None,
                         hidden_false=w["hidden_false_m2"]>0) for name,w in score["worlds"].items()}
    def positive(k):
        return score[k]>0 if score[k] is not None else None
    return dict(weak_better=positive("weak_better_m2"),weak_worse=positive("weak_worse_m2"),
                heldout_hidden_hit=positive("hidden_recall"),verified_free_space_error=positive("verified_free_m2"))


def geometry_unit(folder,control,interfaces,deep,key):
    receipt=folder/("frozen.json" if control else "geometry-complete.json")
    if not receipt.exists():
        return None
    done=read(receipt); digest=fingerprint(receipt)
    manifest=read((folder.parent if control else folder)/"manifest.json",done["manifest"])
    geo=read(folder/"geometry.json",done["outputs"]["geometry.json"])
    if deep:
        check_products(folder,done["outputs"])
    if geo["reader"]!=key["reader"]:
        raise ValueError("Reader identity mismatch")
    if control:
        if tuple(geo["cameras"])!=tuple(key["cameras"]) or tuple(manifest["camera_ids"])!=tuple(key["cameras"]):
            raise ValueError("Control camera identity mismatch")
    else:
        if any(geo[f]!=key[f] for f in ("reader","entry","motion","reference")) or manifest["seed"]!=key["seed"]:
            raise ValueError("Geometry identity mismatch")
        if geo["framehash"]!=manifest["frames"]:
            raise ValueError("Geometry/manifest pixel digest mismatch")
        matching=[r for r in interfaces if r["generated_sha256"]==manifest["generated"]
                  and r["frame_sha256"]==geo["framehash"]]
        if not matching:
            raise ValueError("No matching upstream interface receipt in supplied directories")
    scores,selected=score_variants(folder,digest,control)
    readout=geo["direction"]; actions=geo["actions"]; protected=geo["protected"]
    diagnostics=read(folder/"diagnostics.json",done["outputs"]["diagnostics.json"])
    diag=diagnostics["read" if control else "readout"]
    good=sum(f["reason"]=="ok" for f in diag["frame_checks"])
    if good!=readout["valid"] or len(diag["frame_checks"])!=readout["frames"]:
        raise ValueError("Geometry frame audit and pose counts disagree")
    hits=protected["first_hit_by_input_view"]
    rejected=Counter(f["reason"] for f in diag["frame_checks"])
    weak_points=geo["weak_points"]; hidden=geo["hidden_cells"]; proposals=geo["hidden_proposals"]
    if hidden!=actions["hidden_cells"] or weak_points!=diag["weak_points"] or proposals!=diag["hidden_proposals"]:
        raise ValueError("Geometry and surface action counts disagree")
    weak=actions["weak_action"]
    target_fail=geo.get("triangle_rejections")
    if target_fail is None:
        traces=diag.get("target_tracks",[])
        target_fail={k:dict(Counter(v["reason"] for v in traces if v["kind"]==k)) for k in ("weak","hidden")}
    return dict(status="scored" if scores else "geometry_frozen",receipt=str(receipt),receipt_sha256=digest,
        input_source=geo.get("source_type"),frame_sha256=geo.get("framehash"),pose=posed(readout),
        geometry_scope="calibrated_control" if control else "generated_frames",
        known_side_frames_sufficient=geo.get("feasible_frame_count") if control else None,
        anchor_decisions=dict(rejected),target_triangulation=target_fail,
        pose_gate_passed=(readout["valid"]>=3),weak_fit_count_reached=(weak_points>=5),
        weak_seeds=diag["targets"],weak_triangulated=weak_points,weak_action=weak,weak_reason=actions["weak_reason"],
        weak_accepted=(weak in ("near","far")),weak_changed_fraction=1-protected["weak_abstained_fraction"],
        hidden_track_seeds=diag.get("discovery",{}).get("seeds",0),hidden_proposals=proposals,
        hidden_cells=hidden,hidden_accepted=(hidden>0),any_write=(weak in ("near","far") or hidden>0),
        protected_depth_changed_m2=protected["protected_changed_m2"],
        conflicted_anchor_rays=sum(v["newly_occluded"] for v in hits),
        checked_anchor_rays=sum(v["visible_anchor_rays"] for v in hits),
        first_pose_difference_from_interface=geo.get("first_pose_difference_from_interface"),
        score_selection=("single_or_unique_maximum_coverage" if selected else "ambiguous" if scores else "missing"),
        selected_score=selected["path"] if selected else None,score_variants=scores,measured_nonzero=evidence(selected))


def group(rows):
    complete=[r for r in rows if r.get("status") in ("scored","geometry_frozen")]
    scores=[r for r in complete if r["status"]=="scored"]
    invalid=[r for r in rows if r.get("status")=="invalid"]
    failed=[r for r in rows if r.get("status") in ("geometry_failed","interface_failed","control_failed")]
    clips={r["frame_sha256"] for r in complete if r["frame_sha256"]}
    return dict(expected_units=len(rows),geometry_finished=len(complete),scored=len(scores),
        invalid=len(invalid),failed=len(failed),pending=len(rows)-len(complete)-len(invalid)-len(failed),
        valid_pose_positions=sum(r["pose"]["valid"] for r in complete),
        evaluated_pose_positions=sum(r["pose"]["frames"] for r in complete),
        weak_points=sum(r["weak_triangulated"] for r in complete),weak_accepts=sum(r["weak_accepted"] for r in complete),
        hidden_proposals=sum(r["hidden_proposals"] for r in complete),hidden_cells=sum(r["hidden_cells"] for r in complete),
        any_write_units=sum(r["any_write"] for r in complete),
        unique_clip_content_among_finished=len(clips))


def nonzero_text(row):
    data=row.get("measured_nonzero")
    if data is None:
        return "NA"
    def show(d):
        known=[name for name,value in d.items() if value is not None]
        if not known:
            return "NA"
        yes=[name for name in known if d[name]]
        return ("+".join(yes) if yes else "0")+f"({len(known)} checked)"
    if "card" in data:
        return "card="+show(data["card"])+",empty="+show(data["empty"])
    return show(data)


def aggregate(args):
    interfaces=args.interfaces or [args.metrics/"interface-dev",args.metrics/"interface-v2"]
    geometries=args.geometries or [args.metrics/"interface-geometry-dev"]
    controls=args.controls or [args.metrics/"side-controls"]
    report=dict(time=datetime.now(timezone.utc).isoformat(),seed=args.seed,deep_verify=args.deep_verify,
      verification="Digest-verified JSON results and upstream generation identities. Deep verification adds persisted artifact files in receipts. PNG stacks are not decoded by this reporter.",
      expected=dict(scenes=args.scenes,entries=args.entries,motions=args.motions,readers=args.readers),
      scope="Each pose/weak/hidden sum counts reader-by-clip evaluations; scene count and generated calls are separate.",
      interfaces=[],units=[],controls=[],groups=[],control_groups=[],errors=[])
    for scene,entry in product(args.scenes,args.entries):
        units=[];n_start=len(report["interfaces"])
        for motion in args.motions:
            key=dict(reference=scene,entry=entry,motion=motion,seed=args.seed)
            path=Path(scene)/entry/f"seed{args.seed}"/motion
            sources=[]
            for root in interfaces:
                try:
                    src=interface_unit(root/path,scene,entry,motion,args.seed,args.deep_verify)
                    if src:
                        sources.append(src)
                except (ValueError,OSError,KeyError,TypeError,IndexError) as err:
                    report["errors"].append(dict(path=str(root/path),error=str(err)))
            attempt_state,attempts=attempts_without_receipt([root/path for root in interfaces]) if not sources else (None,[])
            report["interfaces"].append(dict(**key,available=bool(sources),alternatives=sources,
                status="complete" if sources else attempt_state or "pending",attempts=attempts))
            for reader in args.readers:
                unit=dict(**key,reader=reader);matches=[]
                try:
                    for root in geometries:
                        candidate=geometry_unit(root/path/reader,False,sources,args.deep_verify,unit)
                        if candidate:
                            matches.append(candidate)
                    if len({m["receipt_sha256"] for m in matches})>1:
                        raise ValueError("Different complete geometries for the same unit")
                    if matches:
                        unit.update(matches[0])
                    else:
                        state,notes=attempts_without_receipt([root/path/reader for root in geometries])
                        if state:
                            unit.update(status="geometry_"+state,attempts=notes)
                        elif not sources and attempt_state:
                            unit.update(status="interface_"+attempt_state,attempts=attempts)
                        else:
                            unit.update(status="geometry_pending" if sources else "interface_pending")
                        # PnP availability in the interface alone does not imply surface updates.
                        if len(sources)==1 and reader in sources[0]["readers"]:
                            unit["interface_pose_only"]=sources[0]["readers"][reader]
                except (ValueError,OSError,KeyError,TypeError,IndexError) as err:
                    unit.update(status="invalid",error=str(err));report["errors"].append(dict(**key,reader=reader,error=str(err)))
                units.append(unit)
        gen=report["interfaces"][n_start:]
        report["units"].extend(units)
        report["groups"].append(dict(reference=scene,entry=entry,generated_calls=sum(i["available"] for i in gen),
            expected_calls=len(gen),**group(units)))
    for scene in (s for s in args.scenes if s!="controlled"):
        tags={"23-24-26-27"}
        for root in controls:
            tags.update(p.name[len(scene)+1:] for p in (root/"calibrated").glob(scene+"-*") if p.is_dir())
        for tag in sorted(tags):
            try:
                cameras=list(map(int,tag.split("-")))
            except ValueError:
                continue
            rows=[]
            for reader in ("known",*args.readers):
                key=dict(reference=scene,cameras=cameras,reader=reader,seed=args.seed)
                try:
                    samples=[]
                    for root in controls:
                        candidate=geometry_unit(root/"calibrated"/f"{scene}-{tag}"/reader,True,[],args.deep_verify,key)
                        if candidate:
                            samples.append(candidate)
                    if len({u["receipt_sha256"] for u in samples})>1:
                        raise ValueError("Conflicting control receipts")
                    if samples:
                        rows.append(dict(key,**samples[0]))
                    else:
                        state,notes=attempts_without_receipt([root/"calibrated"/f"{scene}-{tag}"/reader for root in controls])
                        rows.append(dict(key,status="control_"+(state or "pending"),attempts=notes))
                except (ValueError,OSError,KeyError,TypeError,IndexError) as err:
                    rows.append(dict(key,status="invalid",error=str(err)));report["errors"].append(dict(key,error=str(err)))
            report["controls"].extend(rows)
            report["control_groups"].append(dict(reference=scene,cameras=cameras,**group(rows)))
    report["generation_finished_real_scenes"]=sorted({r["reference"] for r in report["interfaces"]
        if r["available"] and r["reference"]!="controlled"})
    report["real_scenes_with_completed_moving_geometry"]=sorted({r["reference"] for r in report["units"]
        if r["reference"]!="controlled" and r["motion"]!="stationary" and r["status"] in ("scored","geometry_frozen")})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics",type=Path,required=True,help="Round-two metrics parent")
    p.add_argument("--out",type=Path,help="Default: METRICS/round2-group-report.json")
    for name in ("interfaces","geometries","controls"):
        p.add_argument("--"+name,type=Path,nargs="+",help="Explicit root(s), outside their scene subfolders")
    for name,allowed in (("scenes",SCENES),("entries",ENTRIES),("motions",MOTIONS),("readers",READERS)):
        p.add_argument("--"+name,choices=allowed,nargs="+",default=list(allowed))
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--deep-verify",action="store_true",help="Also rehash all recorded NPZs and large artifacts")
    p.add_argument("--details",action="store_true",help="One extra short line per available unit")
    args=p.parse_args()
    for k in ("scenes","entries","motions","readers"):
        setattr(args,k,list(dict.fromkeys(getattr(args,k))))
    args.metrics=args.metrics.resolve()
    for k in ("interfaces","geometries","controls"):
        if getattr(args,k):
            setattr(args,k,list(dict.fromkeys(v.resolve() for v in getattr(args,k))))
    report=aggregate(args)
    out=(args.out or args.metrics/"round2-group-report.json").resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",encoding="utf8",dir=out.parent,delete=False) as handle:
        temp=Path(handle.name)
        json.dump(report,handle,ensure_ascii=False,indent=2,allow_nan=False)
        handle.write("\n")
    os.replace(temp,out)
    for g in report["groups"]:
        print(f'{g["reference"]} {g["entry"]} clips={g["generated_calls"]}/{g["expected_calls"]}'
              f' geometry={g["geometry_finished"]}/{g["expected_units"]} scored={g["scored"]}'
              f' poses={g["valid_pose_positions"]}/{g["evaluated_pose_positions"]} weak_pts={g["weak_points"]}'
              f' weak_writes={g["weak_accepts"]} hidden={g["hidden_proposals"]}->{g["hidden_cells"]}'
              f' failed={g["failed"]} invalid={g["invalid"]}')
    for g in report["control_groups"]:
        print(f'CONTROL {g["reference"]} cameras={g["cameras"]} geometry={g["geometry_finished"]}/{g["expected_units"]}'
              f' scored={g["scored"]} weak_writes={g["weak_accepts"]} hidden_cells={g["hidden_cells"]}'
              f' failed={g["failed"]} invalid={g["invalid"]}')
    if args.details:
        for r in report["units"]+report["controls"]:
            pose=r.get("pose") or r.get("interface_pose_only")
            if pose is None:
                continue
            x=pose["median_x_mm"]
            name=r.get("motion",str(r.get("cameras","")))
            xx=f"{x:.3g}" if x is not None else "NA"
            print(f'{r["reference"]} {r.get("entry","CONTROL")} {name} {r["reader"]} {r["status"]}'
                  f' poses={pose["valid"]}/{pose["frames"]} x_med_mm={xx}',
                  f'weak={r.get("weak_triangulated","NA")}/{r.get("weak_action","NA")}'
                  f' hidden={r.get("hidden_proposals","NA")}->{r.get("hidden_cells","NA")}'
                  f' measured_nonzero={nonzero_text(r)}')
    print("Real scenes with completed moving geometry:",report["real_scenes_with_completed_moving_geometry"])
    for err in report["errors"]:
        print("INVALID",err)
    print("JSON",out,flush=True)
    return int(bool(report["errors"]))


if __name__=="__main__":
    raise SystemExit(main())
