"""Compare leave-one-scene-out null-motion calibration to depth observability on frozen outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from e1 import controlled
from e1.io import read_json,sha
from e1.prepare import _calibration,_roi
from .cami_interface import DEVELOPMENT_REFERENCES
from .heldout_surface_truth import atomic_json
from .pose_noise_gate import VARIANTS,allow,motion_extent,select_null


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def checked(path,expected):
    if sha(path)!=expected:
        raise ValueError(f"Changed frozen file {path}")
    return path


def arrays(path,*keys):
    with np.load(path,allow_pickle=False) as data:
        return [data[k] for k in keys]


def controls_box(turn):
    box=controlled.BOX.copy()
    box[:,:2]=controlled.rotated_bounds(box,turn)
    return box


def record(key,root,receipt,tracks,pred,diag,geo,K,box,files,**kw):
    return dict(key=key,root=root,receipt=receipt,tracks=tracks,pred=pred,diag=diag,geo=geo,
                K=K,box=box,files=files,**kw)


def units(args):
    out={}
    for root in args.geometry:
        for receipt in sorted(root.glob("*/*/seed*/*/*/geometry-complete.json")):
            d=receipt.parent; scene,entry,seed,motion,reader=d.relative_to(root).parts
            if scene not in (*DEVELOPMENT_REFERENCES,"controlled"):
                raise ValueError("Unexpected scene in development corpus")
            r=read_json(receipt);m=read_json(checked(d/"manifest.json",r["manifest"]));f=r["outputs"]
            if (scene,entry,int(seed[4:]),motion,reader)!=(m["reference"],m["entry"],m["seed"],m["motion"],m["reader"]):
                raise ValueError("Wrong generated unit provenance")
            k,box=arrays(checked(d/"initial-and-targets.npz",f["initial-and-targets.npz"]),"K","hidden_box")
            item=record("generated/"+d.relative_to(root).as_posix(),d,receipt,"tracks.npz","prediction.npz",
                        "diagnostics.json","geometry.json",k[0],box,f,kind="generated",scene=scene,entry=entry,
                        seed=m["seed"],reader=reader,motion=motion)
            old=out.get(item["key"])
            if old and sha(old["receipt"])!=sha(receipt):
                raise ValueError("Conflicting duplicate geometry in supplied roots")
            out[item["key"]]=item
    for root in args.controls:
        for receipt in sorted(root.glob("calibrated/*/*/frozen.json")):
            d=receipt.parent;scene=d.parent.name.split("-")[0];reader=d.name
            if scene not in DEVELOPMENT_REFERENCES:
                raise ValueError("Unexpected calibrated reference")
            r=read_json(receipt);m=read_json(checked(d.parent/"manifest.json",r["manifest"]));f=r["outputs"]
            cameras=args.assets/"data"/scene/"cameras.npz"
            from .dtu import HASHES
            checked(cameras,HASHES[int(scene[4:])][0])
            with np.load(cameras,allow_pickle=False) as cc:
                k=_calibration(dict(camera_id=25),cc)[0]
            _,crop=_roi(dict(size=[1600,1200]),(1200,1600))
            item=record("real/"+d.relative_to(root).as_posix(),d,receipt,"tracks.npz","prediction.npz",
                "diagnostics.json","geometry.json",crop@k,np.array(m["protocol"]["box_m"]),f,kind="real",
                scene=scene,entry=None,seed=args.seed,reader=reader,motion="calibrated")
            if item["key"] in out:
                raise ValueError("Duplicate real control")
            out[item["key"]]=item
    for root in args.ideal:
        for receipt in sorted(root.glob("turn*/complete.json")):
            d=receipt.parent;r=read_json(receipt);m=r["manifest"];f=r["products"]
            k=arrays(checked(d/"inputs.npz",f["inputs.npz"]),"K")[0]
            box=controls_box(m["turn"])
            for reader in ("exact","tracked","estimated"):
                item=record("ideal/"+d.name+"/"+reader,d,receipt,reader+"-tracks.npz",reader+"-prediction.npz",
                    reader+"-diagnostics.json","metrics.json",k,box,f,kind="ideal",scene=d.name,entry=None,
                    seed=m["seed"],reader=reader,motion=m["motion"])
                if item["key"] in out:
                    raise ValueError("Duplicate ideal control")
                out[item["key"]]=item
    for root in args.archive_replay:
        for receipt in sorted(root.glob("*/*/slot*/complete.json")):
            d=receipt.parent;r=read_json(receipt);m=r["identity"];f=r["outputs"]
            path=args.assets/f"cases/c{m['slot']}/input/scene.npz"
            k,box=arrays(checked(path,m["input_sha256"]),"K","hidden_box")
            item=record("archive/"+d.relative_to(root).as_posix(),d,receipt,"tracks.npz","prediction.npz",
                "readout.json","metrics.json",k[0],box,f,kind="archive",scene=f"controlled-slot{m['slot']}",
                entry=None,seed=args.seed,reader=m["reader"],motion=m["policy"])
            if item["key"] in out:
                raise ValueError("Duplicate archived replay")
            out[item["key"]]=item
    return out


def source(item,key):
    name=item[key]
    return checked(item["root"]/name,item["files"][name])


def bank_from(items):
    bank=[]
    for u in items:
        if u["kind"]!="generated" or u["scene"] not in DEVELOPMENT_REFERENCES or u["motion"]!="stationary":
            continue
        geo=read_json(source(u,"geo"))
        if not np.allclose([a["expected_mm"] for a in geo["direction"]["rows"]],0.):
            raise ValueError("Nonstationary centres registered as null calibration")
        poses=arrays(source(u,"tracks"),"poses")[0]
        bank.append(dict(scene=u["scene"],entry=u["entry"],seed=u["seed"],reader=u["reader"],
                         receipt=sha(u["receipt"]),**motion_extent(poses)))
    return bank


def labels_from_audit(args,u):
    if not args.audit:
        return None
    rel=u["key"].split("/",1)[1];expected=sha(u["receipt"])
    candidates=[]
    for path in (args.audit/rel).glob("*/results.json"):
        r=read_json(path)
        if r["source_before"]["geometry-complete.json"]==expected and r["registration_status"]=="verified":
            truth_path=Path(r["truth_manifest"])
            if truth_path.exists() and sha(truth_path)==r["truth_sha256"]:
                candidates.append((path,r))
    if not candidates:
        return None
    # Distinct verified scorers for the same current truth must agree.
    counters=[r["results"]["by_cell"] for _,r in candidates]
    if any(c!=counters[0] for c in counters):
        raise ValueError("Ambiguous independent side-camera scores")
    path,r=candidates[0];c=counters[0]
    return dict(source=str(path),sha256=sha(path),submitted=r["results"]["submitted"],unit="cells",
        surface_supported=c["heldout_surface_only"],free=c["heldout_free_only"],
        conflict=c["heldout_surface_free_conflict"],inconclusive=c["heldout_inconclusive"],
        fully_hidden_supported=c["supported_and_behind_all_three"])


def labelled(scores,n,label,cell_area):
    h=scores["hidden"]
    return dict(source=label,submitted=n,unit="cells",surface_supported=round(h["recovered_m2"]/cell_area),
        free_or_wrong_depth=round(h["false_m2"]/cell_area),conflict=0,inconclusive=h["unverified_predictions"],
        audited_truth_m2=h["valid_true_m2"],before_recall=h["recall"])


def post_score(args,u,base,n):
    kind=u["kind"]
    if kind=="ideal":
        row=read_json(source(u,"geo"))["modes"][u["reader"]]
        return {"analytic_world":labelled(row["scores"],n,"frozen_analytic",np.prod((u["box"][1,:2]-u["box"][0,:2])/32))}
    if kind=="archive" or kind=="generated" and u["scene"]=="controlled":
        pair=read_json(source(u,"geo")).get("scores")
        if pair is None:
            path=u["root"]/"scores-synthetic-paired.json"
            if not path.is_file():
                return {}
            s=read_json(path)
            if s["frozen_geometry"]!=base:
                raise ValueError("Wrong paired synthetic score")
            pair=s["scores"]
        a=np.prod((u["box"][1,:2]-u["box"][0,:2])/32)
        return {label:labelled(score,n,"frozen_analytic_"+label,a) for label,score in pair.items()}
    x=labels_from_audit(args,u) if kind=="generated" else None
    return {"heldout_depth":x} if x is not None else {}


def counts_by_variant(labels,g):
    out={}
    for tag,before in labels.items():
        count_keys=("surface_supported","free","conflict","inconclusive","fully_hidden_supported","free_or_wrong_depth")
        if sum(before[k] for k in ("surface_supported","free","conflict","inconclusive","free_or_wrong_depth") if k in before)!=before["submitted"]:
            raise ValueError("Scored categories do not partition the submitted geometry")
        table={}
        for name,d in g["decisions"].items():
            keep=d["keep"]
            table[name]={k:(v if keep else 0) if keep is not None and v is not None else None
                         for k,v in before.items() if k in count_keys}
            if "before_recall" in before:
                table[name]["recall"]=(before["before_recall"] if keep else 0.) if before["before_recall"] is not None and keep is not None else None
        out[tag]=dict(source=before,variants=table)
    return out


def pose_scores(u,gate):
    if u["kind"] in ("generated","real"):
        geo=read_json(source(u,"geo"))
        rows=geo["direction"]["rows"]
        expected=np.array([a["expected_mm"] for a in rows])
        actual=np.array([a["estimated_mm"] if a["estimated_mm"] is not None else [np.nan]*3 for a in rows])
    else:
        actual=arrays(source(u,"tracks"),"poses")[0]
        fn,key=("inputs.npz","known_w2c") if u["kind"]=="ideal" else ("conditioning.npz","command_w2c_m")
        expected=arrays(checked(u["root"]/fn,u["files"][fn]),key)[0]
        def centers(poses):
            return -1000*(poses[:,:3,:3].transpose(0,2,1)@poses[:,:3,3,None])[...,0]
        expected=centers(expected);actual=centers(actual)
    contrast="known_camera" if u["kind"] in ("real","ideal") else "command_not_observed_pose"
    out={}
    for v,d in gate["decisions"].items():
        if d["supported_frame_ids"] is None:
            out[v]=None;continue
        ids=np.asarray(d["supported_frame_ids"],int)
        truth=expected[ids];est=actual[ids]
        norms=np.linalg.norm(truth,axis=1)
        moving=norms>=1.
        ratio=np.sum(est[moving]*truth[moving],axis=1)/norms[moving]**2
        out[v]=dict(supported=len(ids),nominal_nonzero=int(moving.sum()),same_half_space=int((ratio>0).sum()),
                    opposite_half_space=int((ratio<0).sum()),median_signed_response=float(np.median(ratio)) if len(ratio) else None,
                    median_delta_mm=float(np.median(np.linalg.norm(est-truth,axis=1))) if len(ids) else None)
    return dict(comparison=contrast,variants=out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("geometry","controls","ideal","archive-replay"):
        p.add_argument("--"+key,type=Path,nargs="+",default=[])
    p.add_argument("--assets",type=Path,help="First-round assets for actual side and/or archive controls")
    p.add_argument("--audit",type=Path,help="Separate post-freeze independent depth scores")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=23,help="Real controls or archive replay seed recorded by launch protocol")
    args=p.parse_args()
    if (args.controls or args.archive_replay) and not args.assets:
        p.error("Real controls/archive replay need --assets")
    inputs=args.geometry+args.controls+args.ideal+args.archive_replay+([args.audit] if args.audit else [])
    if any(root.resolve()==args.out.resolve() or root.resolve() in args.out.resolve().parents for root in inputs):
        p.error("--out must be separate from old results")
    for root in inputs:
        if not root.is_dir():
            p.error("No such input directory "+str(root))
    all_units=units(args)
    if not all_units:
        p.error("No frozen units found")
    bank=bank_from(all_units.values())
    run_id=digest(dict(code=sha(__file__),gate=sha(Path(__file__).with_name("pose_noise_gate.py")),
        sources={k:sha(u["receipt"]) for k,u in all_units.items()},bank=bank))[:20]
    output=args.out/run_id
    atomic_json(output/"null-bank.json",bank)
    decisions={}
    for key,u in all_units.items():
        d=output/key
        base=sha(u["receipt"]);pred_path=source(u,"pred")
        xyz=arrays(pred_path,"hidden_xyz")[0]
        poses=arrays(source(u,"tracks"),"poses")[0]
        diag=read_json(source(u,"diag"))
        diag=diag.get("readout",diag.get("read",diag))
        noise=[row.get("held_p90_px",np.nan) if row["reason"]=="ok" else np.nan for row in diag["frame_checks"]]
        applicable=(u["kind"] in ("generated","real") and u["scene"] in DEVELOPMENT_REFERENCES and u["reader"]!="known")
        null=select_null(bank,u["scene"],u["entry"],u["reader"],u["seed"]) if applicable else dict(floor_mm=None,used=[],eligible=0)
        g=allow(poses,u["K"],u["box"],noise,null["floor_mm"])
        rec=dict(unit=key,kind=u["kind"],scene=u["scene"],entry=u["entry"],reader=u["reader"],motion=u["motion"],
            receipt=base,source_prediction=u["files"][u["pred"]],hidden_before=len(xyz),null=null,gate=g,
            hidden_after={v:len(xyz) if x["keep"] else 0 if x["keep"] is not None else None for v,x in g["decisions"].items()},
            intervention="hidden layer only; weak update and original pose estimates inherited unchanged")
        if not applicable:
            g["joint_mode"]="depth_only_independent_control"
        atomic_json(d/"decision.json",rec)
        # Compact deterministic gate overlay over all frozen hidden attributes in their original order.
        keep=g["decisions"]["joint"]["keep"]
        with NamedTemporaryFile(mode="wb",dir=d,delete=False) as handle:
            tmp=Path(handle.name)
            np.savez_compressed(handle,hidden_keep=np.full(len(xyz),keep,bool),hidden_xyz=xyz if keep else xyz[:0],
                                source_prediction_sha256=np.array(rec["source_prediction"]))
        os.replace(tmp,d/"joint-hidden.npz")
        decisions[key]=(u,rec,d)
    # Evaluate only after every decision and counterfactual prediction is frozen.
    summary=[]
    for key,(u,rec,d) in decisions.items():
        if sha(u["receipt"])!=rec["receipt"] or sha(u["root"]/u["pred"])!=rec["source_prediction"]:
            raise ValueError("Source changed during replay")
        labels=post_score(args,u,rec["receipt"],rec["hidden_before"])
        scores=counts_by_variant(labels,rec["gate"])
        result=dict(**rec,decision_sha256=sha(d/"decision.json"),overlay_sha256=sha(d/"joint-hidden.npz"),
                    pose_evaluation=pose_scores(u,rec["gate"]),scores=scores)
        score_id=digest(scores)[:12]
        atomic_json(d/f"scores-{score_id}.json",result)
        summary.append(result)
        g=rec["gate"]
        print(key,"poses",g["valid_poses"],g["decisions"]["joint"]["supported_frames"],
              "maxgap/pxfloor",g["max_gap_px"],g["required_px"],"staticfloor_mm",g["floor_mm"],
              "hidden",rec["hidden_before"],rec["hidden_after"]["joint"],"labels",list(scores),flush=True)
    sid=digest([r["scores"] for r in summary])[:12]
    atomic_json(output/f"summary-{sid}.json",dict(run_id=run_id,units=summary,code_sha256=sha(__file__),
        limitations="Infrastructure and DTU development comparison. Removing unconfirmed cells does not establish an accuracy gain."))


if __name__=="__main__":
    main()
