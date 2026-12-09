"""Seal all four scored rays grids for one scene and sum counts by visibility class."""
import argparse
from pathlib import Path

import numpy as np

from e1.io import read_json, sha
from .candidate_track_replay import ident
from .heldout_observability import HELD,HITS,STRATA
from .heldout_surface_truth import atomic_json


def summarize(a):
    per_view={};sources={};meshes=None
    for cid in HELD:
        tag=f"scan{a.scan}/view{cid:02d}"
        listing=a.depth_cache/tag/"arms.json";arms=read_json(listing);signature=sha(listing)
        if not isinstance(arms.get("layers"),dict) or arms["scan"]!=a.scan or arms["view"]!=cid:
            raise ValueError("Incompatible mesh render manifest")
        paths=list((a.out/tag).glob("*/score.json"));valid=[]
        for path in paths:
            data=read_json(path);identity=data["identity"]
            if identity["render_manifest"]==signature and identity["code"]==a.score_code:
                valid.append((path,data))
        if len(valid)!=1:raise ValueError(f"Expected exactly one current score for {tag} and evaluator {a.score_code}")
        path,data=valid[0]
        if data["mask_sha"]!=sha(path.parent/"masks.npz"):raise ValueError("Changed stratum masks")
        if meshes is not None and arms["arms"]!=meshes:raise ValueError("Different meshes across rays grids")
        meshes=arms["arms"]
        for name,key in meshes.items():
            if (data["identity"]["source"][name]!={"mesh":key,"depth_npz":arms["layers"][key]} or
                arms["layers"][key]!=sha(listing.parent/"depths"/(key+".npz"))):
                raise ValueError("Archived first-hit grid differs from the sealed ray manifest")
        per_view[cid]=data["results"];sources[str(cid)]=sha(path)
    counts={};keys=("new_hole","lost_correct_to_hole","recovered_correct","worsened_correct",
        "certified_false_hit_before","certified_false_hit_after","removed_certified_false","new_certified_false",
        "severe_premature_before","severe_premature_after","common_hit_rays")
    for name in meshes:
        overall={}
        for layer in ("all_valid","held_stable","held_boundary_or_unstable",*STRATA):
            rows=[r["arms"][name]["paired"][layer] for r in per_view.values()]
            transition=np.sum([r["transition_from_original"] for r in rows],axis=0)
            total=int(transition.sum());before=int(transition.sum(1)[0]);after=int(transition.sum(0)[0])
            hit_rates=[(r["after"][0]-r["before"][0])/r["rays"] for r in rows if r["rays"]]
            overall[layer]=dict(rays=total,transition=transition.tolist(),correct_before=before,correct_after=after,
                correct_rate_before=before/total if total else None,correct_rate_after=after/total if total else None,
                mean_view_correct_rate_change=float(np.mean(hit_rates)) if hit_rates else None,
                views_with_denominator=len(hit_rates),**{k:sum(r[k] for r in rows) for k in keys})
        counts[name]=dict(paired=overall,unknown_gt_hits=sum(r["arms"][name]["hits_at_unknown_pfm"] for r in per_view.values()),
            false_point_training_strata={s:sum(r["arms"][name]["certified_false_point_by_training_visibility"][s]
                                              for r in per_view.values()) for s in STRATA})
    identity=dict(scan=a.scan,views=list(HELD),source_scores=sources,meshes=meshes,score_code=a.score_code,code=sha(__file__))
    dest=a.out/f"scan{a.scan}"/"summary"/ident(identity)[:16]/"summary.json"
    atomic_json(dest,dict(identity=identity,arms=counts,valid_pfm=sum(d["valid_pfm"] for d in per_view.values()),
                missing_pfm=sum(d["missing_pfm"] for d in per_view.values()),hit_order=HITS,unit="view rays; camera overlap not deduplicated",
                E3_status="not_evaluated"))
    print("SUMMARY",dest,{s:counts["anchor_gaussian"]["paired"][s]["rays"] for s in STRATA},flush=True)


def main():
    from . import heldout_observability
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scan",required=True,type=int)
    for key in ("out","depth-cache"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--score-code",default=sha(heldout_observability.__file__))
    summarize(p.parse_args())


if __name__=="__main__":main()
