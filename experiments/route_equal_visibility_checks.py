"""Post-hoc verification of a sealed equal-visibility run, including counterfactual route errors."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from e1.io import read_json, sha, write_json
from . import route_equal_visibility as sim


def utility(answer, truth):
    return 0 if answer is None else (1 if answer==truth else -1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out
    proc=read_json(out/"protocol.json")
    seal=read_json(out/"sealed.json")
    if proc!=sim.spec() or sha(out/"protocol.json")!=seal["protocol"]:
        raise ValueError("Original frozen method or protocol changed")
    minimum_border=np.inf
    minimum_distance=np.inf
    max_generic_difference=0.
    replayed=0
    outcomes={noise:Counter() for noise in sim.NOISE}
    for seed in sim.DEV+sim.TEST:
        w=sim.fixture(seed)
        planfile=out/f"plan-{seed}.json"
        if sha(planfile)!=seal["plans"][str(seed)]:
            raise ValueError("Plan changed")
        plans=read_json(planfile)["rows"]
        if len({r["input_sha256"] for r in plans.values()})!=1:
            raise ValueError("Swapping uncertainty location changed the three input images")
        for side in (0,1):
            pair=sim.candidates(w,side)
            for tag in sim.B:
                scores=plans[f"{side}-{tag}"]["scores"]
                max_generic_difference=max(max_generic_difference,*[abs(scores[0][m]-scores[1][m])
                    for m in ("visibility","translation","generic_mean_flow","generic_max_flow")])
                for truth in (0,1):
                    points=np.vstack([pair[truth],sim.xyz(sim.ANCHOR,sim.Z_ANCHOR)])
                    for rid in (0,1):
                        for t in np.linspace(0,1,sim.T):
                            c,R=sim.nominal(w,rid,tag,t)
                            xy=sim.projection(points,R,c)
                            d=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)
                            minimum_distance=min(minimum_distance,float(d[np.triu_indices(len(xy),1)].min()))
                            minimum_border=min(minimum_border,float(np.minimum(xy[:4],sim.N-1-xy[:4]).min()))
        receipt=read_json(out/f"score-{seed}.json")
        path=out/f"clips-{seed}.npz"
        if receipt["archive"]!=sha(path) or receipt["sealed"]!=sha(out/"sealed.json"):
            raise ValueError("Image archive or original readout changed")
        with np.load(path,allow_pickle=False) as clips:
            for row in receipt["cases"]:
                pair=sim.candidates(w,row["side"])
                k=row["picks"]["competition"]
                for rid,prior in enumerate(row["routes"]):
                    angles=np.stack([sim.nominal(w,rid,row["motion"],t)[1] for t in np.linspace(0,1,sim.T)])
                    check=sim.read_clip(clips[prior["clip"]],angles,pair)
                    if check!={k:v for k,v in prior.items() if k!="clip"}:
                        raise ValueError("Scoring archived frames changes an observation")
                    replayed+=1
                if seed in sim.TEST and row["motion"]!="rotation_null":
                    u,v=[utility(row["routes"][r]["answer"],row["truth"]) for r in (k,1-k)]
                    outcomes[row["noise"]]["better" if u>v else "worse" if u<v else "same"]+=1
                    if u<v:
                        outcomes[row["noise"]][f"worse_{u}_instead_of_{v}"]+=1
    result=dict(protocol_sha256=sha(out/"protocol.json"),summary_sha256=sha(out/"summary.json"),
        inspection="After preregistered scoring. Evaluated alternatives only to diagnose missed opportunities.",
        ordinal="correct=1, abstain=0, wrong=-1",
        chosen_vs_unchosen_on_all_holdout_translation=outcomes,
        min_target_border_px=minimum_border,min_all_marker_center_distance_px=minimum_distance,
        max_generic_route_score_difference=max_generic_difference,replayed_clips=replayed,
        replayed_frames=replayed*sim.T,code_sha256=sha(__file__))
    write_json(out/"verification.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
