"""Summarise the three prespecified seeds, without treating reruns as new scenes."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from e1.io import read_json, sha, write_json


def report(root, batch):
    folder = root / "runs" / ("pose_probe_"+batch)
    result, controls = {}, {}
    for k in ("direct","learned"):
        rows = [row[k] for i in range(4) for row in read_json(folder/f"slot{i}-control.json")]
        if len(rows) != 8:
            raise ValueError("Incomplete input-view controls")
        controls[k] = dict(Counter(r["reason"] for r in rows))
    for policy in ("fixed","active"):
        clips = []
        for i in range(4):
            note = folder/f"slot{i}-{policy}.json"
            rec = read_json(note)
            if rec["raw"] != sha(note.with_suffix(".npz")) or len(rec["frames"])!=16:
                raise ValueError("Corrupted archive")
            clips.append(rec)
        per_method = {}
        for k in ("chain","direct","learned"):
            items = [rec["stats"][k] for rec in clips]
            valid = [item if k=="chain" else item["valid"] for item in items]
            info = dict(valid=valid, total=sum(valid), at_least_three=sum(x>=3 for x in valid))
            if k!="chain":
                info.update(reasons=dict(sum((Counter(item["reasons"]) for item in items), Counter())),
                            endpoint_ratios=[item["endpoint_ratio"] for item in items],
                            median_command_errors_m=[item["median_command_error_m"] for item in items])
            per_method[k]=info
        result[policy] = dict(methods=per_method, first_mad=[c["frames"][0]["mad"] for c in clips],
                              peak_corr_frame=[int(np.argmax([f["corr"] if f["corr"] is not None else -1.
                                                             for f in c["frames"]])) for c in clips],
                              digests=[c["digest"] for c in clips])
    out = dict(policies=result,real_input_controls=controls,code=sha(__file__))
    write_json(folder/"summary.json",out)
    print(batch,"controls",controls)
    for policy,p in result.items():
        print(policy, {k:v["valid"] for k,v in p["methods"].items()}, "peak corr",p["peak_corr_frame"])
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--batch",required=True)
    p=ap.parse_args()
    if p.batch not in ("cami_main","cami_seed42","cami_seed71","cami_scale025"):
        ap.error("expected an E1 batch")
    report(p.root,p.batch)
