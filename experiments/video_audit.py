"""Aggregate three prespecified seeds, four rotations, two policies and three pose readers."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from e1.io import read_json, write_json, load_npz, sha

BATCHES = [(23, "cami_main"), (42, "cami_seed42"), (71, "cami_seed71")]


def summarize(root):
    runs = root / "runs"
    records, totals, files = [], {}, {}
    for seed, batch in BATCHES:
        twins = runs / f"cami_twins_s{seed}/summary.json"
        probe = runs / ("pose_probe_" + batch)
        group = read_json(twins)
        files[str(twins.relative_to(runs))] = sha(twins)
        for slot in range(4):
            path = runs / batch / f"slot-{slot}"
            state = read_json(path / "run.json")
            if state["status"] != "complete" or state["config"]["seed"] != seed:
                raise ValueError("Seed mismatch")
            for policy in ("fixed", "active"):
                entry = group["slots"][slot]["policies"][policy]
                folder = path / state["policies"][policy]["directory"]
                motion = np.asarray(read_json(folder/"command.json")["w2c"])
                command = np.linalg.norm(motion[:, :3, 3],axis=1)
                rec = read_json(probe / f"slot{slot}-{policy}.json")
                p = probe / f"slot{slot}-{policy}.npz"
                if rec["digest"] != entry["frames_sha256"] or sha(p) != rec["raw"]:
                    raise ValueError("Mismatched cached frames")
                files[str(p.relative_to(runs))] = rec["raw"]
                readers = load_npz(p)
                readers["chain"] = load_npz(folder/"tracks.npz")["poses"]
                row = dict(seed=seed, slot=slot, policy=policy, frame_sha256=rec["digest"],
                           weak=entry["weak_points"], proposed=entry["proposed"],
                           peak_mib=entry["peak_mib"], seconds=entry["sample_seconds"],
                           card_recall=entry["card"]["hidden"]["recall"],
                           empty_false_m2=entry["empty"]["hidden"]["false_m2"],
                           card_weak_mm=entry["card"]["weak"]["mae_after_mm"],
                           empty_weak_mm=entry["empty"]["weak"]["mae_after_mm"])
                for key in ("chain","direct","learned"):
                    pose = readers[key]
                    good = np.isfinite(pose).all((1,2))
                    if pose.shape!=(16,4,4):
                        raise ValueError("Wrong number of frames")
                    norm = np.linalg.norm(pose[good,:3,3],axis=1)
                    stats = entry["pose"] if key=="chain" else rec["stats"][key]
                    if stats["valid"] != int(good.sum()) or sum(stats["reasons"].values())!=16:
                        raise ValueError("Mismatch with saved pose audit")
                    row[key] = dict(valid=stats["valid"], reasons=stats["reasons"],
                                    frames=np.where(good)[0].tolist(), displacement_mm=(1000*norm).tolist(),
                                    requested_mm=(1000*command[good]).tolist(),
                                    max_mm=float(1000*norm.max()) if len(norm) else None)
                records.append(row)
    for policy in ("fixed","active"):
        rows = [r for r in records if r["policy"]==policy]
        if len(rows)!=12:
            raise ValueError("Incomplete video batch")
        results = {}
        for key in ("chain","direct","learned"):
            data = [r[key] for r in rows]
            norms = [x for r in data for x in r["displacement_mm"]]
            results[key] = dict(valid=sum(r["valid"] for r in data),
                                usable_count=sum(r["valid"]>=3 for r in data),
                                median_mm=float(np.median(norms)) if norms else None,
                                max_mm=max(norms) if norms else None,
                                reasons=dict(sum((Counter(r["reasons"]) for r in data),Counter())))
        results.update(weak_points=sum(r["weak"] for r in rows),
                       proposed=sum(r["proposed"] for r in rows),
                       peak_mib=max(r["peak_mib"] for r in rows),
                       seconds=float(np.mean([r["seconds"] for r in rows])))
        totals[policy]=results
        print(policy,results)
    out = runs/"video_audit"
    out.mkdir(exist_ok=True)
    write_json(out/"summary.json",dict(rows=records,totals=totals,source=sha(__file__),files=files,
               distinct_clips=len(set(r["frame_sha256"] for r in records))))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    summarize(p.parse_args().root)
