"""Evaluate the registered candidate and trajectory claims independently on frozen E1 decisions."""
import argparse
import contextlib
import io
from pathlib import Path

from e1.io import read_json, sha
from . import route3_video as video
from .heldout_surface_truth import atomic_json


def attribution(rows):
    """The competition-vs-weighted comparison tests a separate, stronger claim."""
    result = video.gate(rows)
    shared = []
    bespoke = []
    for seed, stage in result["seed_results"].items():
        totals = stage["policies"]
        own = totals["competition"]
        comparisons = {
            name: dict(net_difference=own["net"] - total["net"],
                       damage_difference=own["damaged"] - total["damaged"])
            for name, total in totals.items() if name != "competition"
        }
        def beats(name):
            delta = comparisons[name]
            return delta["net_difference"] > 0 and delta["damage_difference"] <= 0

        candidate = (stage["regions_with_gain"] >= 2 and own["mean_gain_mm"] > 0
                     and own["severe"] == 0 and all(beats(name) for name in ("no_video", "fixed", "reveal")))
        route = candidate and beats("weighted_disparity")
        shared.append(candidate)
        bespoke.append(route)
        units = [r for r in rows if r["tier"] == "strict" and r["order"] == "time_specific"
                 and r["seed"] == int(seed)]
        by_policy = {(r["policy"], r["scene"]): r for r in units}
        groups = {}
        for policy in ("fixed", "reveal", "weighted_disparity"):
            groups[policy] = {}
            for relation in ("same", "different"):
                pairs = []
                for scan in video.SCANS:
                    scene = f"scan{scan}"
                    a = by_policy["competition", scene]
                    b = by_policy[policy, scene]
                    if (a["motion"] == b["motion"]) == (relation == "same"):
                        pairs.append((a,b))
                groups[policy][relation] = dict(
                    scenes=[a["scene"] for a, _ in pairs], n=len(pairs),
                    certified=sum(a["certified"] for a, _ in pairs),
                    competition_decided=sum(a["decided"] for a, _ in pairs),
                    control_decided=sum(b["decided"] for _, b in pairs),
                    net_difference=sum((a["regained5"] - a["damaged5"]) -
                                       (b["regained5"] - b["damaged5"]) for a, b in pairs))
        stage.update(passes=candidate, bespoke_beats_weighted=route, paired_effects=comparisons,
                     same_or_different_trajectory=groups)
    replicated = len(result["repeated_gain_scenes"]) >= 2
    passed = all(shared) and replicated
    dedicated = all(bespoke) and replicated
    result.update(
        reference_depth_screen_passed=passed, shared_candidate_screen_passed=passed,
        bespoke_trajectory_advantage=dedicated,
        E3_status="candidate_requires_structure_verification" if passed else "not_met",
        reason=("Replicated strict reference-depth gain over no video, fixed positive and reveal. "
                "Independent surface/empty-space verification is required for hidden geometry."
                if passed else "The strict multi-scene reference-depth advantage did not replicate against all basic controls."),
        primary_unit="One representative per equal-area reference-image cell. Equal-scene mean gain is in mm.",
    )
    return result


def score(a):
    # Keep the registered driver and question hashes byte-for-byte intact. The original
    # summary provides the immutable decision rows; its historical gate is superseded here.
    with contextlib.redirect_stdout(io.StringIO()):
        video.score(a)
    cohort = {}
    for n in a.scans:
        scene = f"scan{n}"
        control = a.out/"calibrated"/scene/"frozen.json"
        if control.exists():
            cohort[scene+"/calibrated"] = sha(control)
        for seed in a.seeds:
            for motion in a.motions:
                receipt = a.out/"queries"/scene/str(seed)/motion/"frozen.json"
                cohort[f"{scene}/{seed}/{motion}"] = sha(receipt)
    signature = video.cache.ident(cohort)
    base = a.out/"scores"/signature[:16]
    summary_path = base/"summary.json"
    raw = read_json(summary_path)
    if raw["cohort"] != signature or read_json(base/"prediction-sources.json")["cohort"] != cohort:
        raise ValueError("Different source decision cohort")
    gate = attribution(raw["rows"]) if raw["independent_new_seed_grid"] else raw["gate"]
    result = dict(protocol=raw["protocol"], cohort=signature, summary_sha256=sha(summary_path),
                  evaluator_sha256=sha(__file__), gate=gate)
    atomic_json(base/"attribution.json", result)
    print("RESULT", base/"attribution.json", gate["E3_status"],
          "candidate", gate.get("shared_candidate_screen_passed"),
          "bespoke", gate.get("bespoke_trajectory_advantage"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["score"])
    for key in ("assets", "out", "truth-root"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--scans", type=int, nargs="+", choices=video.SCANS, default=video.SCANS)
    p.add_argument("--seeds", type=int, nargs="+", choices=(23,42,71,*video.NEW), default=video.NEW)
    p.add_argument("--motions", nargs="+", choices=video.method.MOTIONS, default=video.method.MOTIONS)
    a = p.parse_args()
    if any(len(set(x)) != len(x) for x in (a.scans, a.seeds, a.motions)):
        p.error("Duplicate evaluation units")
    video.cv2.setNumThreads(1)
    score(a)


if __name__ == "__main__":
    main()
