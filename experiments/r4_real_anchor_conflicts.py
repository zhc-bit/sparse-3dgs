"""Explain failed I2 parent checks without opening DA3 depths or retained truth."""

import argparse
import csv
from pathlib import Path

import numpy as np


def analyze(historical, evidence, finite_state, attempts, pilot):
    uv = evidence["anchor_uv"]
    bounds = evidence["lower_z_m"], evidence["upper_z_m"]
    reliable = evidence["status"] == finite_state
    side_presence = evidence["anchor_sides"].sum(axis=1)
    g = historical["median_m"]
    mapped = historical["mapped_valid"].astype(bool)
    opacity = historical["alpha"]
    valid_depth = np.isfinite(g) & (g > 0)
    g_valid = mapped & np.isfinite(opacity) & (opacity >= .5) & valid_depth
    guarded = pilot.bilinear_guarded(g, g_valid, uv)
    unguarded_mapped = pilot.bilinear_guarded(np.ones_like(g), mapped, uv)
    unguarded_opacity = pilot.bilinear_guarded(np.ones_like(g), np.isfinite(opacity) & (opacity >= .5), uv)
    unguarded_depth = pilot.bilinear_guarded(np.ones_like(g), valid_depth, uv)
    if len(attempts) != 32 or not np.array_equal(evidence["anchor_row_id"], np.arange(len(uv))):
        raise ValueError("Expected the frozen 32 tiles and original anchor row IDs")
    rows, tiles = [], []
    for idx, task in enumerate(attempts):
        x, y = 32*(idx % 8)+16, 64*(idx // 8)+32
        if task["task_id"] != idx or task["center_uv"] != [x, y]:
            raise ValueError("Frozen I2 tile identities changed")
        local = np.flatnonzero(reliable & (np.linalg.norm(uv - [x, y], axis=1) < pilot.RADIUS_PX))
        check = []
        for j in local:
            z, low, high = (float(array[j]) for array in (guarded, *bounds))
            flags = []
            shift = None
            if not np.isfinite(z):
                status = "no_accepted_parent_hit"
                if not np.isfinite(unguarded_mapped[j]):
                    flags.append("incomplete_mapped_stencil")
                if not np.isfinite(unguarded_opacity[j]):
                    flags.append("missing_or_low_opacity_stencil")
                if not np.isfinite(unguarded_depth[j]):
                    flags.append("missing_or_invalid_depth_stencil")
                if not flags:
                    flags.append("depth_discontinuous_stencil")
            elif z + pilot.EPS_M < low:
                status, shift = "parent_median_nearer_than_interval", low-z
            elif z - pilot.EPS_M > high:
                status, shift = "parent_median_deeper_than_interval", high-z
            else:
                status, shift = "compatible", 0.
            check.append(dict(task_id=idx, anchor_row_id=int(j), x=float(uv[j, 0]), y=float(uv[j, 1]),
                              side_observations=int(side_presence[j]), matched_side_ids="|".join(
                                  str(v) for v in evidence["side_ids"][evidence["anchor_sides"][j].astype(bool)]),
                              interval_low_mm=low*1000, interval_high_mm=high*1000,
                              parent_median_mm=z*1000 if np.isfinite(z) else None,
                              min_signed_optical_z_shift_mm=None if shift is None else shift*1000,
                              status=status, missing_evidence="|".join(flags)))
        violations = sum(row["status"] != "compatible" for row in check)
        if violations != task["prior_interval_violations"] or len(check) != task["reliable_anchor_count"]:
            raise ValueError(f"Tile {idx} parent agreement does not reproduce the frozen I2 denominators")
        rows.extend(check)
        tiles.append(dict(task_id=idx, center_uv=[x, y], parent_failures=violations,
                          statuses=summarize(check)["statuses"], i2_rejected_for=task["rejected_for"]))
    return rows, tiles


def summarize(rows):
    labels = ("compatible", "no_accepted_parent_hit", "parent_median_nearer_than_interval",
              "parent_median_deeper_than_interval")
    table = {}
    for label in labels:
        active = [r for r in rows if r["status"] == label]
        change = [abs(r["min_signed_optical_z_shift_mm"]) for r in active if r["min_signed_optical_z_shift_mm"] is not None]
        table[label] = dict(total=len(active), single_side=sum(r["side_observations"] == 1 for r in active),
                            both_sides=sum(r["side_observations"] == 2 for r in active),
                            required_abs_shift_mm_p5_p50_p95=None if not change else np.percentile(change, [5, 50, 95]).tolist())
    missing = ("incomplete_mapped_stencil", "missing_or_low_opacity_stencil", "missing_or_invalid_depth_stencil",
               "depth_discontinuous_stencil")
    return dict(statuses=table, missing_flags={flag: sum(flag in r["missing_evidence"].split("|") for r in rows) for flag in missing})


def main():
    from experiments import r4_i2_pilot as pilot, real_anchor_surface as stage
    from experiments.r4_da3_pilot import ROOT, verify_path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("r3", "evidence", "i2", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--scan", type=int, nargs="+", choices=pilot.SCAN_IDS, default=pilot.SCAN_IDS)
    args = parser.parse_args()
    r3, evidence, i2 = [verify_path(ROOT, p) for p in (args.r3, args.evidence, args.i2)]
    out = verify_path(ROOT, args.out, strict=False)
    if any(out == source or source in out.parents for source in (r3, evidence, i2)):
        raise ValueError("Use a separate output folder")
    i2_index = verify_path(i2, i2 / "summary.json")
    ev_index = verify_path(evidence, evidence / "evidence_intervals.json")
    context = stage.read(i2_index)
    intervals = stage.read(ev_index)
    if context["evidence_sha256"] != stage.sha(ev_index):
        raise ValueError("I2 and I1 evidence manifests differ")
    summary = dict(scope="R4-A0 real-input-only parent diagnosis. DA3 depths, scan/PFM, and extra views were not opened.",
                   interpretation="A nearer median flags an occluder hypothesis, not a strict claim of empty space."
                                  " No accepted hit includes unavailable or unsmooth map samples. Signed clamp is a per-ray lower"
                                  " bound on nominal depth displacement; it is not a surface reconstruction or a writeback."
                                  " Anchors from different views are not re-counted; G1 remains unadjudicated.",
                   i2_sha256=stage.sha(i2_index), evidence_sha256=stage.sha(ev_index), scans={})
    for scan in dict.fromkeys(args.scan):
        ref = str(pilot.REFERENCE)
        source = verify_path(r3, r3 / "inputs" / f"scan{scan}")
        spec = stage.read(verify_path(source, source / "inputs.json"))
        i2_scene = context["scans"][str(scan)]
        ev_scene = intervals["scans"][str(scan)]
        attempts = stage.read(stage.verified(verify_path(i2, i2 / i2_scene["attempts_file"]), i2_scene["attempts_sha256"]))
        view = spec["views"][ref]
        ev_scene_file = stage.verified(verify_path(evidence, evidence / ev_scene["file"]), ev_scene["sha256"])
        ev_view = stage.read(ev_scene_file)["views"][ref]
        if view["sha256"] != i2_scene["r3_view_sha256"] or ev_view["sha256"] != i2_scene["intervals_sha256"]:
            raise ValueError(f"Input archive differs from the I2 evidence for scan{scan}")
        data = stage.verified(verify_path(source, source / view["file"]), view["sha256"])
        interval_file = stage.verified(verify_path(evidence, ev_scene_file.parent / ev_view["file"]), ev_view["sha256"])
        with np.load(data, allow_pickle=False) as old, np.load(interval_file, allow_pickle=False) as obs:
            rows, tiles = analyze(old, obs, intervals["status_codes"]["finite"], attempts["tasks"], pilot)
        destination = out / f"scan{scan}"
        destination.mkdir(parents=True, exist_ok=True)
        queue = destination / "anchor_queue.csv"
        with queue.with_suffix(".csv.partial").open("w", encoding="utf-8", newline="") as file:
            if rows:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        queue.with_suffix(".csv.partial").replace(queue)
        row = dict(**summarize(rows), populated_tiles=sum(sum(t["statuses"][key]["total"] for key in t["statuses"]) > 0 for t in tiles),
                   tiles_with_parent_failure=sum(t["parent_failures"] > 0 for t in tiles),
                   anchor_queue=queue.relative_to(out).as_posix(), anchor_queue_sha256=stage.sha(queue))
        detail = destination / "conflicts.json"
        stage.put(detail, dict(**row, tiles=tiles))
        summary["scans"][str(scan)] = dict(**row, tile_report=detail.relative_to(out).as_posix(), tile_report_sha256=stage.sha(detail))
        print("Real parent conflicts", scan, row, flush=True)
    stage.put(out / "summary.json", summary)


if __name__ == "__main__":
    main()

