"""Verify sealed R4 controls against the independent R5 A0 replay."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from . import real_anchor_surface as surface
from .r4_da3_pilot import ROOT, verify_path


SCANS = (24, 37, 40, 106)
OLD_CODE = "f540ff810aa4c87fcb8982f3975320958b9fc3cf"


def audited_run(folder, expected_iterations):
    complete = surface.read(folder/"complete.json")
    fixed = surface.verified(folder/"fixed-input-events.npz", complete["fixed_events_sha256"])
    sheet = surface.verified(folder/"events-result.json", complete["results_sha256"])
    record = surface.read(sheet)
    if record["n_render_iterations"] != expected_iterations or record["n_optimizer_steps"] != max(0,expected_iterations-1):
        raise ValueError(f"Unexpected update budget: {folder}")
    return record, {"fixed_events_sha256":surface.sha(fixed), "record_sha256":surface.sha(sheet),
                    "render_iterations":record["n_render_iterations"], "parameter_updates":record["n_optimizer_steps"]}


def contents_match(left, right):
    with np.load(left/"fixed-input-events.npz", allow_pickle=False) as a, np.load(right/"fixed-input-events.npz", allow_pickle=False) as b:
        return set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files)


def aggregate(kind, stage):
    tables = [row for key,row in stage.items() if key.endswith(f"/{kind}")]
    return {name:sum(x[name] for x in tables) for name in ("count","both_ok","front_ok","band_ok")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("r4", "r5", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    x = p.parse_args(argv)
    r4, r5 = (verify_path(ROOT, f) for f in (x.r4,x.r5))
    out = verify_path(r5,x.out,strict=False)
    if out == r5 or r4 == r5 or r4 in r5.parents:
        p.error("Use a separate R5 output directory")
    r4_ref = r4/"c4-surface/c5-prefix"
    baseline = {}
    rows = []
    for scan in SCANS:
        key = f"scan{scan}"
        rA = r5/"A0-replay"/key
        if (rA/"measure.status").read_text().strip()!="0":
            raise ValueError(f"A0 independent replay not complete: {key}")
        r0 = r4_ref/key/"measure"
        new, new_meta = audited_run(rA/"measure",0)
        old, old_meta = audited_run(r0,0)
        if new != old or not contents_match(rA/"measure",r0):
            raise ValueError(f"A0 parent-render evidence drift in {key}")
        parent = r4/"replay-optimizer"/key
        baseline[key] = {"A0":{"r5_record":str(rA/"measure/events-result.json"), "r5_receipt":new_meta,
                               "r4_reference":str(r0), "r4_receipt":old_meta,
                               "optimizer_parent_sha256":surface.sha(parent/"chkpnt7000.pth"),
                               "ply_parent_sha256":surface.sha(r4/"continuation-control"/key/"parent7000/tetra_mesh_binary_search_7.ply")}}
        pair = []
        for label,arm in (("A1","vanilla"),("A2","prefix")):
            d = r4_ref/key/arm
            statuses = [r4_ref/key/f"{stage}-{arm}.status" for stage in ("mesh","local")]
            if any(f.read_text().strip()!="0" for f in statuses) or not contents_match(d,r0):
                raise ValueError(f"Missing parent match or finalized output: {scan} {arm}")
            metrics, meta = audited_run(d,500)
            if metrics["before"]!=new["before"]:
                raise ValueError("The arm and replay start with different physical readouts")
            local = r4_ref/key/f"local-{arm}"/key/"mesh.ply"
            native = r4_ref/key/f"export-{arm}/tetra_mesh_binary_search_7.ply"
            cloud = d/"point_cloud/iteration_7500/point_cloud.ply"
            baseline[key][label] = dict(inherited=True, checkpoint_sha256=surface.sha(d/"chkpnt7500.pth"),
                                           cloud_sha256=surface.sha(cloud), local_mesh_sha256=surface.sha(local),
                                           standard_mesh_sha256=surface.sha(native), source_run=str(d), **meta)
            pair.append(metrics)
            for kind in ("active_near","protected"):
                stats = aggregate(kind,metrics["after"])
                rows.append(dict(scan=scan,arm=label,kind=kind,**stats))
        if pair[0]["render_schedule"]!=pair[1]["render_schedule"]:
            raise ValueError(f"A1 and A2 use different camera orders: {key}")
        print(key, "A0 replay equal; A1 and A2 inherited at 499 updates", flush=True)
    surface.put(out/"manifest.json", dict(R4_commit=OLD_CODE, scans=baseline,
                proof="A0 uses three input views only. The two inherited baseline arms share canonical input events and the effective 499-update render order. No held-out scoring entered setup."))
    tmp = out/"baseline_event_metrics.csv.partial"
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp,out/"baseline_event_metrics.csv")


if __name__ == "__main__":
    main()
