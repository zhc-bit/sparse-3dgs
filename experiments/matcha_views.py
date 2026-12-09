"""Compute the same frozen depth rule with each of the three cameras as the reference."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from e1.io import load_npz, read_json, sha, write_json
from . import dtu, real, round2_depth, stability

# This revision wrote identical depth arrays before failing to log their path.
PRE_LOG_FIX = "293c582fa732d9f8f9ae1caa21b292ef524de5eef82e2b8e419fe42278303413"


def source_link(path, source):
    resolved = source.resolve(strict=True)
    if path.is_symlink():
        if path.resolve(strict=True) != resolved:
            raise ValueError(f"Existing input link differs: {path}")
    elif path.exists():
        raise ValueError(f"Unexpected existing path {path}")
    else:
        path.symlink_to(resolved, target_is_directory=True)


def seal_reference(folder, frozen, spec, order, scan):
    note = read_json(frozen / "frozen.json")
    candidate = frozen / "artifacts" / f"camera{order[0]}.npz"
    if not candidate.is_file():
        # The fixed round2_depth implementation names the working array camera25
        # for its original benchmark. Verify the actual ordered reference independently.
        candidate = frozen / "artifacts/camera25.npz"
    if note["protocol"] != spec or note["scan"] != scan or note["depth_sha"] != sha(candidate):
        raise ValueError("Frozen prediction metadata mismatch")
    data = load_npz(candidate)
    if any(not np.isfinite(data[key]).all() or np.any(data[key] <= 0)
           for key in ("spatial","selected")) or np.any((data["spatial"]!=data["selected"]) & data["anchor"]):
        raise ValueError("Invalid depth proposals or modified measured anchors")
    target = folder / f"camera{order[0]}.npz"
    real.save(target, spatial=data["spatial"], selected=data["selected"], joint=data["joint"],
              anchor=data["anchor"], K=data["K"], view_ids=np.array(order))
    write_json(folder / f"camera{order[0]}.json", dict(
        reference=order[0], order=order, protocol=spec, input_prediction=note["depth_sha"],
        scope="per-reference metric depth on the central 256 square", sha256=sha(target)))
    return target


def predict(root, scan, ref):
    order = [ref] + sorted({22,25,28} - {ref})
    base = root / "runs" / "matcha-views"
    folder = base / f"scan{scan}" / f"ref{ref}"
    with stability.writer(folder), patch.object(real, "IDS", order):
        common = root / "runs" / "round2_depth"
        if ref == 25 and scan in round2_depth.SCANS:
            common_pred = common / f"scan{scan}"
            if not (common_pred / "frozen.json").exists():
                raise FileNotFoundError("Run the blind round2_depth predict for reference 25 first")
            note = read_json(common / "manifest.json")
            if note["input_order"] != order or not np.array_equal(note["input_sha256"][str(scan)], dtu.HASHES[scan]):
                raise ValueError("Independent reference input split/hash mismatch")
            frozen = common_pred
            spec = sha(common / "manifest.json")
            reference_features = root / f"runs/dtu_e1/scan{scan}"
        else:
            scope = base / f"independent-reference-{ref}"
            # Link separately by scene to leave evaluation ground truth outside the working tree.
            scope.joinpath("data").mkdir(parents=True, exist_ok=True)
            for name in ("external","models"):
                try:
                    source_link(scope / name, root / name)
                except FileExistsError:
                    source_link(scope / name, root / name)
            source_link(scope / "data" / f"scan{scan}", root / "data" / f"scan{scan}")
            protocol = round2_depth.protocol()
            protocol.update(reference=ref, input_order=order, input_sha256=dtu.HASHES[scan],
                            scan=scan, mask="prediction only, no ground truth or scoring",
                            reference_adapter=sha(__file__))
            manifest = folder / "protocol.json"
            if manifest.exists():
                old = read_json(manifest)
                expected = {**protocol, "input_sha256":list(dtu.HASHES[scan])}
                if old.get("reference_adapter")==PRE_LOG_FIX:
                    expected["reference_adapter"]=PRE_LOG_FIX
                if old != expected:
                    raise ValueError("Changed estimator protocol; use a separate run")
            else:
                write_json(manifest, protocol)
            spec = sha(manifest)
            frozen = folder / "working"
            frozen.mkdir(exist_ok=True)
            round2_depth.predict(scope, scan, frozen, spec)
            reference_features = scope / f"runs/dtu_e1/scan{scan}"
        meta = read_json(reference_features / "features.json")
        if meta["ids"] != order or meta["sha256"] != sha(reference_features/"features.npz"):
            raise ValueError("Reference frame of the computed predictions is ambiguous")
        path = seal_reference(folder, frozen, spec, order, scan)
        note = read_json(folder / f"camera{ref}.json")
        round2_depth.event(folder / "events.jsonl", stage="export_metric_chart", reference=ref,
                           sha256=note["sha256"], artifact_path=str(path), exporter_sha256=sha(__file__))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scan", type=int, choices=(24,37,40,106,55,63,65,69,83,97), required=True)
    p.add_argument("--ref", type=int, choices=(22,25,28), required=True)
    a = p.parse_args()
    predict(a.root.resolve(strict=True), a.scan, a.ref)


if __name__ == "__main__":
    main()
