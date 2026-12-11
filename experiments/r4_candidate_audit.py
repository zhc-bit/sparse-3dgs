"""Audit R3 frozen candidate identities and the original photo admission state."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


SCANS = (24, 37, 40, 106)
COLLAPSE_CATEGORIES = (
    "hard_anchor_overwrite",
    "equal_after_propagation_off_anchor",
    "distinct",
    "unverified",
)
PLANE_CATEGORIES = (
    "original_reprojection_conflict",
    "missing_original_correspondence",
    "physical_visibility_unresolved",
    "location_interval_unmeasured",
    "neighbor_fit_without_direct_query_witness",
    "no_geometric_support",
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def object_sha(value):
    compact = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(compact.encode()).hexdigest()


def verified_file(path, expected, allowed_root):
    source = path.resolve(strict=True)
    if not source.is_relative_to(allowed_root):
        raise ValueError(f"Input resolves outside the experiment root: {path}")
    if expected is not None and sha(source) != expected:
        raise ValueError(f"Source hash differs from the frozen receipt: {path}")
    return source


def load_npz(path, *keys):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in keys}


def pixel_keys(uv, *, round_input):
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("Invalid pixel coordinates")
    pixels = np.rint(uv)
    if not round_input and not np.array_equal(pixels, uv):
        raise ValueError("Frozen R3 representatives should be integer pixels")
    if np.any((pixels < 0) | (pixels >= 256)):
        raise ValueError("Pixel lies outside the archived 256-square crop")
    return pixels.astype(int)


def collapse_rows(scene, bank, spatial, joint):
    pixels = pixel_keys(bank["uv"], round_input=False)
    if len(np.unique(pixels, axis=0)) != len(pixels):
        raise ValueError(f"Repeated representative pixel in {scene}")
    if bank["cells"].shape != pixels.shape or len(np.unique(bank["cells"], axis=0)) != len(pixels):
        raise ValueError(f"Invalid frozen cell IDs in {scene}")
    if bank["candidates_m"].shape != pixels.shape:
        raise ValueError(f"Invalid frozen depth pairs in {scene}")
    selection = bank["primary"] & bank["strict"]
    source_anchors = []
    for source in (spatial, joint):
        if source["depth"].shape != (256, 256):
            raise ValueError(f"Invalid original depth map in {scene}")
        anchor_xy = pixel_keys(source["anchor_uv"], round_input=True)
        xyz = source["anchor_xyz"]
        if xyz.shape != (len(anchor_xy), 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid original triangulation archive in {scene}")
        anchors = {}
        for (x, y), z in zip(anchor_xy, xyz[:, 2]):
            anchors.setdefault((int(x), int(y)), []).append(float(z))
        source_anchors.append(anchors)

    rows = []
    for row_id in np.flatnonzero(selection):
        x, y = map(int, pixels[row_id])
        depth = bank["candidates_m"][row_id]
        stored = np.array([spatial["depth"][y, x], joint["depth"][y, x]])
        anchors = [m.get((x, y), []) for m in source_anchors]
        valid = np.isfinite(depth).all() and np.all(depth > 0) and np.array_equal(depth, stored)
        equal = bool(valid and depth[0] == depth[1])
        if not valid:
            category = "unverified"
        elif not equal:
            category = "distinct"
        elif all(values and all(z == d for z in values) for values, d in zip(anchors, depth)):
            category = "hard_anchor_overwrite"
        elif not any(anchors):
            category = "equal_after_propagation_off_anchor"
        else:
            category = "unverified"
        rows.append(dict(scan=scene, row_id=int(row_id), cell_x=int(bank["cells"][row_id, 0]),
                         cell_y=int(bank["cells"][row_id, 1]), x=x, y=y, exact_equal=equal,
                         gap_mm=float(abs(depth[0] - depth[1]) * 1000) if valid else None,
                         spatial_anchor_rows=len(anchors[0]), joint_anchor_rows=len(anchors[1]),
                         category=category))
    return rows


def plane_rows(scene, bank, proposals, geometry_ids):
    uv = pixel_keys(proposals["uv"], round_input=False)
    for key in ("uv", "cells", "primary"):
        if not np.array_equal(proposals[key], bank[key]):
            raise ValueError(f"Frozen nominee no longer matches the question grid: {scene}/{key}")

    depths = proposals["candidates_m"]
    state = proposals["original_input_state"]
    if depths.shape != (len(uv), 2) or state.shape != (len(uv), 2, 2) or not np.isin(state, [-1, 0, 1]).all():
        raise ValueError(f"Invalid candidate/check schema in {scene}")
    proposed = np.isfinite(depths).all(1)
    if not np.array_equal(proposed, proposals["proposed"]):
        raise ValueError(f"Invalid frozen proposed mask: {scene}")
    supported = proposed & proposals["primary"]
    strict = supported & (state == 1).all(axis=(1, 2))
    if not np.array_equal(strict, proposals["strict"] & proposals["primary"]):
        raise ValueError(f"Invalid frozen strict mask: {scene}")
    depth_gap = 1000 * np.abs(np.diff(depths, axis=1)[:, 0])
    separated = np.flatnonzero(supported & (depth_gap > 5))
    if not set(geometry_ids).issubset(set(separated)):
        raise ValueError(f"Original geometric membership contains an ineligible row: {scene}")
    rows = []
    for row_id in separated:
        evidence = state[row_id]
        conflict = bool((evidence == -1).any())
        missing = bool((evidence == 0).any())
        train_count = (proposals["training_match_rows"][row_id] >= 0).sum(axis=1)
        held_count = (proposals["held_match_rows"][row_id] >= 0).sum(axis=1)
        rows.append(dict(scan=scene, row_id=int(row_id), x=int(uv[row_id, 0]), y=int(uv[row_id, 1]),
                         cell_x=int(bank["cells"][row_id, 0]), cell_y=int(bank["cells"][row_id, 1]),
                         depth_gap_mm=float(depth_gap[row_id]), strict=bool(strict[row_id]),
                         archived_geometry_separable=int(row_id) in geometry_ids,
                         camera22_candidate0=int(evidence[0, 0]), camera22_candidate1=int(evidence[0, 1]),
                         camera28_candidate0=int(evidence[1, 0]), camera28_candidate1=int(evidence[1, 1]),
                         original_reprojection_conflict=conflict, missing_original_correspondence=missing,
                         physical_visibility_unresolved=missing, location_interval_unmeasured=True,
                         neighbor_fit_without_direct_query_witness=bool((evidence == 0).all() and
                                                                        np.all(train_count >= 4) and
                                                                        np.all(held_count >= 2)),
                         no_geometric_support=bool(np.any(train_count < 4) or np.any(held_count < 2)),
                         train_match_count0=int(train_count[0]), train_match_count1=int(train_count[1]),
                         held_match_count0=int(held_count[0]), held_match_count1=int(held_count[1]),
                         reference_std=float(proposals["reference_std"][row_id])))
    return rows, int(supported.sum()), int(strict.sum())


def census_inputs(root, archive_root, protocol_sha):
    master_path = verified_file(root / "frozen-census.json", None, archive_root)
    master = read_json(master_path)
    if master["protocol"] != protocol_sha:
        raise ValueError("Frozen plane nominees belong to a different R3 protocol")
    paths = []
    for path in sorted((root / "census").glob("*/counts.json")):
        path = verified_file(path, None, archive_root)
        value = read_json(path)
        if value["prior"] == sha(master_path):
            paths.append((path, value))
    if len(paths) != 1:
        raise ValueError(f"Expected one original geometry census for the frozen nominees, found {len(paths)}")
    return master, paths[0], sha(master_path)


def write_text(path, render):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     delete=False) as handle:
        render(handle)
        temp = Path(handle.name)
    temp.replace(path)


def write_csv(path, rows):
    if rows:
        def render(handle):
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_text(path, render)


def collapse_summary(rows):
    return {name: sum(row["category"] == name for row in rows) for name in COLLAPSE_CATEGORIES}


def plane_summary(rows):
    return dict(total=len(rows), strict=sum(row["strict"] for row in rows),
                **{name: sum(row[name] for row in rows) for name in PLANE_CATEGORIES})


def run(args):
    allowed = args.allowed_root.resolve(strict=True)
    registered = args.registered.resolve(strict=True)
    assets = args.assets.resolve(strict=True)
    plane = args.plane_root.resolve(strict=True) if args.plane_root else None
    out = args.out.resolve()
    inputs = (registered, assets) + ((plane,) if plane else ())
    if any(not path.is_relative_to(allowed) for path in (*inputs, out)):
        raise ValueError("Input/output paths must remain within the allowed experiment root")
    if any(out.is_relative_to(parent) for parent in inputs):
        raise ValueError("Use a fresh output directory outside frozen sources")
    protocol_path = registered / "protocol.json"
    protocol = read_json(verified_file(protocol_path, None, allowed))
    digest = protocol["sha256"]
    config = protocol["protocol"]
    if object_sha(config) != digest or tuple(config["scans"]) != SCANS:
        raise ValueError("Expected the four-scene frozen R3 protocol")
    if plane:
        master, (census_path, census), master_sha = census_inputs(plane, allowed, digest)

    results, collapsed, separated = {}, [], []
    for scan in SCANS:
        scene = f"scan{scan}"
        original = config["scenes"][scene]
        question_file = verified_file(registered / "plans" / scene / "questions.npz", original["questions"], allowed)
        bank = load_npz(question_file, "uv", "cells", "candidates_m", "primary", "strict")
        files = ("spatial_median.npz", "joint_median.npz")
        ref = original["source"]
        folder = assets / "runs" / "weighted" / scene
        receipt = verified_file(folder / "summary.json", ref["candidate_receipt"], allowed)
        weighted = read_json(receipt)
        if weighted["source"] != original["features"] or int(weighted["scan"]) != scan:
            raise ValueError(f"Original depth pair source differs: {scene}")
        if len(ref["candidate_file"]) != len(files):
            raise ValueError(f"Expected one checksum for each initial depth map: {scene}")
        maps = [load_npz(verified_file(folder / name, sha256, allowed), "depth", "anchor_uv", "anchor_xyz")
                for name, sha256 in zip(files, ref["candidate_file"])]
        rows = collapse_rows(scene, bank, *maps)
        if len(rows) != original["source_both_matched"]:
            raise ValueError(f"Strict frozen source denominator changed: {scene}")
        collapsed.extend(rows)
        results[scene] = dict(collapse=collapse_summary(rows), strict_pairs=len(rows),
                              exact_equal=sum(row["exact_equal"] for row in rows),
                              sources=dict(question_file_sha256=original["questions"],
                                           candidate_map_sha256=ref["candidate_file"],
                                           weighted_receipt_sha256=ref["candidate_receipt"]))
        if plane:
            nominee_dir = plane / "nominees" / scene
            frozen = read_json(verified_file(nominee_dir / "frozen.json", master["scene_receipts"][scene], allowed))
            if frozen["identity"]["original_protocol"] != digest or frozen["identity"]["grid"] != original["questions"] or frozen["identity"]["source"] != original["features"]:
                raise ValueError(f"Frozen plane and original question dependencies differ: {scene}")
            proposal_path = verified_file(nominee_dir / "proposals.npz", frozen["proposals"], allowed)
            proposals = load_npz(proposal_path, "uv", "cells", "primary", "candidates_m", "original_input_state",
                                 "proposed", "strict", "training_match_rows", "held_match_rows", "reference_std")
            prior = census["scenes"][scene]["tiers"]
            geometry_ids = set(prior["proposed"]["admitted_cells"])
            rows, proposed_count, strict_count = plane_rows(scene, bank, proposals, geometry_ids)
            if (len(rows), proposed_count, strict_count, len(geometry_ids)) != (
                prior["proposed"]["metric_gt5"], prior["proposed"]["n"], prior["strict"]["n"],
                prior["proposed"]["ideal_and_real"],
            ):
                raise ValueError(f"Post-freeze counts disagree with original census: {scene}")
            separated.extend(rows)
            results[scene].update(planes=plane_summary(rows), plane_nominees=proposed_count,
                                  plane_strict=strict_count, planes_geometry_separable=plane_summary(
                                      [row for row in rows if row["archived_geometry_separable"]]))
            results[scene]["sources"]["plane_nominee_sha256"] = frozen["proposals"]

    result = dict(schema_version=1, r3_protocol_sha256=digest, script_sha256=sha(Path(__file__)),
                  scenes=results, strict_pairs=len(collapsed), exact_equal=sum(row["exact_equal"] for row in collapsed),
                  collapse=collapse_summary(collapsed),
                  scope="R3 frozen outputs; no inference or inspection of held-out imagery or geometric truth.",
                  collapse_definition="The hard-overwrite category requires the same crop pixel, matches to both saved map depths and exact equality to every archived anchor depth at that pixel. Pre-overwrite depths were not stored; the attribution cannot prove that the depths would have differed without the assignment.")
    if plane:
        result.update(planes=plane_summary(separated), planes_geometry_separable=plane_summary(
                          [row for row in separated if row["archived_geometry_separable"]]),
                      plane_nominees=sum(r["plane_nominees"] for r in results.values()),
                      plane_strict=sum(r["plane_strict"] for r in results.values()),
                      frozen_plane_receipt_sha256=master_sha, census_sha256=sha(census_path),
                      plane_definition="R3 input checks mean unavailable (0), all projected correspondences within 1.5 px with positive depth (+1), or at least one failure (-1). Flags are nonexclusive. Missing correspondence does not establish actual physical visibility; no frozen localization intervals are available. Neighbor fit support without a query witness is still measured support nearby. The geometry-separable membership is inherited from the prior census and includes geometric projection into additional calibrated cameras, with no image or depth truth used here.")
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "candidate_audit.json"
    if summary.exists() and read_json(summary) != result:
        raise ValueError(f"Choose a fresh output directory for revised evidence: {out}")
    write_csv(out / "candidate_collapse.csv", collapsed)
    if plane:
        write_csv(out / "plane_candidate_reasons.csv", separated)
    write_text(summary, lambda handle: json.dump(result, handle, indent=2, allow_nan=False))
    print(json.dumps(dict(output=str(summary), strict_pairs=len(collapsed), collapse=result["collapse"],
                          planes=result.get("planes"), geometry_separable=result.get("planes_geometry_separable")),
                     ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allowed-root", "registered", "assets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plane-root", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
