"""Controlled R4-B first-hit tests with synthetic geometry and ideal readouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FOCAL_PX = 500.0
CENTER_PX = 127.5
IMAGE_SIZE = 256
ANCHOR_HALF_INTERVAL_M = 0.002
MIN_PROJECTION_GAP_PX = 4.0
MIN_DEPTH_GAP_M = 0.005
READOUT_TOLERANCE_PX = 1.5
REQUIRED_VIEWS = 2
VIRTUAL_CAMERAS = (-0.24, -0.16, 0.16, 0.24)
FIRST_HIT_EPS_M = 1e-7


def sheet(xlim, ylim, depth, n=2):
    x, y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    z = depth(x, y) if callable(depth) else np.full_like(x, depth)
    verts = np.stack((x, y, z), axis=-1)
    a, b = verts[:-1, :-1], verts[:-1, 1:]
    c, d = verts[1:, :-1], verts[1:, 1:]
    return np.stack((np.stack((a, b, d), 2), np.stack((a, d, c), 2)), 2).reshape(-1, 3, 3)


def camera_origin(camera_x):
    return np.array([camera_x, 0.0, 0.0])


def project(point, cam_x):
    local = point - camera_origin(cam_x)
    return FOCAL_PX * local[:2] / local[2] + CENTER_PX


def first_hit(triangles, pixel, cam_x):
    """Return nearest positive depth for one optical ray without backface culling."""
    ray = np.array([*(np.asarray(pixel) - CENTER_PX) / FOCAL_PX, 1.0])
    start = camera_origin(cam_x)
    a, b, c = triangles.transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    p = np.cross(ray, e2)
    det = np.einsum("ij,ij->i", e1, p)
    nonparallel = np.abs(det) > 1e-12
    s = start - a
    q = np.cross(s, e1)
    inverse = np.divide(1., det, out=np.zeros_like(det), where=nonparallel)
    u = np.einsum("ij,ij->i", s, p) * inverse
    v = (q @ ray) * inverse
    optical_z = np.einsum("ij,ij->i", e2, q) * inverse
    valid = nonparallel & (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10) & (optical_z > 0)
    return float(np.min(optical_z[valid])) if valid.any() else None


def anchor_evidence(mesh, xyz, camera_x):
    uv = project(xyz, camera_x)
    z = first_hit(mesh, uv, camera_x)
    if z is None:
        raise ValueError("No known foreground at the synthetic anchor")
    low, high = z - ANCHOR_HALF_INTERVAL_M, z + ANCHOR_HALF_INTERVAL_M
    return dict(camera_x_m=camera_x, uv_px=uv.tolist(), interval_mm=[1000 * low, 1000 * high])


def check_anchor(mesh, anchor):
    z = first_hit(mesh, anchor["uv_px"], anchor["camera_x_m"])
    low, high = anchor["interval_mm"]
    ok = z is not None and low <= 1000 * z <= high
    return dict(first_hit_mm=None if z is None else 1000 * z, passes=ok)


def event_readout(mesh, event, cam_x):
    target_uv = project(event, cam_x)
    if not ((target_uv >= 0) & (target_uv <= IMAGE_SIZE - 1)).all():
        return dict(event_uv_px=target_uv.tolist(), visible=False, status="outside_crop", first_hit_mm=None)
    z = first_hit(mesh, target_uv, cam_x)
    visible = bool(z is not None and abs(z - event[2]) <= FIRST_HIT_EPS_M)
    if visible:
        status = "target_first_hit"
    elif z is not None and z < event[2] - FIRST_HIT_EPS_M:
        status = "occluded_by_earlier_hit"
    else:
        status = "no_target_first_hit"
    return dict(event_uv_px=target_uv.tolist(), visible=visible, status=status,
                first_hit_mm=None if z is None else 1000 * z)


def evaluate(name, hypotheses, truth, anchor_sites, expected):
    evidence = [anchor_evidence(hypotheses[truth][0], xyz, cam) for xyz, cam in anchor_sites]
    checks = [[check_anchor(mesh, anchor) for anchor in evidence] for mesh, _ in hypotheses]
    compatible = [i for i, row in enumerate(checks) if all(x["passes"] for x in row)]
    input_only = compatible[0] if len(compatible) == 1 else None
    depth_gap = float(abs(hypotheses[0][1][2] - hypotheses[1][1][2]))

    views = []
    votes = [0, 0]
    for cam in VIRTUAL_CAMERAS:
        predictions = [event_readout(mesh, event, cam) for mesh, event in hypotheses]
        a, b = (np.array(pred["event_uv_px"]) for pred in predictions)
        gap = float(np.linalg.norm(a - b))
        allowed = (len(compatible) == 2 and depth_gap > MIN_DEPTH_GAP_M and
                   all(pred["visible"] for pred in predictions) and gap >= MIN_PROJECTION_GAP_PX)
        predicted_truth = predictions[truth]
        ideal_readout = predicted_truth["event_uv_px"] if allowed else None
        matches = [float(np.linalg.norm(np.array(ideal_readout) - pred["event_uv_px"])) <=
                   READOUT_TOLERANCE_PX if allowed else False for pred in predictions]
        if sum(matches) == 1:
            votes[matches.index(True)] += 1
        views.append(dict(camera_x_m=cam, projections=predictions, projection_gap_px=gap,
                          admissible=allowed, ideal_readout_px=ideal_readout, supports_candidate=matches))

    selected = input_only
    source = "input_anchor_intervals" if selected is not None else "abstain"
    confirmed = [i for i, count in enumerate(votes) if count >= REQUIRED_VIEWS and votes[1-i] == 0]
    if selected is None and len(confirmed) == 1:
        selected = confirmed[0]
        source = "ideal_visible_readout"

    if (selected, source) != expected:
        raise RuntimeError(f"Synthetic assertion failed for {name}: {(selected, source)} vs {expected}")
    anchor_differences = [abs(a["first_hit_mm"] - b["first_hit_mm"])
                          for a, b in zip(*checks) if a["first_hit_mm"] is not None and b["first_hit_mm"] is not None]
    max_anchor_difference = max(anchor_differences, default=None)
    same_anchors = len(anchor_differences) == len(evidence) and max_anchor_difference <= 1000 * FIRST_HIT_EPS_M
    if (name.startswith("shared_anchors") or name == "occluded_variants_abstain") and not same_anchors:
        raise RuntimeError(f"Alternatives were expected to share their input anchor first hits: {name}")
    return dict(name=name, truth_candidate=truth, event_points_m=[event.tolist() for _, event in hypotheses],
                candidate_depth_gap_mm=1000 * depth_gap, input_evidence=evidence, anchor_receipts=checks,
                input_first_hits_agree_within_numeric_tolerance=same_anchors,
                max_anchor_first_hit_difference_mm=max_anchor_difference, input_only_selected=input_only,
                input_compatible=compatible, ideal_virtual_views=views, ideal_view_votes=votes,
                selected=selected, decision=source)


def cases():
    broad = (-0.30, 0.30), (-0.24, 0.24)
    flat = sheet(*broad, 1.2)
    curved = sheet(*broad, lambda x, y: (1.2 - 0.12 * np.maximum(0, 1 - (x / .16) ** 2) *
                                       np.maximum(0, 1 - (y / .12) ** 2)), n=13)
    flat_point, curved_point = np.array([0., 0., 1.2]), np.array([0., 0., 1.08])
    lateral = [(np.array([x, 0., 1.2]), camera) for x in (-.20, .20) for camera in (-.06, 0., .06)]
    curved_pair = ((flat, flat_point), (curved, curved_point))
    thin = sheet((-.026, .026), (-.08, .08), 1.05)
    first_layer_pair = ((flat, flat_point), (np.concatenate((flat, thin)), np.array([0., 0., 1.05])))
    center = [(flat_point, camera) for camera in (-.06, 0., .06)]
    front = sheet((-.28, .28), (-.16, .16), .92)
    hidden_pair = tuple((np.concatenate((front, sheet((-.05, .05), (-.05, .05), z))),
                         np.array([0., 0., z])) for z in (1.22, 1.40))
    front_anchors = [(np.array([x, 0., .92]), camera) for x in (-.10, 0., .10)
                     for camera in (-.06, 0., .06)]
    return [
        evaluate("shared_anchors_curved_truth", curved_pair, 1, lateral, (1, "ideal_visible_readout")),
        evaluate("shared_anchors_flat_truth", curved_pair, 0, lateral, (0, "ideal_visible_readout")),
        evaluate("reject_false_foreground", first_layer_pair, 0, lateral + center, (0, "input_anchor_intervals")),
        evaluate("preserve_true_thin_sheet", first_layer_pair, 1, lateral + center, (1, "input_anchor_intervals")),
        evaluate("occluded_variants_abstain", hidden_pair, 0, front_anchors, (None, "abstain")),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = cases()
    payload = dict(synthetic_only=True, g1_status="not_evaluated",
                   scope="Known analytic geometry, pinhole cameras and noiseless ideal visible-event positions."
                         " No image/VLM/video model, DTU evidence or real-scene generation gate tested.",
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   settings=dict(image_size=IMAGE_SIZE, focal_px=FOCAL_PX, center_px=CENTER_PX,
                                 anchor_half_width_mm=1000 * ANCHOR_HALF_INTERVAL_M,
                                 first_hit_numeric_tolerance_mm=1000 * FIRST_HIT_EPS_M,
                                 min_depth_gap_mm=1000 * MIN_DEPTH_GAP_M, min_projection_gap_px=MIN_PROJECTION_GAP_PX,
                                 readout_tolerance_px=READOUT_TOLERANCE_PX, minimum_views=REQUIRED_VIEWS),
                   results=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for result in results:
        valid = sum(v["admissible"] for v in result["ideal_virtual_views"])
        print(result["name"], "anchor-compatible", result["input_compatible"], "admissible views", valid,
              "candidate", result["selected"], result["decision"], flush=True)


if __name__ == "__main__":
    main()

