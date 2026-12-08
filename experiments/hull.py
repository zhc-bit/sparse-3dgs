"""Intersect frozen hidden cells with their floating-point track hull at zero extra calls."""
import cv2
import numpy as np

from e1.evaluate import audit_targets, score
from e1.io import load_npz, sha, write_json
from .routes import TOLERANCE_M, arguments, cases


def restrict(prediction, tracks, box):
    xyz = prediction["hidden_xyz"]
    if not len(xyz):
        return dict(prediction)
    pts = np.asarray(tracks).reshape(-1, 3)
    pts = pts[((pts >= box[0]) & (pts <= box[1])).all(1)]
    if not len(pts):
        raise ValueError("nonempty layer has no supporting tracks")
    z = np.median(pts[:, 2])
    pts = pts[np.abs(pts[:, 2] - z) < .045 * z]
    if len(pts) < 5 or np.linalg.matrix_rank(pts[:, :2] - pts[:, :2].mean(0)) < 2:
        raise ValueError("frozen layer lacks the support required by E1")
    hull = cv2.convexHull(pts[:, :2].astype(np.float32))
    keep = np.array([cv2.pointPolygonTest(hull, tuple(map(float, q[:2])), False) >= 0
                     for q in xyz], dtype=bool)
    out = dict(prediction)
    for key in ("hidden_xyz", "hidden_tangent", "hidden_scale", "hidden_alpha"):
        out[key] = prediction[key][keep]
    return out


def main(argv=None):
    a = arguments("hull", argv)
    rows = []
    for case in cases(a):
        for policy in ("active", "fixed"):
            out = a.out / case.family / case.name / policy
            out.mkdir(parents=True)
            rec = case.state["policies"][policy]
            tracks = case.path / rec["directory"] / "tracks.npz"
            pred = load_npz(case.prediction(policy))
            alt = restrict(pred, load_npz(tracks)["hidden_xyz"], case.scene["hidden_box"])
            np.savez_compressed(out / "prediction.npz", **alt)
            audit = audit_targets(case.scene, case.world())
            raw, strict = [score(case.scene, case.init, p, *audit, TOLERANCE_M)["hidden"]
                           for p in (pred, alt)]
            write_json(out / "metrics.json", dict(parent=str(case.path / "run.json"),
                       policy=policy, raw=raw, strict=strict, tracks_sha256=sha(tracks),
                       source_sha256=rec["sha256"], sha256=sha(out / "prediction.npz")))
            rows.append([case.family, case.name, policy, raw, strict])
            write_json(a.out / "progress.json", rows)
        print(case.family, case.name, flush=True)
    write_json(a.out / "summary.json", rows)


if __name__ == "__main__":
    main()
