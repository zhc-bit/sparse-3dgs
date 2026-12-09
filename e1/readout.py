"""Recover video geometry without accepting camera commands as measurements.

All locations are OpenCV pixel centres, world coordinates are in metres in
the real reference camera. A disocclusion is only a proposal for evaluation.
"""
from itertools import product

import cv2
import numpy as np


def _xy(a, dim):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return np.empty((0, dim))
    if a.ndim != 2 or a.shape[1] != dim or not np.isfinite(a).all():
        raise ValueError(f"expected finite [N,{dim}]")
    return a


def _inside(p, shape, margin=5):
    h, w = shape
    return ((p[:, 0] >= margin) & (p[:, 0] < w - margin)
            & (p[:, 1] >= margin) & (p[:, 1] < h - margin))


_OFFSETS = np.array(list(product(range(-4, 5), repeat=2)), np.float32)


def _similarity(a, b, p, q):
    """Batched zero-mean NCC over patches centred at subpixel locations."""
    def centered(image, points):
        coords = points.astype(np.float32)[:, None, :] + _OFFSETS
        patches = cv2.remap(image, coords, None, cv2.INTER_LINEAR).astype(float)
        return patches - patches.mean(1, keepdims=True)

    x, y = centered(a, p), centered(b, q)
    return (x*y).mean(1) / np.maximum(1e-8, x.std(1)*y.std(1))


def _pair(a, b, p, guess=None):
    kw = dict(winSize=(15, 15), maxLevel=2 if guess is None else 0,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01))
    points = np.ascontiguousarray(p, np.float32).reshape(-1, 1, 2)
    flag = 0 if guess is None else cv2.OPTFLOW_USE_INITIAL_FLOW
    start = None if guess is None else np.array(guess, np.float32, copy=True).reshape(-1, 1, 2)
    q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, points, start, flags=flag, **kw)
    rev = None if guess is None else points.copy()
    r, t, _ = cv2.calcOpticalFlowPyrLK(b, a, q, rev, flags=flag, **kw)
    good = ((s.ravel() == 1) & (t.ravel() == 1)
            & (np.linalg.norm((r - points).reshape(-1, 2), axis=1) < .9)
            & _inside(q.reshape(-1, 2), b.shape))
    return q.reshape(-1, 2), good


def _tracks(gray, seed, points):
    """Walk in both directions, rechecking against the original patch."""
    xy = np.full((len(gray), len(points), 2), np.nan)
    valid = np.where(_inside(points, gray[seed].shape))[0]
    xy[seed, valid] = points[valid]
    for step in (1, -1):
        ids = valid.copy()
        for j in range(seed + step, len(gray) if step == 1 else -1, step):
            if not len(ids):
                break
            q, ok = _pair(gray[j-step], gray[j], xy[j-step, ids])
            ids, q = ids[ok], q[ok]
            if not len(ids):
                break
            q, ok = _pair(gray[seed], gray[j], points[ids], q)
            if ok.any():
                ok[ok] = _similarity(gray[seed], gray[j], points[ids[ok]], q[ok]) > .55
            ids = ids[ok]
            xy[j, ids] = q[ok]
    return xy


def _project(xyz, pose, K):
    cam = xyz @ pose[:3, :3].T + pose[:3, 3]
    ph = cam @ K.T
    return ph[:, :2] / np.maximum(ph[:, 2:3], 1e-9), cam[:, 2]


def _camera(K, xyz, uv, check, shape):
    valid = np.isfinite(uv).all(1)
    fit_ids = np.where(valid & ~check)[0]
    hold_ids = np.where(valid & check)[0]
    stats = {"fit": len(fit_ids), "held": len(hold_ids)}

    def reject(reason):
        return None, dict(stats, reason=reason)

    if len(fit_ids) < 6 or len(hold_ids) < 3:
        return reject("anchor_support")
    try:
        ok, rv, tv, inliers = cv2.solvePnPRansac(
            xyz[fit_ids], uv[fit_ids], K, None, iterationsCount=150,
            reprojectionError=2., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < max(6, .55 * len(fit_ids)):
            return reject("pnp_consensus")
        ii = fit_ids[inliers.ravel()]
        stats["inliers"] = len(ii)
        s = np.linalg.svd(xyz[ii] - xyz[ii].mean(0), compute_uv=False)
        hull = cv2.convexHull(uv[ii].astype(np.float32))
        if s[-1] < .002*s[0] or cv2.contourArea(hull) < .02*np.prod(shape):
            return reject("anchor_geometry")
        rv, tv = cv2.solvePnPRefineLM(xyz[ii], uv[ii], K, None, rv, tv)
        if not np.isfinite(np.r_[rv, tv]).all():
            return reject("pnp_nonfinite")
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
        pred, z = _project(xyz, pose, K)
        if (z[ii] <= 0).any() or (z[hold_ids] <= 0).any():
            return reject("cheirality")
        err = np.linalg.norm(pred[hold_ids] - uv[hold_ids], axis=1)
        stats.update(held_median_px=float(np.median(err)), held_p90_px=float(np.percentile(err, 90)))
        if stats["held_median_px"] > 1.25 or stats["held_p90_px"] > 2.5:
            return reject("held_reprojection")
        return pose, dict(stats, reason="ok")
    except cv2.error:
        return reject("pnp_error")


def _triangulate(K, poses, points, seed, noise, trace=None):
    """Constrain all frames to a single depth on the seed camera's ray."""
    use = np.isfinite(points).all(1) & np.isfinite(poses).all((1, 2))
    if trace is not None:
        trace.update(seed=int(seed), tracked=np.flatnonzero(np.isfinite(points).all(1)).tolist(),
                     effective=np.flatnonzero(use).tolist(), reason="insufficient_frames")
    if use.sum() < 4 or not use[seed]:
        return None
    rot, trans = poses[seed, :3, :3], poses[seed, :3, 3]
    origin = -rot.T @ trans
    ray = rot.T @ np.linalg.solve(K, np.r_[points[seed], 1.])
    P = K @ poses[use, :3]
    a, b = P[:, :, :3] @ ray, P[:, :, :3] @ origin + P[:, :, 3]
    observed = points[use]
    A = a[:, :2] - observed * a[:, 2:]
    B = observed * b[:, 2:] - b[:, :2]
    denom = (A*A).sum()
    if trace is not None:
        observed_poses = poses[use]
        centers = -(observed_poses[:, :3, :3].transpose(0, 2, 1)
                    @ observed_poses[:, :3, 3, None])[..., 0]
        bearings = np.linalg.solve(K, np.column_stack((observed, np.ones(len(observed)))).T).T
        bearings = (observed_poses[:, :3, :3].transpose(0, 2, 1) @ bearings[..., None])[..., 0]
        bearings /= np.linalg.norm(bearings, axis=1, keepdims=True)
        trace.update(baseline_m=float(np.linalg.norm(centers-origin, axis=1).max()),
                     angle_deg=float(np.degrees(np.arccos(np.clip(bearings @ (ray/np.linalg.norm(ray)), -1., 1.))).max()),
                     reason="degenerate_rays")
    if denom < 1e-10 or np.min(a[:, 2]) <= 0:
        return None
    z = (A*B).sum() / denom
    ph = z*a + b
    if trace is not None:
        trace.update(fit_depth_m=float(z), reason="cheirality")
    if z <= 0 or (ph[:, 2] <= 0).any():
        return None
    projection = ph[:, :2] / ph[:, 2:]
    # Subtract the image motion explained by rotation alone.
    parallax = np.linalg.norm(projection - a[:, :2]/a[:, 2:], axis=1)
    err = np.linalg.norm(projection - observed, axis=1)
    rms = np.sqrt(np.mean(err**2))
    required = max(2.0, 2.5*float(np.median(noise[use])), 3*rms)
    if trace is not None:
        trace.update(rms_px=float(rms), p90_px=float(np.percentile(err, 90)),
                     max_parallax_px=float(parallax.max()), required_px=float(required),
                     reason="parallax" if np.sum(parallax >= required) < 2 else "reprojection")
    if np.sum(parallax >= required) < 2 or rms > 1.3 or np.percentile(err, 90) > 2.0:
        return None
    if trace is not None:
        trace["reason"] = "ok"
    return origin + ray*z, float(rms)


def _discover(gray, K, poses, noise, box, reference_depth, traces=None, tracker=_tracks):
    corners = np.array(list(product(*box.T)))
    found = {}
    diag = dict(seeds=0, in_box=0, visible_rejected=0, behind_foreground=0)
    # Probe different points on the path including the last usable frame.
    available = np.where(np.isfinite(poses).all((1, 2)))[0]
    available = available[available > 0]
    if not len(available):
        return [], diag
    for seed in np.unique(available[np.linspace(0, len(available)-1, 5, dtype=int)])[::-1]:
        uv, depth = _project(corners, poses[seed], K)
        if depth.min() <= 0:
            continue
        mask = np.zeros_like(gray[seed])
        hull = cv2.convexHull(np.clip(uv, -1e5, 1e5).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        pts = cv2.goodFeaturesToTrack(gray[seed], 100, .015, 4., mask=mask, blockSize=5)
        if pts is None:
            continue
        pts = pts.reshape(-1, 2)
        diag["seeds"] += len(pts)
        tracks = tracker(gray, seed, pts)
        for j, p in enumerate(pts):
            trace = {"kind": "hidden", "uv": p.tolist()} if traces is not None else None
            if trace is not None:
                traces.append(trace)
            fit = _triangulate(K, poses, tracks[:, j], seed, noise, trace)
            if fit is None:
                continue
            X, rms = fit
            if trace is not None:
                trace.update(xyz=X.tolist(), discovery="outside_box")
            if (X < box[0]).any() or (X > box[1]).any():
                continue
            diag["in_box"] += 1
            if trace is not None:
                trace["discovery"] = "reference_visible_or_unsupported"
            q = (K @ X)[:2] / X[2]
            if _inside(q[None], gray[0].shape, 0)[0]:
                if not _inside(q[None], gray[0].shape)[0]:
                    continue  # insufficient support for the appearance check
                if reference_depth is not None:
                    u, v = np.rint(q).astype(int)
                    first = reference_depth[v, u]
                    if np.isfinite(first) and first > 0:
                        if X[2] <= first*1.02:
                            diag["visible_rejected"] += 1
                            continue
                        diag["behind_foreground"] += 1
                if (np.linalg.norm(tracks[0, j]-q) < 2.
                        or _similarity(gray[seed], gray[0], p[None], q[None])[0] > .55):
                    diag["visible_rejected"] += 1
                    continue
            cell = tuple(np.floor(q/4).astype(int))
            if trace is not None:
                trace.update(discovery="passed", cell=np.asarray(cell).tolist())
            if cell not in found or rms < found[cell][2]:
                found[cell] = X, q, rms
    return list(found.values()), diag


def read_video(reference, frames, K, anchor_xyz, anchor_uv, target_uv,
               hidden_box, *, reference_depth=None, verified_camera=None, trace_tracks=False,
               target_tracker=_tracks):
    """Return tracked weak points, newly visible candidates and recovered w2c.

    A missing pose has 16 NaN entries. Empty points denote abstention. K and
    anchor pixels must use the same post-crop calibration as the RGB images.
    Input frames contain the generated first frame as well as the later ones.
    """
    ref, clip = np.asarray(reference), np.asarray(frames)
    if (ref.ndim != 3 or ref.shape[-1] != 3 or clip.ndim != 4 or
            clip.shape[1:] != ref.shape or ref.dtype != np.uint8 or clip.dtype != np.uint8):
        raise ValueError("reference and frames must be same-resolution RGB uint8")
    K = np.asarray(K, float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.isclose(K[0, 1], 0)):
        raise ValueError("expected calibrated pinhole intrinsics")
    X, uv, targets = _xy(anchor_xyz, 3), _xy(anchor_uv, 2), _xy(target_uv, 2)
    if len(X) != len(uv) or (X[:, 2] <= 0).any():
        raise ValueError("anchor pixel and positive-depth world rows must correspond")
    if reference_depth is not None:
        reference_depth = np.asarray(reference_depth, float)
        if reference_depth.shape != ref.shape[:2]:
            raise ValueError("reference_depth shape mismatch")
    if hidden_box is not None:
        hidden_box = _xy(hidden_box, 3)
        if (len(hidden_box) != 2 or hidden_box[0, 2] <= 0 or
                np.any(hidden_box[1] <= hidden_box[0])):
            raise ValueError("expected ordered metric 3D search box in front of camera")
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (ref, *clip)]
    rng = np.random.default_rng(23)
    # Never put two measurements of the same source pixel in different folds.
    _, unique = np.unique(np.rint(uv).astype(int), axis=0, return_index=True)
    order = rng.permutation(np.sort(unique))[:384]
    X, uv = X[order], uv[order]
    check = np.arange(len(X)) % 3 == 0
    poses = np.full((len(gray), 4, 4), np.nan)
    poses[0] = np.eye(4)
    noise = np.zeros(len(gray))
    diagnostics = dict(frame_checks=[], anchors=len(X), targets=len(targets))
    if verified_camera is None:
        tracked = _tracks(gray, 0, uv)
    else:
        recovered, checks = verified_camera
        if np.shape(recovered) != (len(clip), 4, 4) or len(checks) != len(clip):
            raise ValueError("Invalid independently verified camera stream")
    for j in range(1, len(gray)):
        if verified_camera is None:
            pose, info = _camera(K, X, tracked[j], check, gray[0].shape)
        else:
            info = checks[j-1]
            matrix = recovered[j-1]
            if info["reason"] == "ok":
                if not np.isfinite(matrix).all() or not np.isfinite(info["held_p90_px"]):
                    raise ValueError("Invalid accepted camera")
                pose = matrix
            else:
                if not np.isnan(matrix).all():
                    raise ValueError("Rejected camera must be missing")
                pose = None
        diagnostics["frame_checks"].append(info)
        if pose is not None:
            poses[j] = pose
            noise[j] = info["held_p90_px"]
    diagnostics["valid_poses"] = int(np.isfinite(poses[1:, 0, 0]).sum())
    weak, hidden = [], []
    traces = [] if trace_tracks else None
    if trace_tracks:
        diagnostics["target_tracks"] = traces
    if diagnostics["valid_poses"] >= 3:
        tracks = target_tracker(gray, 0, targets)
        for j, p in enumerate(targets):
            trace = {"kind": "weak", "uv": p.tolist()} if trace_tracks else None
            if trace_tracks:
                traces.append(trace)
            fit = _triangulate(K, poses, tracks[:, j], 0, noise, trace)
            if fit is not None:
                weak.append((fit[0], p, fit[1]))
        if hidden_box is not None:
            hidden, diagnostics["discovery"] = _discover(
                gray, K, poses, noise, hidden_box, reference_depth, traces, target_tracker)
    diagnostics.update(weak_points=len(weak), hidden_proposals=len(hidden))
    out = dict(poses=poses[1:], diagnostics=diagnostics)
    for kind, rows in (("weak", weak), ("hidden", hidden)):
        out[kind+"_xyz"] = np.array([r[0] for r in rows], float).reshape(-1, 3)
        out[kind+"_uv"] = np.array([r[1] for r in rows], float).reshape(-1, 2)
        out[kind+"_rms_px"] = np.array([r[2] for r in rows], float)
    return out
