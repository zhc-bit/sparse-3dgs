"""Calibrated E1 initializer. All lengths are in metres, images are undistorted RGB.

The reference camera is the world frame. Only image matches are triangulated.
The relative inverse-depth prior influences shape, never 3-D anchor provenance.
"""
from collections import deque

import numpy as np


def _anchors(K, rt, matches, labels):
    """Intersect two calibrated rays, then veto cheirality and reprojection failures."""
    h, w = labels.shape
    m = np.asarray(matches, dtype=np.float64)
    if m.shape == (0,):
        m = m.reshape(0, 5)
    if m.ndim != 2 or m.shape[1] != 5 or not np.isin(m[:, 0], [1, 2]).all():
        raise ValueError("matches must contain rows [1|2, u0, v0, u_src, v_src]")
    inside = np.isfinite(m).all(1) & (m[:, 1:] >= 0).all(1)
    inside &= (m[:, 1:] <= [w - 1, h - 1, w - 1, h - 1]).all(1)
    m = m[inside]
    ids = m[:, 0].astype(int)
    uv = m[:, 1:3]
    x, y = np.rint(uv).astype(int).T
    ri = rt[ids, :3, :3].transpose(0, 2, 1)
    c = -(ri @ rt[ids, :3, 3, None])[..., 0]
    inv = np.linalg.inv(K)
    ones = np.ones((len(m), 1))
    a = np.column_stack([uv, ones]) @ inv[0].T
    b = (ri @ inv[ids] @ np.column_stack([m[:, 3:], ones])[..., None])[..., 0]
    # Solve z0*a - z1*b = C1 by least squares. Reject near-parallel rays.
    aa, bb, ab, ac, bc = (np.sum(p * q, axis=1) for p, q in
                           [(a, a), (b, b), (a, b), (a, c), (b, c)])
    det = aa * bb - ab * ab
    good = (labels[y, x] > 0) & (det > aa * bb * np.sin(np.deg2rad(0.5))**2)
    z = (ac * bb - ab * bc) / np.where(good, det, 1.0)
    xyz = a * z[:, None]
    cam = (rt[ids, :3, :3] @ xyz[..., None])[..., 0] + rt[ids, :3, 3]
    good &= (z > 0) & (cam[:, 2] > 0)
    proj = (K[ids] @ cam[..., None])[..., 0]
    uv1 = proj[:, :2] / np.where(good, proj[:, 2], 1.0)[:, None]
    err = np.linalg.norm(uv1 - m[:, 3:], axis=1)
    good &= err <= 1.5
    # Collapse repeat matches per reference pixel. Retain separate depth modes
    # for later competition instead of letting them move the camera anchors.
    key = y * w + x
    order = np.lexsort((err, key))
    order = order[good[order]]
    _, starts = np.unique(key[order], return_index=True)
    low = np.minimum.reduceat(z[order], starts)
    high = np.maximum.reduceat(z[order], starts)
    conflict = high > low * 1.05
    chosen = order[starts[~conflict]]
    return dict(anchor_xyz=xyz[chosen], anchor_uv=uv[chosen],
                anchor_camera=ids[chosen], anchor_reprojection=err[chosen],
                ambiguous_uv=uv[order[starts[conflict]]],
                ambiguous_depth=np.column_stack([low[conflict], high[conflict]]))


def _affine(x, y):
    """Robust positive slope. Flat or inverted evidence does not fix scale."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2 or np.ptp(x) < 1e-6 * max(1., np.max(np.abs(x))):
        return None
    if np.ptp(y) < 1e-5 * np.max(y):
        return None
    A = np.column_stack([x, np.ones_like(x)])
    weight = np.ones_like(x)
    for _ in range(5):
        (s, b), _, rank, _ = np.linalg.lstsq(
            A * weight[:, None], y * weight, rcond=None)
        r = np.abs(s * x + b - y)
        scale = max(1e-8, np.median(r) * 1.4826)
        weight = np.sqrt(np.minimum(1., 1.345 * scale / np.maximum(1e-12, r)))
    return (s, b) if rank == 2 and np.isfinite([s, b]).all() and s > 0 else None


def _components(labels):
    """Connected charts. Reusing an ID across an occluder must not connect surfaces."""
    # Queue only horizontal runs, not individual pixels.
    h, w = labels.shape
    seen = np.zeros_like(labels, dtype=np.int32)
    current = 0
    starts = labels > 0
    starts[:, 1:] &= labels[:, 1:] != labels[:, :-1]
    for row, col in zip(*np.nonzero(starts)):
        if seen[row, col]:
            continue
        current += 1
        label = labels[row, col]
        todo = deque([(row, col)])
        while todo:
            y, x = todo.pop()
            if seen[y, x]:
                continue
            left = right = x
            while left and labels[y, left - 1] == label:
                left -= 1
            while right + 1 < w and labels[y, right + 1] == label:
                right += 1
            seen[y, left:right + 1] = current
            for yy in (y - 1, y + 1):
                if 0 <= yy < h:
                    reach = ((labels[yy, left:right + 1] == label) &
                             (seen[yy, left:right + 1] == 0))
                    for k in np.flatnonzero(reach & ~np.r_[False, reach[:-1]]):
                        todo.append((yy, left + k))
    return seen


def _surface(mono, labels, anchors):
    u, v = np.rint(anchors["anchor_uv"]).astype(int).T
    rho = 1. / anchors["anchor_xyz"][:, 2]
    affine = _affine(mono[v, u], rho)
    base = np.zeros_like(mono) if affine is None else affine[0] * mono + affine[1]
    chart = _components(labels)
    ids = chart[v, u]
    # Minimise the same-layer gradient mismatch by harmonic interpolation of
    # (rho - aligned_mono), with hard measured samples and no cross-chart edges.
    offsets = np.zeros(chart.max() + 1)
    supported = np.zeros_like(offsets, dtype=bool)
    residual = rho - base[v, u]
    for i in np.unique(ids):
        supported[i] = True
        offsets[i] = np.median(residual[ids == i])
    delta = offsets[chart]
    delta[v, u] = residual
    horizontal = (chart[:, 1:] == chart[:, :-1]) & (chart[:, 1:] > 0)
    vertical = (chart[1:] == chart[:-1]) & (chart[1:] > 0)
    for _ in range(64):
        # Damped Jacobi step with a zero-flux boundary at every cut.
        h = np.diff(delta, axis=1) * horizontal * 0.2
        d = np.diff(delta, axis=0) * vertical * 0.2
        delta[:, :-1] += h
        delta[:, 1:] -= h
        delta[:-1] += d
        delta[1:] -= d
        delta[v, u] = residual
    prior_ok = (chart > 0) & (affine is not None)
    inverse = base + delta
    valid = (supported[chart] | prior_ok) & (inverse > 1e-9) & np.isfinite(inverse)
    depth = np.full_like(inverse, np.nan)
    depth[valid] = 1. / inverse[valid]
    support = np.where(valid, np.where(supported[chart], 2, 1), 0).astype(np.uint8)
    return depth, support, np.array(affine if affine is not None else [np.nan, np.nan])


def make_surfels(image, K, depth, labels, stride=4):
    """Sample local tangent Gaussians in reference coordinates. Never bridge labels."""
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    h, w = depth.shape
    v, u = np.mgrid[:h, :w]
    valid = np.isfinite(depth) & (depth > 0) & (labels > 0)
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(K).T
    points = rays * np.where(valid, depth, 0)[..., None]

    def derivative(axis):
        diff = np.diff(points, axis=axis)
        first = (slice(None), slice(None, -1)) if axis else (slice(None, -1), slice(None))
        last = (slice(None), slice(1, None)) if axis else (slice(1, None), slice(None))
        left, right = labels[first], labels[last]
        ok = (left == right) & (left > 0)
        z0, z1 = depth[first], depth[last]
        ok &= (np.abs(z0 - z1) <= 0.10 * np.minimum(z0, z1))
        ok &= np.isfinite(z0) & np.isfinite(z1) & (z0 > 0) & (z1 > 0)
        out = np.zeros_like(points)
        count = np.zeros_like(depth)
        for ix in (first, last):
            out[ix] += diff * ok[..., None]
            count[ix] += ok
        valid[:] &= count > 0
        return out / np.maximum(count, 1)[..., None]

    tangent_u, tangent_v = derivative(1), derivative(0)
    use = valid & (u % stride == 0) & (v % stride == 0)
    xyz = points[use]
    jac = np.stack([tangent_u[use], tangent_v[use]], axis=-1)
    basis, singular, _ = np.linalg.svd(jac * stride, full_matrices=False)
    axes = basis.transpose(0, 2, 1)
    normal = np.cross(axes[:, 0], axes[:, 1])
    flip = (normal * xyz).sum(1) > 0
    normal[flip] *= -1
    axes[flip, 1] *= -1
    return dict(surfel_xyz=xyz, surfel_uv=np.column_stack([u[use], v[use]]),
                surfel_normal=normal, surfel_tangent=axes,
                surfel_scale=singular * 0.6, surfel_rgb=image[use].astype(np.float32) / 255.,
                surfel_alpha=np.full(len(xyz), .5, dtype=np.float32),
                surfel_label=labels[use])


def initialize(images, K, w2c, matches, mono, labels):
    """Return numeric arrays suitable for np.savez, with depth in metres."""
    images, labels = np.asarray(images), np.asarray(labels)
    K, rt, mono = (np.asarray(a, dtype=np.float64) for a in (K, w2c, mono))
    if mono.ndim != 2 or images.shape != (3, *mono.shape, 3) or images.dtype != np.uint8:
        raise ValueError("expected three RGB uint8 images matching the reference depth shape")
    if (labels.shape != mono.shape or labels.dtype.kind not in "iub" or
            np.any(labels < 0) or not np.isfinite(mono).all()):
        raise ValueError("expected nonnegative integer layer IDs and finite relative depth")
    if (K.shape != (3, 3, 3) or rt.shape != (3, 4, 4) or
            not np.isfinite(rt).all() or not np.isfinite(K).all() or
            not np.allclose(K[:, 2], [0, 0, 1]) or (K[:, [0, 1], [0, 1]] <= 0).any() or
            not np.allclose(rt[:, 3], [0, 0, 0, 1]) or not np.allclose(rt[0], np.eye(4), atol=1e-6)):
        raise ValueError("invalid calibrations or non-identity reference pose")
    rot = rt[:, :3, :3]
    if (not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rot), 1., atol=1e-5)):
        raise ValueError("expected rigid world-to-camera rotations")
    result = _anchors(K, rt, matches, labels)
    depth, support, affine = _surface(mono, labels, result)
    result.update(depth=depth, support=support, mono_affine=affine)
    result.update(make_surfels(images[0], K[0], depth, labels))
    return result
