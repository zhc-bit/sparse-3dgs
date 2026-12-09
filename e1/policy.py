"""E1 local-patch policy. No scan, world, ground-truth depth or video at planning time."""
import cv2
import numpy as np

from .initialize import make_surfels
from .io import backproject, project

# A predeclared fixed direction, then its alternatives. All trajectories cost one clip.
DIRECTIONS = {'down': (0, 1), 'right': (1, 0), 'up': (0, -1), 'left': (-1, 0)}


def target_features(data):
    m = cv2.erode(data['weak'].astype('uint8'), np.ones((5, 5), np.uint8))
    c = cv2.goodFeaturesToTrack(cv2.cvtColor(data['images'][0], cv2.COLOR_RGB2GRAY),
                                96, .01, 4, mask=m)
    return np.empty((0, 2)) if c is None else c[:, 0, :].astype(float)


def motion(name, baseline):
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError('positive metric baseline needed')
    E = np.tile(np.eye(4), (16, 1, 1))
    E[:, :2, 3] = -np.linspace(0, baseline, 16)[:, None] * DIRECTIONS[name]
    return E


def lattice(box, resolution=32):
    lo, hi = box
    step = (hi[:2] - lo[:2]) / resolution
    x, y = np.meshgrid(*[lo[i] + (np.arange(resolution) + .5) * step[i] for i in range(2)])
    return np.stack([x.ravel(), y.ravel()], axis=-1), step


def raster(points, K, E):
    uv, z = project(points, K, E)
    inside = (z > 0) & ((uv >= 0) & (uv < 255)).all(1)
    uv = np.rint(uv[inside]).astype(int)
    buf = np.full((256, 256), np.inf, np.float32)
    np.minimum.at(buf, (uv[:, 1], uv[:, 0]), z[inside])
    return cv2.erode(buf, np.ones((3, 3), np.uint8))


def visible(xyz, K, E, buf):
    uv, z = project(xyz, K, E)
    ok = ((uv >= 5) & (uv < 251)).all(1) & (z > 0)
    u, v = np.rint(uv[ok]).astype(int).T
    ok[ok] &= buf[v, u] >= z[ok] * .985
    return ok


def plan(data, init, baseline):
    K, z = data['K'][0], init['depth']
    valid = np.isfinite(z)
    bg = valid & ~data['weak']
    y, x = np.nonzero(bg)
    xyz = backproject(np.c_[x, y], z[bg], K)
    # Subsample only the question set, never the common occluding surfaces.
    vu = np.argwhere(valid & data['weak'])
    if len(vu) == 0:
        raise ValueError('weak patch lacks a finite metric prior')
    vu = vu[::max(len(vu) // 150, 1)]
    depths = z[tuple(vu.T)]
    candidates = [backproject(vu[:, ::-1], depths * f, K) for f in (.89, 1.11)]
    box = data['hidden_box']
    xy, _ = lattice(box, 10)
    # Test a possible surface vs empty. Do not ask to reveal already visible cells.
    possible = np.vstack([np.c_[xy, np.full(len(xy), d)] for d in
                          np.linspace(box[0, 2], box[1, 2], 5)[1:-1]])
    origin = np.eye(4)
    hidden = possible[~visible(possible, K, origin, raster(xyz, K, origin))]
    rankings = {}
    for direction in DIRECTIONS:
        route = motion(direction, baseline)
        values = []
        for E in route[[5, 10, 15]]:
            buf = raster(xyz, K, E)
            shared = visible(candidates[0], K, E, buf) & visible(candidates[1], K, E, buf)
            displacement = np.linalg.norm(project(candidates[0], K, E)[0] -
                                          project(candidates[1], K, E)[0], axis=1)
            weak = float(np.mean(shared * np.minimum(displacement / 4., 1.)))
            reveal = float(visible(hidden, K, E, buf).mean()) if len(hidden) else 0.
            anchors = visible(init['anchor_xyz'], K, E, buf)
            values.append((weak, reveal, float(anchors.mean()) if len(anchors) else 0.))
        w, h, a = np.mean(values, axis=0)
        rankings[direction] = dict(weak=float(w), reveal=float(h), anchors=float(a),
                                   score=float((w + h) * .5 * min(1., a/.45)))
    return max(rankings, key=lambda d: rankings[d]['score']), rankings


def hidden_patch(points, data, init, diagnostics=None):
    # Fit a distinct fronto-parallel layer over supported cells only. The mask
    # and returned cell areas describe an XY patch, not an arbitrary mesh HD.
    box = data['hidden_box']
    xy, step = lattice(box)
    pts = np.asarray(points).reshape(-1, 3)
    empty = np.empty((0, 3))
    pts = pts[((pts >= box[0]) & (pts <= box[1])).all(1)]
    if diagnostics is not None:
        diagnostics.update(in_box=len(pts), reason="fewer_than_five_in_box")
    if len(pts) < 5:
        return empty
    z = np.median(pts[:, 2])
    pts = pts[np.abs(pts[:, 2] - z) < .045*z]
    if diagnostics is not None:
        diagnostics.update(plane_median_m=float(z), inliers=pts.tolist(),
                           reason="insufficient_planar_support")
    if len(pts) < 5 or np.linalg.matrix_rank(pts[:, :2] - pts[:, :2].mean(0)) < 2:
        return empty
    # Require local neighbourhood support AND convex-hull inclusion.
    hull = cv2.convexHull(((pts[:, :2] - box[0, :2])/step - .5).astype(np.float32))
    mask = np.zeros((32, 32), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
    near = np.min(np.linalg.norm((xy[:, None] - pts[None, :, :2])/step, axis=-1), 1)
    uvxy = xy[(near <= 4) & mask.ravel().astype(bool)]
    layer = np.c_[uvxy, np.full(len(uvxy), np.median(pts[:, 2]))]
    if diagnostics is not None:
        diagnostics.update(before_layer_guard=layer.tolist(), rejected_by_view=[])
    # All three input views must have a known nearer surface in the current
    # chart. This finite z-buffer guard is not a global visibility certificate.
    depth = init['depth']
    y, x = np.nonzero(np.isfinite(depth) & ~data['weak'])
    fg = backproject(np.c_[x, y], depth[y, x], data['K'][0])
    for K, E in zip(data['K'], data['w2c']):
        pix, z = project(layer, K, E)
        inside = ((pix >= 0) & (pix < 255)).all(1) & (z > 0)
        u, v = np.rint(pix[inside]).astype(int).T
        keep = (z > 0) & ~inside
        keep[inside] = raster(fg, K, E)[v, u] < z[inside] * .98
        if diagnostics is not None:
            diagnostics["rejected_by_view"].append(layer[~keep].tolist())
        layer = layer[keep]
    if diagnostics is not None:
        diagnostics.update(reason="accepted" if len(layer) else "all_cells_rejected",
                           accepted=len(layer), cell_area_m2=float(step.prod()))
    return layer


def update(data, init, read, *, hidden_diagnostics=None):
    depth = init['depth'].copy()
    weak = data['weak'] & np.isfinite(depth)
    base_z = float(np.median(depth[weak]))
    choices = base_z * np.array([.89, 1., 1.11])
    action = 'keep'
    layer = np.empty((0, 3))
    reason = 'no_video'
    if read is not None:
        reason = 'insufficient_support'
        estimates = np.asarray(read['weak_xyz']).reshape(-1, 3)[:, 2]
        estimates = estimates[np.isfinite(estimates) & (estimates > 0)]
        if len(estimates) >= 5:
            losses = np.median(abs(estimates[:, None] - choices), axis=0)
            best, second = np.argsort(losses)[:2]
            if losses[best] < .055*base_z and losses[second]-losses[best] > .025*base_z:
                reason = 'joint_depth'
                if best != 1:
                    tentative = depth.copy()
                    tentative[weak] *= choices[best] / base_z
                    if protects(data, init, tentative):
                        depth = tentative
                        action = ('near', 'keep', 'far')[best]
                    else:
                        reason = 'protected_ray_conflict'
            else:
                reason = 'ambiguous_or_outside_candidates'
        layer = hidden_patch(read['hidden_xyz'], data, init, diagnostics=hidden_diagnostics)
    if not np.array_equal(depth[~weak], init['depth'][~weak], equal_nan=True):
        raise RuntimeError('protected surface changed')
    surfels = make_surfels(data['images'][0], data['K'][0], depth, data['labels'])
    _, step = lattice(data['hidden_box'])
    out = dict(depth=depth, weak_candidates_m=choices, hidden_xyz=layer,
               hidden_tangent=np.tile(np.eye(3)[:2], (len(layer), 1, 1)),
               hidden_scale=np.tile(step * .6, (len(layer), 1)),
               hidden_alpha=np.full(len(layer), .5), **surfels)
    return out, dict(weak_action=action, weak_reason=reason, hidden_cells=len(layer),
                     hidden_action='new_layer_prior' if len(layer) else 'keep_empty',
                     geometry_source='video_prior' if action != 'keep' else 'initialization')


def protects(data, init, trial):
    # Work on measured anchors in views in which the parent does not occlude
    # them. A newly nearer patch must not cover those anchors.
    z = init['depth']
    y, x = np.nonzero(data['weak'] & np.isfinite(z))
    old, new = [backproject(np.c_[x, y], v[y, x], data['K'][0]) for v in (z, trial)]
    u, v = np.rint(init['anchor_uv']).astype(int).T
    if np.any(data['weak'][v, u] & (np.abs(trial[v, u] - z[v, u]) > .02*z[v, u])):
        return False
    for K, E in zip(data['K'], data['w2c']):
        q, a = project(init['anchor_xyz'], K, E)
        valid = (a > 0) & ((q >= 0) & (q < 255)).all(1)
        j, i = np.rint(q[valid]).astype(int).T
        was_clear = raster(old, K, E)[i, j] >= .98 * a[valid]
        now_hidden = raster(new, K, E)[i, j] < .98 * a[valid]
        if (was_clear & now_hidden).any():
            return False
    return True
