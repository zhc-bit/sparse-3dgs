"""Input-only trajectory planning and time-dependent preference for two frozen depths."""
from itertools import combinations

import numpy as np

from e1 import policy
from e1.io import backproject, project
from . import cami_interface as cami, candidate_patch_match as patch, candidate_track_choice as choice


MOTIONS = ("positive", "negative", "stationary")
POLICIES = ("no_video", "fixed", "reveal", "weighted_disparity", "competition")
FRAMES = np.array([3, 7, 11, 15])
ORDERS = {"ordered": [0, 1, 2, 3], "static_first": [0, 0, 0, 0], "reverse": [3, 2, 1, 0]}
EXCLUDED = {"scan40": (128, 72), "scan106": (200, 80)}


def camera_support(reference, side, uv, depths, k_ref, k_side, pose):
    """Reproject the patch with both measured intrinsics and compare centred intensities."""
    px = uv[:, None, :] + patch.OFFSETS
    ref = patch.sample(reference, px)
    ref -= ref.mean(1, keepdims=True)
    ref_std = ref.std(1)
    result = []
    for z in depths.T:
        world = backproject(px.reshape(-1, 2), np.repeat(z, len(patch.OFFSETS)), k_ref)
        proj, cam_z = project(world, k_side, pose)
        proj = proj.reshape(px.shape)
        ok = ((proj >= 1) & (proj <= 254)).all((1, 2))
        ok &= (cam_z.reshape(ref.shape) > 0).all(1)
        alt = patch.sample(side, proj)
        alt -= alt.mean(1, keepdims=True)
        alt_std = alt.std(1)
        ok &= (ref_std >= 5) & (alt_std >= 5)
        val = np.full(len(uv), np.nan)
        val[ok] = (ref[ok] * alt[ok]).mean(1) / (ref_std[ok] * alt_std[ok])
        result.append(val)
    return np.stack(result, axis=-1)


def bank(scene, data, maps):
    """An 8x8 cell contributes one representative irrespective of match count."""
    sides = {}
    for row in data["matches"]:
        if len(row) != 5 or not np.isfinite(row).all() or row[0] not in (1, 2):
            continue
        # Matches for the two cameras must coincide within the original 0.5-pixel tolerance.
        xy = np.rint(row[1:3]).astype(int)
        if np.linalg.norm(xy - row[1:3]) <= .5:
            sides.setdefault(tuple(xy), set()).add(int(row[0]))
    dual = {}
    for (x, y), cams in sides.items():
        if len(cams) == 2 and 4 <= x < 244 and 4 <= y < 244:
            cell = ((x - 4) // 8, (y - 4) // 8)
            dual.setdefault(cell, []).append((x, y))
    uv, cells, keep = [], [], []
    for j in range(30):
        for i in range(30):
            center = np.array([8 + 8*i, 8 + 8*j])
            members = dual.get((i, j), [])
            point = min(members, key=lambda p: (np.sum((p-center)**2), p)) if members else center
            uv.append(point); cells.append((i,j)); keep.append(tuple(center) != EXCLUDED.get(scene))
    uv = np.array(uv, dtype=float)
    x, y = uv.astype(int).T
    z = maps[y, x]
    state = choice.input_checks(uv, z, data["K"], data["w2c"], data["matches"])
    gray = [patch.gray(im) for im in data["images"]]
    corr = np.stack([camera_support(gray[0], gray[j], uv, z, data["K"][0], data["K"][j],
                                    data["w2c"][j]) for j in (1,2)], axis=1)
    no_conflict = (state >= 0).all((1,2))
    return dict(uv=uv, cells=np.array(cells), primary=np.array(keep), candidates_m=z,
                strict=(state == 1).all((1,2)), photometric=(corr >= .8).all((1,2)) & no_conflict,
                no_conflict=no_conflict, original_input_state=state, original_zncc=corr)


def scores_for_routes(b, maps, k, reference):
    """Forward rasterize each possible world. Inputs and commanded path only."""
    y, x = np.indices((256, 256))
    dense_uv = np.c_[x.ravel(), y.ravel()]
    worlds = [backproject(dense_uv, maps[..., i].ravel(), k) for i in (0,1)]
    targets = [backproject(b["uv"], b["candidates_m"][:,i], k) for i in (0,1)]
    texture = patch.sample(reference, b["uv"][:,None] + patch.OFFSETS).std(1) >= 5
    eligible = b["primary"] & b["no_conflict"]
    delta_rho = abs(np.diff(1 / b["candidates_m"], axis=1)[:,0])
    rows = {}
    for motion in MOTIONS:
        both, gap, reveal, weight = [], [], [], []
        for e in cami.trajectory(motion)[FRAMES]:
            buffers = [policy.raster(w, k, e) for w in worlds]
            # Uncovered image pixels are an area-only proxy for new rays exposed by the camera.
            reveal.append(np.mean(~np.isfinite(buffers[0])))
            vis = [policy.visible(t, k, e, buf) for t, buf in zip(targets, buffers)]
            xy = [project(t,k,e)[0] for t in targets]
            both.append(vis[0] & vis[1])
            gap.append(np.linalg.norm(xy[0] - xy[1], axis=1))
            weight.append(k[0,0] * np.linalg.norm(e[:2,3]) * delta_rho * vis[0])
        both, gap = np.array(both), np.array(gap)
        # Second-best distinct queried exposure implements the two-observation requirement.
        second = np.sort(np.where(both, gap, 0), axis=0)[-2]
        readable = eligible & texture & (second >= 4.)
        rows[motion] = dict(reveal=float(np.mean(reveal)),
            weighted_disparity=float(np.mean(np.array(weight)[:,eligible])) if eligible.any() else 0.,
            competition=float(np.minimum(second[readable]/4.,4.).sum()),
            potentially_readable=int(readable.sum()), both_visible_two=int((eligible & (both.sum(0)>=2)).sum()))
    picked = {p:max(MOTIONS, key=lambda m:rows[m][p]) for p in POLICIES[2:]}
    return dict(no_video=None, fixed="positive", **picked), rows


def independent_votes(b, k, poses, noise, frames, decisions):
    """Demand two independent views that move the two rival projections relative to one another."""
    n = len(b["uv"])
    vectors = np.full((n,4,2),np.nan)
    pts = [backproject(b["uv"], b["candidates_m"][:,j],k) for j in (0,1)]
    for j,e in enumerate(poses):
        if np.isfinite(e).all():
            vectors[:,j] = project(pts[1],k,e)[0] - project(pts[0],k,e)[0]
    votes = decisions["votes"]
    witnessed = np.zeros((n,2),bool)
    eps = np.maximum(2.,2.5*noise)
    for a,c in combinations(range(4),2):
        if np.array_equal(frames[a], frames[c]) or not np.isfinite([eps[a],eps[c]]).all():continue
        difference = np.linalg.norm(vectors[:,a]-vectors[:,c],axis=1)
        safe = difference >= max(eps[a],eps[c])
        for idx,sign in enumerate((-1,1)):
            witnessed[:,idx] |= safe & (votes[:,a]==sign) & (votes[:,c]==sign)
    verdict = decisions["verdict"].copy()
    verdict[((verdict == -1) & ~witnessed[:,0]) | ((verdict == 1) & ~witnessed[:,1])] = 0
    return verdict
