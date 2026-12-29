"""Calibration-only DTU pre-registration and sparse directed graph audit (R177A/178).
'proposal' has no authority to freeze views. 'seal' additionally requires every
selected full-resolution PNG to pass byte, shape and decode checks on all scans.
Neither path uses masks, measured depths, meshes, held-out poses or target images.
"""
from pathlib import Path
from itertools import combinations, permutations
import argparse
import hashlib
import json
import math
import os
import tempfile
import time

import cv2
import numpy as np

DEV = (24, 37, 40, 106)
SCANS = DEV + (55, 63, 65, 69, 83, 97, 105, 110, 114, 118, 122)
TEST = (1, 2, 9, 10, 11, 12, 14, 15, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 41, 42, 43, 45, 46, 47)
TRIO = (22, 25, 28)
REV = '70ec15cd824556d17493e1c18e7e6c8b79f3ad94'
CATALOG = 'b9713af47e21c8d52ca659d91227e33d3cba5d5cb4f6de1b0036604a677870ba'
H, W, NY, NX = 1200, 1600, 18, 24
SEED = 173180


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def signature(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def record(dest, x):
    """Write once per distinct experiment folder. Fail on any silent replacement."""
    data = json.dumps(x, sort_keys=True, indent=2, allow_nan=False).encode() + b'\n'
    if dest.exists():
        need(dest.read_bytes() == data, f'new output folder required, changed {dest}')
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix='.'+dest.name, delete=False) as fp:
        tmp = Path(fp.name)
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    try:
        os.link(tmp, dest)
    finally:
        tmp.unlink()


def check_path(p, anchor=None):
    p = Path(p)
    need(p.is_absolute() and p.resolve() == p and '..' not in p.parts, f'unsafe path {p}')
    if anchor is not None:
        need(anchor in p.parents, f'outside task {p}')
    return p


def calibration(a, v):
    need(v not in TEST, 'held-out camera requested')
    p = a[f'world_mat_{v}'][:3].astype(np.float64)
    need(np.isfinite(p).all() and np.linalg.det(p[:, :3]) > 0, 'projection')
    k, r, origin = cv2.decomposeProjectionMatrix(p)[:3]
    k /= k[2, 2]
    need(abs(k[0, 1]) < .01 and abs(np.linalg.det(r)-1.) <= 1.e-6 and
         min(k[0, 0], k[1, 1]) > 0 and 0 < k[0, 2] < W and 0 < k[1, 2] < H, 'calibration')
    k[0, 1] = k[1, 0] = 0.
    c = .001*origin[:3, 0]/origin[3, 0]
    need(np.isfinite(c).all(), 'centre')
    return k, r, c


def common_inputs(catalog, d):
    m = json.loads(catalog.read_bytes())
    need(signature(m) == CATALOG and m['revision'] == REV and tuple(m['excluded']) == TEST, 'catalog drift')
    need(set(m['scans']) == set(map(str, SCANS)), 'scan list')
    candidates = {}
    for n in SCANS:
        v = m['scans'][str(n)]
        ids = set(map(int, v['images'])) & set(v['eligible'])
        need(v['mirror_camera_match'] and not ids.intersection(TEST) and set(TRIO) <= ids, 'camera/image provenance')
        candidates[n] = ids
    joint = sorted(set.intersection(*candidates.values()))
    need(len(joint) >= 10, ('need common non-held cameras', candidates))
    cams = {}
    for n in SCANS:
        f = check_path(d/f'scan{n}/cameras.npz', d)
        need(digest(f) == m['scans'][str(n)]['camera_sha256'], 'camera archive')
        with np.load(f, allow_pickle=False) as a:
            cams[n] = {v: calibration(a, v) for v in joint}
    return m, cams


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    need((length > 1.e-10).all(), 'singular ray')
    return x/length


def focus(cams):
    """Least-squares common optical-axis point and median source baseline."""
    ids = sorted(cams)
    directions = np.stack([cams[i][1][2] for i in ids])
    centers = np.stack([cams[i][2] for i in ids])
    a = np.eye(3) - directions[:, :, None]*directions[:, None, :]
    need(np.linalg.cond(a.sum(0)) < 1.e9, 'no stable finite optical-axis intersection')
    p = np.linalg.solve(a.sum(0), np.einsum('nij,nj->i', a, centers))
    baseline = float(np.median([np.linalg.norm(cams[i][2]-cams[j][2]) for i, j in combinations(ids, 2)]))
    need(baseline > 0 and np.isfinite(p).all(), 'empty baseline')
    return p, baseline


def samples(cam, p, baseline):
    k, r, c = cam
    z = float(r[2]@(p-c))
    need(z > 0, 'focus behind source camera')
    radius = min(.4*z, .5*baseline)
    y, x = np.mgrid[0:NY, 0:NX]
    uv1 = np.stack(((x+.5)*W/NX-.5, (y+.5)*H/NY-.5, np.ones_like(x)), -1).reshape(-1, 3)
    rays = uv1 @ np.linalg.inv(k).T @ r
    return np.vstack([c + depth*rays for depth in (z-radius, z, z+radius)])


def in_frame(cam, pts):
    k, r, c = cam
    pix = (pts-c)@(k@r).T
    z = pix[:, 2]
    return ((z > 0) & (pix[:, 0] >= -.5*z) & (pix[:, 0] < (W-.5)*z)
            & (pix[:, 1] >= -.5*z) & (pix[:, 1] < (H-.5)*z))


def angular_order(cams):
    """Single cross-scene order. Fix the reference from only the three seed axes."""
    need(tuple(sorted(cams)) == tuple(sorted(SCANS)), 'all 15 scans required')
    pool = sorted(set.intersection(*(set(b) for b in cams.values())))
    need(set(TRIO) <= set(pool) and len(pool) >= 10 and not set(pool).intersection(TEST), 'insufficient or illegal cameras')
    centers, dirs, overlap = {}, {}, {}
    for n in SCANS:
        bank = cams[n]
        p, b = focus({v: bank[v] for v in TRIO})
        centers[str(n)] = dict(optical_intersection_m=p.tolist(), seed_median_baseline_m=b)
        dirs[n] = {v: unit(bank[v][2]-p) for v in pool}
        probes = {i: samples(bank[i], p, b) for i in pool if bank[i][1][2]@(p-bank[i][2]) > 0}
        overlap[n] = {(i, j): int(in_frame(bank[j], probes[i]).sum()) if i in probes and j in probes else 0
                      for i, j in permutations(pool, 2)}
    chosen, steps = list(TRIO), []
    while len(chosen) < 10:
        scores = []
        for v in pool:
            if v in chosen:
                continue
            angles, counts = [], []
            for n in SCANS:
                dot = max(float(dirs[n][v]@dirs[n][i]) for i in chosen)
                angles.append(math.degrees(math.acos(max(-1., min(1., dot)))))
                counts.append(max(min(overlap[n][v, i], overlap[n][i, v]) for i in chosen))
            scores.append(dict(camera=v, min_angles_deg=angles, median_deg=float(np.median(angles)),
                               max_reciprocal_inframe_samples=counts, eligible=min(counts) > 0))
        ranked = sorted(scores, key=lambda x: (not x['eligible'], -x['median_deg'], x['camera']))
        need(ranked and ranked[0]['eligible'], ('not enough eligible cameras', chosen, scores))
        chosen.append(ranked[0]['camera'])
        steps.append(dict(selected=chosen[-1], candidates=ranked))
    return dict(pool=pool, order=chosen, nested={str(k): chosen[:k] for k in (3, 5, 10)},
                scores=steps, geometry=centers, test_intersection=sorted(set(TEST)&set(chosen)))


def measures(cams):
    ids = sorted(cams)
    need(len(ids) >= 3 and not set(ids).intersection(TEST), 'invalid source cameras')
    p, b = focus(cams)
    scores, entries = {}, {}
    for i in ids:
        samples_i = samples(cams[i], p, b)
        u = unit(samples_i - cams[i][2])
        for j in ids:
            if i == j:
                continue
            shared = in_frame(cams[j], samples_i)
            cos = (u*unit(samples_i - cams[j][2])).sum(1)
            score = np.where(shared, np.clip(1.-cos*cos, 0, 1), 0.)
            scores[i, j] = score
            entries[i, j] = dict(i=i, j=j, samples=int(shared.size), in_frame=int(shared.sum()),
                                 first_sum=float(score.sum()), baseline_m=float(np.linalg.norm(cams[i][2]-cams[j][2])))
    return scores, entries, dict(intersection_m=p.tolist(), baseline_m=b)


def choose_info(ids, scores, k):
    chosen, gains = {}, {}
    for i in ids:
        picks, trace = [], []
        for step in range(k):
            candidates = {}
            for j in ids:
                if i == j or j in picks:
                    continue
                s = scores[i, j]
                if s.max() <= 1.e-12 or scores[j, i].max() <= 1.e-12:
                    continue
                added = s if step == 0 else np.log1p(s/(1.+total))
                candidates[j] = float(added.sum())
            if not candidates:
                break
            v = min(candidates, key=lambda j: (-candidates[j], j))
            picks.append(v)
            trace.append(dict(camera=v, gain=candidates[v], options={str(j): s for j, s in candidates.items()}))
            total = scores[i, v].copy() if step == 0 else total+scores[i, v]
        chosen[i] = picks
        gains[str(i)] = trace
    return chosen, gains


def components(ids, edges):
    groups = []
    unseen = set(ids)
    while unseen:
        part = {min(unseen)}
        while True:
            extra = {x for edge in edges if any(i in part for i in edge) for x in edge} - part
            if not extra:
                break
            part.update(extra)
        unseen -= part
        groups.append(sorted(part))
    return groups


def close(ids, chosen, k):
    raw = {(i, j) for i, vs in chosen.items() for j in vs}
    need(all(i != j and i in ids and j in ids for i, j in raw), 'invalid selection')
    edges = {tuple(sorted((i, j))) for i, j in raw}
    both = {(i, j) for a, b in edges for i, j in ((a, b), (b, a))}
    need(len(both) <= min(2*len(ids)*k, len(ids)*(len(ids)-1)), 'closure bound')
    triples = sorted({tuple(sorted([i]+v[:2])) for i, v in chosen.items() if len(v) >= 2})
    main = {tuple(sorted((i, j))) for i, vs in chosen.items() for j in vs[:2]}
    basic = 2*len(triples)+2*len(main)
    # Reproduce r39_input.run_network39 order for the 3-view branch, including
    # its two omitted-camera residual slots. For larger N cache canonical keys.
    if len(ids) == 3:
        pairs = [tuple(i for i in ids if i != omit) for omit in ids]
        basis = {str(i): [j for j in reversed(ids) if j != i] for i in ids}
    else:
        pairs = sorted(main)
        basis = {str(i): vs[:2] for i, vs in chosen.items()}
    requests = [dict(views=t, width=w) for t in triples for w in (672, 1008)]
    requests += [dict(views=t, width=672) for edge in pairs if edge in main for t in (edge, edge[::-1])]
    need(len(requests) == basic, 'context count')
    return dict(chosen={str(i): v for i, v in chosen.items()}, directed=sorted(raw), closure=sorted(both),
                reverse_added=sorted(both-raw), edges=sorted(edges), in_degree={str(i): sum(j == i for _, j in raw) for i in ids},
                components=components(ids, edges), missing={str(i): k-len(v) for i, v in chosen.items() if len(v) < k},
                triples=triples, main_edges=sorted(main), pairs_by_source=basis, da3=requests,
                counts=dict(directed=len(raw), closed=len(both), U=len(triples), E=len(main), basic=basic,
                            supplemental_edges=len(edges-main), full=len(ids)*(len(ids)-1),
                            coarse_network_calls=0))


def fixed_budget_control(ids, entries, target, k, random=False):
    """Minimize total baseline, or seeded random edge costs, at the same closed
    edge count. This controls the matching budget, not DA3 or elapsed time."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    pairs = [e for e in combinations(ids, 2) if entries[e]['first_sum'] > 1.e-12
             and entries[e[::-1]]['first_sum'] > 1.e-12]
    nd = 2*len(pairs)
    directions = [q for pair in pairs for q in (pair, pair[::-1])]
    dim = len(pairs)+nd
    degree = {i: len(target['chosen'][str(i)]) for i in ids}
    rng = np.random.default_rng(SEED)
    weights = {e: (float(rng.uniform()) if random else entries[e]['baseline_m']) for e in directions}
    want = len(target['edges'])
    rows = []
    for i in ids:
        a = np.zeros(dim)
        a[[t for t, (v, _) in enumerate(directions) if v == i]] = 1
        rows.append(LinearConstraint(a, degree[i], degree[i]))
    a = np.zeros(dim)
    a[nd:] = 1
    rows.append(LinearConstraint(a, want, want))
    for t in range(len(pairs)):
        # OR(x_ij, x_ji) = y_ij.
        for col in (2*t, 2*t+1):
            a = np.zeros(dim)
            a[col], a[nd+t] = 1, -1
            rows.append(LinearConstraint(a, -np.inf, 0))
        a = np.zeros(dim)
        a[2*t:2*t+2] = 1
        a[nd+t] = -1
        rows.append(LinearConstraint(a, 0, np.inf))
    # Symmetric costs are common. Fixed lexicographic indexing, with a small
    # fixed orientation tie-breaker, avoids depending on dictionary order.
    c = np.zeros(dim)
    c[:nd] = [weights[i, j] + 1.e-9*(i+1)*(j+7) for i, j in directions]
    for _ in range(len(ids)*2):
        res = milp(c, integrality=np.ones(dim), bounds=Bounds(0., 1.), constraints=rows,
                   options={'mip_rel_gap': 0., 'time_limit': 15.})
        need(res.success, ('no matched control', res.message))
        picked = {e for e, x in zip(directions, res.x[:nd]) if x > .5}
        chosen = {i: sorted((j for v, j in picked if v == i), key=lambda j: (weights[i, j], j)) for i in ids}
        asp = close(ids, chosen, k)
        need(len(asp['edges']) == want and all(len(chosen[i]) == degree[i] for i in ids), 'budget mismatch')
        if len(asp['components']) == 1 or len(target['components']) != 1:
            return asp
        for comp in asp['components']:
            a = np.zeros(dim)
            a[nd:] = [(i in comp) != (j in comp) for i, j in pairs]
            rows.append(LinearConstraint(a, 1, np.inf))
    raise RuntimeError('unresolved disconnected matched control')


def graph(cams, k=2, controls=True):
    ids = sorted(cams)
    need(2 <= k < len(ids), 'invalid k')
    scores, entries, geometry = measures(cams)
    chosen, gains = choose_info(ids, scores, k)
    invalid = [e for e, x in entries.items() if x['first_sum'] <= 1.e-12]
    if len(ids) == 3:
        need(not invalid, 'no geometric support for the six-edge regression')
        chosen = {v: [i for i in ids if i != v] for v in ids}
        gains = {}
    info = close(ids, chosen, k)
    if len(ids) == 3:
        need(info['closure'] == list(permutations(ids, 2)) and info['counts']['basic'] == 8, '3-view regression')
    out = dict(cameras=ids, geometry=geometry, sampled=[NX, NY, 3],
               directed_measurements=list(entries.values()), invalid=invalid, information=info, gains=gains,
               requires_source_evidence=len(info['components']) > 1 or bool(info['missing']))
    if controls and not out['requires_source_evidence']:
        for label in ('nearest', 'random'):
            out[label] = fixed_budget_control(ids, entries, info, k, label == 'random') if len(ids) > 3 else info
    return out


def check_images(meta, raw, order):
    items = []
    need(not set(order)&set(TEST), 'test selection')
    for n in SCANS:
        for i in order:
            rel = f'scan{n}/image/{i:06d}.png'
            info = meta['scans'][str(n)]['images'][str(i)]
            ok, state = False, 'not_local'
            if raw:
                f = check_path(raw/rel, raw)
                if f.exists():
                    need(f.stat().st_size == info['size'] and digest(f) == info['sha256'], f'RGB file changed {rel}')
                    image = cv2.imdecode(np.frombuffer(f.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    need(image is not None and image.shape == (H, W, 3) and image.dtype == np.uint8, rel)
                    ok, state = True, 'sha256_and_decode'
            items.append(dict(scan=n, camera=i, path=rel, expected=info, verified=ok, status=state))
    return items


def execute(a):
    m, bank = common_inputs(a.catalog, a.cameras)
    proposal = angular_order(bank)
    items = check_images(m, a.raw, proposal['order'])
    verified = sum(x['verified'] for x in items)
    need(a.mode != 'seal' or verified == 150, f'not sealed, only {verified}/150 full RGB images verified')
    meta = dict(status='proposal_only' if a.mode == 'proposal' else 'sealed',
                code=digest(Path(__file__)), source=REV, camera_sha256={str(n): m['scans'][str(n)]['camera_sha256'] for n in SCANS},
                inventory=CATALOG, scenes=list(SCANS), test=list(TEST), seed=SEED, verified=verified, data=items,
                source_cameras_only=True, reference='LS seed optical axes, fixed during selection',
                eligibility='at least one common source per scan with positive reciprocal sampled in-frame support',
                projection='24 x 18 centred samples; optical depth plus/minus min(40 percent, half median baseline)',
                meaning='in-frame is not visibility; no matching or reconstruction results',
                control='two selections per source; same count after reversal closure; DA3 counts reported separately',
                **proposal)
    a.out.mkdir(parents=True, exist_ok=True)
    token = signature(meta)
    if a.mode == 'proposal':
        record(a.out/'proposal.json', meta)
    hashes, totals = {}, []
    for n in SCANS:
        for length in (3, 5, 10):
            ids = proposal['order'][:length]
            cams = {v: bank[n][v] for v in ids}
            result = graph(cams)
            if n in DEV and length > 3:
                result['third_neighbor_diagnostic'] = graph(cams, k=3, controls=False)['information']
            name = f'scan{n}-n{length}.json'
            record(a.out/name, dict(protocol=token, scan=n, **result))
            hashes[name] = digest(a.out/name)
            x = result['information']
            row = dict(scan=n, N=length, **x['counts'], components=len(x['components']),
                       invalid=len(result['invalid']), missing=sum(x['missing'].values()),
                       nearest_basic=result.get('nearest', {}).get('counts', {}).get('basic'),
                       random_basic=result.get('random', {}).get('counts', {}).get('basic'))
            totals.append(row)
            print('GRAPH', row, flush=True)
    summary = dict(status=meta['status'], protocol=token, verified=verified, rows=totals, scans=hashes,
                   planned_bytes=sum(x['expected']['size'] for x in items))
    record(a.out/'summary.json', summary)
    if a.mode == 'seal':
        need(all(t['components'] == 1 and not t['missing'] for t in totals), 'source evidence needed')
        record(a.out/'views.json', dict(**meta, graph_summary=digest(a.out/'summary.json')))
        record(a.out/'sealed.json', dict(views=digest(a.out/'views.json'), graphs=hashes))
    print(meta['status'].upper(), proposal['order'], verified, token, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['proposal', 'seal'])
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--cameras', type=Path, required=True, help='parent of scanN/cameras.npz')
    p.add_argument('--raw', type=Path, help='parent of scanN/image/NNNNNN.png')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    paths = [a.catalog, a.cameras, a.out] + ([a.raw] if a.raw else [])
    if os.name == 'nt':
        need(all(check_path(f).drive.upper() == 'D:' for f in paths), 'local workspace')
    else:
        v = check_path(Path(os.environ['V']))
        j = check_path(Path(os.environ['J']), v)
        need(v.name == 'VRLab', 'workspace')
        for f in paths + [Path(__file__).absolute()]:
            check_path(f, j)
    need(not a.out.exists() or not any(p.is_symlink() for p in a.out.rglob('*')), 'output links')
    cv2.setNumThreads(1)
    print('BEGIN', time.time(), a, flush=True)
    execute(a)
    print('END', time.time(), flush=True)


if __name__ == '__main__':
    main()

