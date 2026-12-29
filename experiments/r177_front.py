"""R177A Pile front end. Use the migrated r173_port.runtime engine and sealed
r176_inputs and r177_views data. Only the two selected outgoing neighbours
may vote on each source ray. Reverse closure edges are independent checks.

    name, trip, meta, graph = read(C, scan, N)
    w, summary, peak = estimate(C, trip, api, model, net, output_folder, graph)

All indices in graph except source are zero-based positions in the nested
input sequence. z and center are camera Z in metres, delta is 1000 log(Z/Z0),
low/high and basis are in millimetres. Basis is relative to z, not center.
The N=3 implementation delegates directly to r42_native.estimate.
"""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import time

import numpy as np
import torch

if __package__:
    from . import r176_inputs as I, r177_views as V
else:
    import r176_inputs as I
    import r177_views as V

INPUT = '538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b'
ORDER = (22, 25, 28, 4, 38, 0, 8, 44, 18, 40)
STRATEGIES = ('information', 'nearest', 'random')
THIS = Path(__file__).absolute()
need, checked, sha = V.need, V.check_path, V.digest


def _load(folder, name, pin=None):
    p = checked(folder/name, folder)
    data = p.read_bytes()
    need(pin is None or hashlib.sha256(data).hexdigest() == pin, f'stale {name}')
    return json.loads(data)


def _compact(q, ids, degree):
    """Reconstruct the physical schedule and check it before renumbering."""
    position = {v: i for i, v in enumerate(ids)}
    mapping = {i: q['chosen'][str(i)] for i in sorted(ids)}
    for i, choices in mapping.items():
        need(len(choices) == len(set(choices)) == degree and i not in choices and
             all(type(j) is int and j in position for j in choices), 'missing or duplicated neighbour')
    ref = V.close(sorted(ids), mapping, degree)
    need(V.signature(q) == V.signature(ref) and len(ref['components']) == 1 and not ref['missing'],
         'inconsistent or incomplete graph')
    def local(row):
        return [position[v] for v in row]
    return dict(neighbors=[local(mapping[i]) for i in ids],
                pairs_by_source=[local(ref['pairs_by_source'][str(i)]) for i in ids],
                directed=[local(e) for e in ref['directed']], closure=[local(e) for e in ref['closure']],
                da3=[dict(views=local(r['views']), width=r['width']) for r in ref['da3']],
                counts=ref['counts'])


def schedule(folder, n, N, strategy='information'):
    """Bind the source ordering to the exact graph and sealed image inventory."""
    need(type(n) is int and n in V.SCANS and type(N) is int and N in (3, 5, 10), 'scene or N')
    need(strategy in STRATEGIES, 'strategy')
    receipt = _load(folder, 'sealed.json')
    manifest = _load(folder, 'views.json', receipt['views'])
    total = _load(folder, 'summary.json', manifest.pop('graph_summary'))
    need(manifest['code'] == I.PIN and manifest['source'] == V.REV and manifest['inventory'] == V.CATALOG
         and manifest['test'] == list(V.TEST) and manifest['scenes'] == list(V.SCANS)
         and manifest['order'] == list(ORDER) and not manifest['test_intersection']
         and manifest['source_cameras_only'] and manifest['seed'] == V.SEED, 'protocol mismatch')
    need(manifest['status'] == total['status'] == 'sealed' and manifest['verified'] == total['verified'] == 150
         and V.signature(manifest) == total['protocol'] and total['scans'] == receipt['graphs']
         and set(total['scans']) == {f'scan{i}-n{k}.json' for i in V.SCANS for k in (3, 5, 10)}, 'incomplete seal')
    ids = list(ORDER[:N])
    need(manifest['nested'][str(N)] == ids and not set(ids).intersection(V.TEST), 'held camera')
    name = f'scan{n}-n{N}.json'
    obj = _load(folder, name, receipt['graphs'][name])
    need(obj['scan'] == n and obj['cameras'] == sorted(ids) and obj['protocol'] == total['protocol']
         and not obj['requires_source_evidence'] and not obj['invalid'], 'source evidence required')
    plan = _compact(obj[strategy], ids, 2)
    need(plan['counts']['closed'] == obj['information']['counts']['closed'], 'control budget')
    third = None
    if n in V.DEV and N > 3 and strategy == 'information':
        third = _compact(obj['third_neighbor_diagnostic'], ids, 3)
        need(third['da3'] == plan['da3'] and [r[:2] for r in third['neighbors']] == plan['neighbors'],
             'third neighbour altered principal schedule')
    return dict(plan, source=ids, N=N, scan=n, strategy=strategy, third=third, protocol=obj['protocol'],
                views=receipt['views'], layout=receipt['graphs'][name], seal=sha(folder/'sealed.json'))


def _identity(trip):
    k, e, rgb, hs = trip
    def digest(x):
        return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
    return dict(K=digest(k), E=digest(e), pixels=[I.pixels(x) for x in rgb], rgb=list(hs))


def _workspace(C):
    _, j = I.roots()
    need(C.J == j and tuple(C.SCANS) == V.SCANS and sha(Path(I.__file__)) == INPUT, 'engine or inputs')
    checked(THIS, j)
    return j


def read(C, n, N, strategy='information', sealed=None):
    """Re-read the three unmodified R176 inputs and only the selected extensions."""
    j = _workspace(C)
    folder = checked(j/'out/views177' if sealed is None else Path(sealed), j)
    g = schedule(folder, n, N, strategy)
    bank = I.catalog(j)
    ids = g['source']
    m = _load(folder, 'views.json', g['views'])
    selected = [q for q in m['data'] if q['scan'] == n and q['camera'] in ids]
    need([q['camera'] for q in selected] == ids and m['camera_sha256'][str(n)] == bank[str(n)]['camera_sha256'],
         'physical source order')
    for i, q in zip(ids, selected):
        need(q['path'] == f'scan{n}/image/{i:06d}.png' and q['verified'] and
             q['expected'] == bank[str(n)]['images'][str(i)], 'image provenance')
    name, trip, meta = I.read(C, n)
    if N > 3:
        K, E, photos, hs = map(list, trip)
        cameras = checked(j/f'data/small_overlap/scan{n}/cameras.npz', j)
        need(sha(cameras) == m['camera_sha256'][str(n)], 'source cameras')
        with np.load(cameras, allow_pickle=False) as a:
            for q in selected[3:]:
                path = checked(j/'pile/native'/q['path'], j)
                x = q['expected']
                need(path.stat().st_size == x['size'] and sha(path) == x['sha256'], 'image checksum')
                k, e, _, _ = C.k._calibration(dict(camera_id=q['camera'], size=[1600, 1200]), a)
                e[:3, 3] *= .001
                K.append(k)
                E.append(e)
                photos.append(C.k._read(path, 3))
                hs.append(x['sha256'])
        trip = (np.stack(K), np.stack(E), photos, hs)
    need(trip[3] == [x['expected']['sha256'] for x in selected], 'photo order')
    g['input'] = _identity(trip)
    g['folder'] = str(folder)
    meta = dict(meta, rgb=trip[3], scan=n, source=ids, N=N, strategy=strategy, graph=V.signature(g),
                native_trio=meta['manifest'], views=g['views'], camera=m['camera_sha256'][str(n)])
    if N > 3:
        meta['manifest'] = V.signature(dict(source=ids, camera=meta['camera'], **g['input']))
    return name, trip, meta, g


def _validate(C, trip, d, graph):
    j = _workspace(C)
    d = checked(Path(d), checked(j/'out', j))
    reference = schedule(checked(Path(graph['folder']), j), graph['scan'], graph['N'], graph['strategy'])
    need(dict(reference, input=_identity(trip), folder=graph['folder']) == graph, 'changed input or graph')
    n = graph['N']
    K, E, photos, hs = trip
    need(K.shape == (n, 3, 3) and E.shape == (n, 4, 4) and len(photos) == len(hs) == n
         and np.isfinite(K).all() and np.isfinite(E).all(), 'camera dimensions')
    d.mkdir(parents=True, exist_ok=True)
    for f in ('sensors.csv', 'matches.csv', 'intrinsics.json', 'front177.json', 'front177-start.json',
              'front177-events.jsonl'):
        need(not checked(d/f, d).exists(), f'new front-end attempt required for {f}')
    return d


def _centres(m):
    e = np.asarray(m, dtype=np.float64)
    return (-e[:, :3, :3].transpose(0, 2, 1) @ e[:, :3, 3:4])[..., 0]


def _scale_diagnostics(a, row, known):
    """DA3 has already scaled depth with the fixed camera baseline/Umeyama fit.
    Log raw versus known baselines after that fit without fitting the depths again.
    """
    fit = float(a['fit'])
    need(np.isfinite(fit) and fit > 1.e-6 and float(row['fit']) == fit, 'alignment factor')
    old, raw = _centres(known), _centres(a['raw_e'])
    need(old.shape == raw.shape and np.isfinite(raw).all(), 'network poses')
    ratios = []
    for i, j in combinations(range(len(known)), 2):
        baseline = np.linalg.norm(old[i]-old[j])
        need(baseline > 1.e-6, 'degenerate source pair')
        ratios.append(float(np.linalg.norm(raw[i]-raw[j]) / (baseline*fit)))
    if len(known) == 2:
        need(abs(ratios[0]-1.) < 1.e-4, 'pair scale')
    return ratios


def _delta_stats(a, b):
    """Two depth predictions of one physical source at identical pixel centres."""
    need(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all() and
         min(a.min(), b.min()) > .01, 'invalid depth comparison')
    err = (a.astype(np.float64)-b)*1000.
    return dict(pixels=int(err.size), median_signed_mm=float(np.median(err)),
                median_abs_mm=float(np.median(abs(err))), median_ratio=float(np.median(a/b)),
                p90_abs_mm=float(np.percentile(abs(err), 90)))


def _contexts(N, trip, api, model, g, event):
    """One native DA3 call per schedule row, keeping only assigned source outputs."""
    K, E, rgb, hashes = trip
    n = g['N']
    ids = g['source']
    T, arr, front = N.T, N.arr, N.front
    rows, intrinsics, comparisons = [], [], []
    own = [tuple(sorted([i]+nb, key=ids.__getitem__)) for i, nb in enumerate(g['neighbors'])]
    assigned = {t: [i for i, a in enumerate(own) if a == t] for t in set(own)}
    requested = [(tuple(q['views']), q['width']) for q in g['da3']]
    need(len(requested) == len(set(requested)) == g['counts']['basic'], 'duplicate context')
    base, fine, mids, previous, probes = {}, {}, {}, {}, {}
    grid = front.uvgrid(504, 672)
    for ii, res in requested:
        order = list(ii)
        physical = [ids[i] for i in order]
        context = (K[order], E[order], [rgb[i] for i in order], [hashes[i] for i in order])
        a, row = N.cal.apply(model, api, context, res, source_hw=(1200, 1600))
        expected = (len(order), res*3//4, res)
        need(a['z'].shape == a['conf'].shape == expected and a['rgb'].shape == expected+(3,)
             and np.isfinite(a['z']).all() and (a['z'] > .01).all() and np.isfinite(a['conf']).all(),
             'depth returned invalid values')
        np.testing.assert_allclose(a['E'], E[order], rtol=0., atol=1.e-7)
        delta = float(abs(a['K']-N.cal.resize(K[order], (1200, 1600), expected[1:])).max())
        need(delta < .0005 and a['rgb'].dtype == np.uint8, 'camera or RGB mismatch')
        ratios = _scale_diagnostics(a, row, E[order])
        entry = dict(ii=order, physical=physical, res=res, max_error=delta, K=a['K'].tolist(),
                     raw_pose_sha=hashlib.sha256(np.ascontiguousarray(a['raw_e'])).hexdigest(),
                     metric_baseline_ratios=ratios)
        intrinsics.append(entry)
        rows.append(dict(order='-'.join(map(str, ii)), physical='-'.join(map(str, physical)), **row))
        event('da3', dict(request=entry, stats=row))
        index = {i: t for t, i in enumerate(ii)}
        if len(order) == 3:
            owners = assigned[ii]
            if res == 672:
                for i in ii:
                    t = index[i]
                    # Fixed diagnostic lattice comparing identical source rays across contexts.
                    sample = a['z'][t, 4::8, 4::8].copy()
                    probes.setdefault(i, []).append((physical, sample))
                    if i in owners:
                        need(i not in base, 'two parents for one camera')
                        base[i] = {k: a[k][t].copy() for k in ('K', 'E', 'rgb', 'z', 'conf')}
            else:
                need(res == 1008, 'unexpected fine scale')
                for i in owners:
                    t = index[i]
                    uv = ((grid @ torch.linalg.inv(T(base[i]['K'])).T) @ T(a['K'][t]).T)[..., :2]
                    fine[i] = front.sample(T(a['z'][t]), uv)
        else:
            need(len(ii) == 2 and res == 672 and len(base) == n, 'pair order')
            for i in ii:
                need(np.array_equal(a['rgb'][index[i]], base[i]['rgb']), 'RGB changed between contexts')
            if ii[::-1] not in previous:
                previous[ii] = {i: T(a['z'][index[i]]).clone() for i in ii}
            else:
                first = previous.pop(ii[::-1])
                for i, other in (ii, ii[::-1]):
                    if other in g['pairs_by_source'][i]:
                        rev = T(a['z'][index[i]])
                        mids[i, other] = (first[i]+rev)*.5
                        comparisons.append(dict(kind='order', camera=ids[i], other=ids[other],
                                                **_delta_stats(arr(first[i])[4::8, 4::8], arr(rev)[4::8, 4::8])))
        del a
    need(len(base) == len(fine) == n and len(mids) == 2*n and not previous, 'missing basis')
    w = {k: np.stack([base[i][k] for i in range(n)]) for k in base[0]}
    for i in range(n):
        for views, z in probes[i]:
            if views != [ids[t] for t in own[i]]:
                comparisons.append(dict(kind='local_triples', camera=ids[i], views=views,
                                        **_delta_stats(z, w['z'][i, 4::8, 4::8])))
    z = T(w['z'])
    mid = torch.stack([torch.stack([mids[i, j] for j in g['pairs_by_source'][i]]) for i in range(n)])
    hi = torch.stack([fine[i] for i in range(n)])
    basis = torch.cat([mid-z[:, None], (hi-z)[:, None]], 1)*1000.
    w['basis'] = arr(basis.clamp(-15.9, 15.9).contiguous())
    return w, rows, intrinsics, comparisons


def _neutral(N, w, net, g, event):
    """r39_input.neutral39 with a two-edge working set. Both directions are
    searched, including the extra reverse edges. Only primary votes are stored.
    """
    f = N.front
    k, e, z, X = (N.T(w[key]) for key in ('K', 'E', 'z', 'rgb'))
    X = X/255.
    uv = f.uvgrid(*z.shape[-2:])[..., :2]
    active = {tuple(x) for x in g['directed']}
    edges = {tuple(x) for x in g['closure']}
    ids = g['source']
    rows, pairs = [], {}
    def search(i, j):
        P = f.geometry32(k, e, i, j, z)
        q, valid = f.readwarp(net, X[i], X[j], f.coords(P, z[i], 0), uv)
        center, u, v, t0 = f.axis(P, z[i])
        y = ((q-center)*u).sum(-1)
        depth, ok = f.recover(P, z[i], y)
        _, err, _, possible = f.solve(P, q)
        aligned = valid & possible & (err <= .75) & ok & (t0 > .1)
        num = int(aligned.sum())
        epi = abs(((q-center)*v).sum(-1))
        return q, valid & (num > 100), t0, y, epi, depth, ok, num
    for i, j in sorted(edges):
        if i > j:
            continue
        need(i < j and (j, i) in edges, 'missing reverse RAFT search')
        bank = {(i, j): search(i, j), (j, i): search(j, i)}
        for a, b in bank:
            q, valid, t0, y, epi, depth, ok, aligned = bank[a, b]
            back, other = bank[b, a][:2]
            fb = (f.sample(back, q)-uv).norm(dim=-1)
            spot = ok & valid & (t0 > .1) & (epi <= .75) & (abs(y) < 150.)
            cycle = spot & (f.sample(other.float(), q) > .999) & (fb <= 1.)
            vote = (a, b) in active
            if vote:
                weight = (1.+(epi/.45).square()+(fb/.6).square()).reciprocal()
                pairs[a, b] = dict(zero=torch.where(ok, depth, z[a]), neutral=cycle,
                                   cycle_score=weight, fb=fb)
            count = int(cycle.sum())
            row = dict(i=a, j=b, source=ids[a], target=ids[b], active=vote, aligned=aligned,
                       valid=int(valid.sum()), epipolar=int(spot.sum()), kept=count,
                       epi=float(epi[cycle].mean()) if count else None)
            rows.append(row)
            event('raft', row)
        del bank
    need(len(rows) == len(edges) and set(pairs) == active and len(pairs) == 2*len(ids), 'edge count')
    return pairs, rows


def _reduce(N, w, pairs, neighbors):
    """Two independent votes per source, as in r32_transport.reduce32('zero')."""
    R = N.transport
    k, e, z = (N.T(w[key]) for key in ('K', 'E', 'z'))
    h, b = z.shape[-2:]
    links, status = [], []
    for i, peers in enumerate(neighbors):
        items = []
        for j in peers:
            m = pairs[i, j]
            X, weight = m['zero'], m['cycle_score']
            dz = 1000.*(X/z[i]).log()
            valid = m['neutral'] & (abs(dz) < 105.) & (weight > .03)
            items.append((X, dz, weight, valid, j))
        q, r = items
        both = q[3] & r[3]
        conflict = both & (abs(q[0]-r[0]) > .003)
        W = torch.stack([v[2]*v[3]*(~conflict) for v in items])
        tot = W.sum(0)
        center = (W*torch.stack([v[1] for v in items])).sum(0)/tot.clamp_min(1.e-7)
        kept = tot > 0
        status.append(dict(single=kept & ~both, paired=both & ~conflict, conflict=conflict,
                           keep=kept, delta=center, weight=tot))
        for no, (X, dz, weight, _, j) in enumerate(items):
            P = R.geometry32(k, e, i, j, z)
            projected, actual = R.warp(P, X)
            A = P[0][..., 2]*X/actual.clamp_min(.01)
            far = R.sample(z[j], projected)
            on = R.inside(projected, h, b) & (actual > .1) & (A > .25) & (A < 3.)
            dst = 1000*(actual.clamp_min(.01)/far).log()
            good = on & (abs(dst) < 105.) & (W[no] > 0)
            links.append((i, j, projected, weight*good, dz, dst, A.clamp(.25, 3.)))
    fields = {name: torch.stack([v[name] for v in status]) for name in status[0]}
    valid, u = fields['keep'], fields['delta']
    median = u[valid].median() if valid.sum() >= 256 else z.new_zeros(())
    offset = torch.stack([v[ok].median() if ok.sum() >= 256 else median for v, ok in zip(u, valid)])
    return fields, links, offset


def _diffuse(N, w, fields, links, offset):
    """D7. Preserve the original per-pixel operator, depth slopes and 5 levels."""
    R = N.transport
    z = N.T(w['z'])
    rgb = N.T(w['rgb']).permute(0, 3, 1, 2)/255.
    n, h, b = z.shape
    weight, obs = fields['weight'], fields['delta']
    base = offset.reshape(-1, 1, 1).expand_as(obs)
    x = None
    for step in (16, 8, 4, 2, 1):
        res = ((h+step-1)//step, (b+step-1)//step)
        g = R.resize32(weight, res, True)
        center = R.resize32(base, res, True)
        signal = R.resize32(weight*obs, res, True)
        Y = R.resize32(rgb.reshape(-1, h, b), res, True).reshape(n, 3, *res)
        adj = R.coeff32(Y, R.resize32(z, res, True), step, False)
        x = center.clone() if x is None else R.resize32(x, res)
        fidelity = 4. if step == 1 else 1.5
        prior = .0015*step**.5
        den = fidelity*g+prior+sum(a+b0 for _, a, b0 in adj)
        num = fidelity*signal+prior*center
        for _ in range(32):
            total = sum(x.roll(1, ax)*wa+x.roll(-1, ax)*wb for ax, wa, wb in adj)
            if step == 1:
                extra, wd = R.tie32(x, links)
                nxt = (total+num+1.5*extra)/(den+1.5*wd)
            else:
                nxt = (total+num)/den
            x = (x*.2+nxt*.8).clamp(-105, 105)
    return z*torch.exp(.001*x)


def _bounds(N, w, pairs, fields, x, neighbors):
    """r32_motion.bounds32 joint limits on the same active graph as _reduce."""
    R = N.transport
    k, e, z = (N.T(w[key]) for key in ('K', 'E', 'z'))
    h, b = z.shape[-2:]
    limit = torch.full_like(z, 24.)
    lo, hi, front, back = -limit.clone(), limit.clone(), -limit.clone(), limit.clone()
    estimate = z*(.001*fields['delta']).exp()
    gates = fields['keep']
    count = torch.zeros_like(z, dtype=torch.int32)
    clash, invalid = torch.zeros_like(z), torch.zeros_like(z)
    for i, peers in enumerate(neighbors):
        for j in peers:
            P = R.geometry32(k, e, i, j, z)
            m = pairs[i, j]
            read_z = m['zero']
            use = gates[i] & m['neutral'] & (m['cycle_score'] > .03) & (abs(1000.*(read_z/z[i]).log()) < 105.)
            count[i] += use.int()
            err = .6+.4*m['fb'].clamp(0., 1.)
            left, okl = R.recover(P, read_z, -err)
            right, okr = R.recover(P, read_z, err)
            active = use & okl & okr
            invalid[i] += use & ~active
            need(bool((~active | ((left < read_z) & (read_z < right))).all()), 'reversed ray interval')
            lo[i] = torch.where(active, torch.maximum(lo[i], (left-x[i])*1000), lo[i])
            hi[i] = torch.where(active, torch.minimum(hi[i], (right-x[i])*1000), hi[i])
            def intrusion(y):
                uv, d = R.warp(P, y)
                vis = R.inside(uv, h, b) & (d > .1) & (R.sample(gates[j].float(), uv) > .999)
                hit = R.sample(estimate[j], uv)
                return torch.where(vis, (1000*(hit-d)-2.5).relu(), torch.zeros_like(d))
            base = intrusion(x[i])
            clash[i] += base > 0
            for sign in (-1, 1):
                bound, last = torch.full_like(base, 24.), 0.
                for step in N.mask.motion.STEPS32:
                    worse = intrusion(x[i]+.001*sign*step) > base+.05
                    bound = torch.where(worse & (bound > last), last, bound)
                    last = step
                if sign < 0:
                    front[i] = torch.maximum(front[i], -bound)
                else:
                    back[i] = torch.minimum(back[i], bound)
    need(torch.equal(count > 0, gates) and torch.equal(count == 2, fields['paired']), 'different anchor sets')
    low = torch.maximum(lo.clamp_max(0.), front)
    high = torch.minimum(hi.clamp_min(0.), back)
    need(bool(((low >= -24) & (low <= 0) & (high >= 0) & (high <= 24)).all()), 'bounds')
    summary = dict(points=int(z.numel()), anchors=int(gates.sum()), incompatible=int((lo > hi).sum()),
                   outside=int(((lo > 0) | (hi < 0)).sum()), bad=int(invalid.sum()), already=int((clash > 0).sum()),
                   block=int(((front > -24) | (back < 24)).sum()),
                   blocked_off=int((((front > -24) | (back < 24)) & ~gates).sum()),
                   plus=float(high.mean()), minus=float(-low.mean()),
                   offplus=float(high[~gates].mean()) if (~gates).any() else None,
                   offminus=float(-low[~gates].mean()) if (~gates).any() else None)
    return low, high, summary


def _evidence(N, w, pairs, graph):
    peers = graph['neighbors']
    fields, links, offset = _reduce(N, w, pairs, peers)
    x = _diffuse(N, w, fields, links, offset)
    counts = []
    for i, camera in enumerate(graph['source']):
        votes = {key: int(fields[key][i].sum()) for key in ('keep', 'single', 'paired', 'conflict')}
        counts.append(dict(camera=camera, log_offset=float(offset[i]), links=sum(int((r[3] > 0).sum())
                           for r in links if r[0] == i), **votes))
    del links
    low, high, summary = _bounds(N, w, pairs, fields, x, peers)
    evidence = dict(center=N.arr(x), delta=N.arr(fields['delta']), keep=N.arr(fields['keep']),
                    low=N.arr(low), high=N.arr(high))
    return evidence, summary, counts


def validate_outputs(w, trip, g, cal):
    n = g['N']
    size = (n, 504, 672)
    shapes = dict(K=(n, 3, 3), E=(n, 4, 4), ids=(n,), rgb=(*size, 3), basis=(n, 3, 504, 672))
    shapes.update({k: size for k in ('z', 'conf', 'delta', 'keep', 'low', 'high', 'center')})
    need(set(w) == set(shapes), 'front-end fields')
    for k, shape in shapes.items():
        need(isinstance(w[k], np.ndarray) and w[k].shape == shape and np.isfinite(w[k]).all(), k)
    need(np.array_equal(w['ids'], np.arange(n)) and w['rgb'].dtype == np.uint8 and
         w['keep'].dtype == np.bool_ and w['ids'].dtype == np.int64, 'storage and order')
    np.testing.assert_allclose(w['K'], cal.resize(trip[0], (1200, 1600), size[1:]), rtol=0, atol=.0005)
    np.testing.assert_allclose(w['E'], trip[1], rtol=0, atol=1.e-7)
    need(w['z'].min() > .01 and w['center'].min() > .0 and abs(w['basis']).max() <= 15.90001 and
         -24. <= w['low'].min() <= w['low'].max() <= 0. <= w['high'].min() <= w['high'].max() <= 24.,
         'depth, basis or ray limits')
    need((w['delta'][~w['keep']] == 0.).all(), 'unsupported target')


@torch.no_grad()
def estimate(C, trip, api, model, net, d, graph):
    """Return r42_native.estimate-compatible numpy fields, summary and DA3 peak.

    As in the original, the caller configures deterministic precision/seeds and
    retains w in memory. Every new attempt requires a fresh output location.
    """
    d = _validate(C, trip, d, graph)
    N, n = C.A.N, graph['N']
    start = time.monotonic()
    V.record(d/'front177-start.json', dict(graph=graph, begun=time.time(), script=sha(THIS), output=str(d),
                                           inputs=INPUT, views=I.PIN, program=C.P, raft=C.k.SHA,
                                           da3=C.k.base.MODEL_REV, weights=C.k.base.FILES))
    with (d/'front177-events.jsonl').open('x', encoding='utf8') as log:
        def event(kind, detail):
            print(json.dumps(dict(stage=kind, elapsed=time.monotonic()-start, detail=detail),
                             sort_keys=True, allow_nan=False), file=log, flush=True)
        event('begin', dict(N=n, strategy=graph['strategy'], source=graph['source']))
        comparisons, sources = [], []
        try:
            if n == 3:
                # No replacement of the validated triplet call, order or gates.
                w, summary, peak = N.estimate(trip, api, model, net, None, d)
                event('native', dict(parent='r42_native.estimate', peak=peak))
            else:
                with C.k.kernel39('strict'):
                    w, rows, grids, comparisons = _contexts(N, trip, api, model, graph, event)
                N.table(d/'sensors.csv', rows)
                V.record(d/'intrinsics.json', grids)
                peak = max(int(x['peak']) for x in rows)
                event('contexts', dict(calls=len(rows), peak=peak))
                pairs, flow = _neutral(N, w, net, graph, event)
                N.table(d/'matches.csv', flow)
                event('matches', dict(directions=len(flow), voting=len(pairs)))
                evidence, summary, sources = _evidence(N, w, pairs, graph)
                w.update(evidence, ids=np.arange(n, dtype=np.int64))
                del pairs
                event('constraints', dict(summary=summary, sources=sources))
            validate_outputs(w, trip, graph, N.cal)
            need(summary['points'] == w['z'].size and summary['anchors'] == int(w['keep'].sum()), 'anchor count')
            event('complete', dict(sources=n, anchors=summary['anchors']))
        except BaseException as exc:
            event('failed', dict(error=repr(exc)))
            raise
    files = {k: sha(d/k) for k in ('front177-start.json', 'front177-events.jsonl', 'sensors.csv',
                                   'matches.csv', 'intrinsics.json')}
    V.record(d/'front177.json', dict(summary=summary, per_camera=sources, schedule=V.signature(graph), files=files,
                                     depth_comparisons=comparisons, source=graph['source'], da3_peak=peak,
                                     data={key: C.k.rawsha(v) for key, v in w.items()}))
    return w, summary, peak

