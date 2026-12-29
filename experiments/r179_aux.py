"""R179B remeasurement of a fixed three-camera Pile surface.

A = r177_motion.motion followed by r177_motion.prep(..., evidence={}).
Store freeze(...) alongside A's checksummed w3, triplet graph and u3.
auxiliary(...) consumes two or seven extra photographs and temporary D7
depths only in the double-window geometric test. It never constructs a
larger field. The caller must pass the returned cache explicitly to optics.
There is no network inference, fitting, score access or file output here.
"""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch

if __package__:
    from . import r177_motion as M, r177_front as Front
else:
    import r177_motion as M
    import r177_front as Front

V = Front.V
need = V.need
PINS = {'front': '4cb60c5c0cdd807efc7974303eaf361feb365de1e92d7cc68b6c73e00c4c0225',
        'motion': 'eebd4af9200e801d585e78c3939616321ffa4bab7febe042afefe458de2b2ec7',
        'consensus': '3981fb07f6a22d994195912c4b8740bfa68117bfd587010e1eb5602cca75dbfd'}
TRIO = tuple(V.TRIO)
EVIDENCE = ('cycle', 'cycle_valid', 'count', 'width', 'rms_mm', 'angle', 'support_bits', 'conflict')
CORE = ('cycle', 'cycle_valid', 'support_bits', 'width')
VERSION = 'R179B-fixed-three-v1'


def _pins():
    for key, mod in (('front', Front), ('motion', M), ('consensus', M.consensus)):
        need(V.digest(Path(mod.__file__)) == PINS[key], f'changed {key}')
    need(M.ORDER == Front.ORDER and M.ORDER[:3] == TRIO and not set(M.ORDER).intersection(V.TEST), 'camera IDs')
    return dict(PINS, auxiliary=V.digest(Path(__file__)))


def _signed(obj):
    # Detach mutable references and reject nonfinite numbers before releasing a receipt.
    x = json.loads(json.dumps(obj, allow_nan=False, sort_keys=True))
    return dict(x, digest=V.signature(x))


def _check(obj, role, n):
    need(obj['digest'] == V.signature({k: v for k, v in obj.items() if k != 'digest'}), 'modified receipt')
    need(obj['role'] == role and obj['scan'] == n and obj['version'] == VERSION and obj['pins'] == _pins()
         and tuple(obj['source']) == TRIO and obj['positions'] == 3*M.SIZE[0]*M.SIZE[1], 'wrong branch or scan')


def _arrays(C, x):
    return {k: C.k.rawsha(v) for k, v in x.items()}


def _graph(C, n, trip, graph, N):
    need(n in V.SCANS and graph['strategy'] == 'information' and len(trip[2]) == N, 'input strategy')
    M.relation(N, graph, n, 'sparse', False)
    need('input' in graph and all(key in graph for key in ('protocol', 'views', 'seal', 'layout')), 'graph pins')
    M.check_graph_inputs(C, graph, trip)
    need(len(set(trip[3])) == len(trip[3]) == N, 'duplicate photograph')
    return dict(graph=V.signature(graph), input=graph['input'], views=graph['views'],
                protocol=graph['protocol'], seal=graph['seal'], layout=graph['layout'])


def _fixed(C, n, w3, trip3, u3, graph3):
    need(M.check_front(w3) == 3 and set(u3) == {'z', 'delta'}, 'three-source front or motion')
    M.check_trip(w3, trip3)
    M.check_move(C, w3, u3)
    g = _graph(C, n, trip3, graph3, 3)
    return dict(camera=g, front=_arrays(C, w3), motion=_arrays(C, u3))


def _data(C, data):
    need(set(data) == {'z', 'mask', 'target'}, 'data fields')
    for key, x in data.items():
        need(x.shape == (3, *M.SIZE) and x.dtype == (np.bool_ if key == 'mask' else np.float32)
             and np.isfinite(x).all(), f'three-source {key}')
    need(data['z'].min() > .01, 'depth')
    return _arrays(C, data)


def _cache(C, n, cache, data):
    need(set(cache) == {'n', 'mass', 'mean', 'ori', 'zmm'} and cache['n'] == n, 'cache branch')
    z, target = C.T(data['z']), C.T(data['target'])
    mask = C.T(data['mask'], torch.bool)
    tensors = {k: v for k, v in cache.items() if k != 'n'}
    for k, x in tensors.items():
        need(x.shape == z.shape and x.dtype == torch.float32 and x.device == z.device
             and bool(torch.isfinite(x).all()), f'cache {k}')
    need(torch.equal(z*1000., cache['zmm']) and torch.equal(torch.where(mask, target, 0.), cache['ori'])
         and bool((cache['mass'] >= 0).all()) and bool((cache['mass'] <= 1).all()), 'cache identity')
    return M.digest_map(C, tensors)


@torch.no_grad()
def freeze(C, n, w3, trip3, u3, graph3, data3, info3, motion3):
    """Return A's JSON-only receipt before consuming any auxiliary information."""
    fixed = _fixed(C, n, w3, trip3, u3, graph3)
    need(motion3['scan'] == n and tuple(motion3['source']) == TRIO and motion3['steps'] == 180
         and motion3['parameters'] == 3024 and motion3['fraction'] == .70
         and motion3['output'] == fixed['motion'], 'A must use 180 steps and 70% bounded motion')
    need(info3.get('branch') == 'sparse' and not info3.get('third') and
         tuple(info3['source']) == TRIO and 'current' in info3, 'A needs M.prep with evidence={}')
    need(info3['direct'] == int(data3['mask'].sum()) and np.all(data3['mask'][w3['keep']]), 'A direct targets')
    old = info3['current']
    need(old['signatures']['cycle'] == info3['d'] and old['signatures']['cycle_valid'] == info3['valid']
         and old['valid'] == info3['measured'], 'A evidence identity')
    _edge_report(info3, 3)
    control = {k: motion3[k] for k in ('steps', 'parameters', 'fraction', 'geo', 'paint', 'before')}
    return _signed(dict(version=VERSION, role='A', scan=n, source=list(TRIO), pins=_pins(),
                        positions=int(data3['z'].size), fixed=fixed, controller=control, data=_data(C, data3),
                        observations=old, mass=info3['mass'], mean=info3['mean'], direct=info3['direct'],
                        control_receipt=V.signature(motion3), prep_receipt=V.signature(info3)))


def _edges(N):
    active = {(i, j) for i in range(3) for j in range(N) if j != i}
    return active, active | {(j, i) for i, j in active}


def _edge_report(audit, N):
    active, closed = _edges(N)
    need(set(audit['windows']) == {'7', '5'}, 'two windows required')
    for window in audit['windows'].values():
        rows = window['edges']
        need(window['executed'] == len(rows) == len(closed) and window['selected'] == len(active)
             and {(e['i'], e['j']) for e in rows} == closed, 'incomplete direction set')
        for e in rows:
            i, j = e['i'], e['j']
            need(e['src'] == M.ORDER[i] and e['dst'] == M.ORDER[j]
                 and e['voting'] == ((i, j) in active) and 0 <= e['checked'] <= e['folded'], 'edge role')
        if N > 3:
            need(window['aux_checked'] == sum(e['checked'] for e in rows if e['i'] < 3 <= e['j']),
                 'extra observation count')


class _Search:
    """Audit the actual calls, not just the nominal edge counts in a graph."""
    def __init__(self, G, geometry, depth):
        self.G, self.uvgrid = G, G.uvgrid
        self.geometry, self.depth = geometry, depth
        _, closed = _edges(len(depth))
        self.expected = {(width, i, j) for width in (7, 5) for i, j in closed}
        self.sent, self.done = {}, set()
        self.width = None

    def sweep(self, index, w, K, im, z, i, j, steps, width):
        key = width, i, j
        need(key in self.expected and key not in self.sent and index == 0 and steps == 49
             and z is self.depth and w is self.geometry, 'unexpected search or duplicate direction')
        if width != self.width:
            need(len(self.sent) == len(self.done), 'unfinished prior window')
        self.width = width
        result = self.G.sweep(index, w, K, im, z, i, j, steps, width)
        self.sent[key] = tuple(id(result[k]) for k in ('d', 'folded', 'q', 't'))
        return result

    def cycle(self, z, bank, i, j):
        key = self.width, i, j
        need(key in self.sent and key not in self.done and z is self.depth, 'invalid reverse check')
        for a, b in ((i, j), (j, i)):
            need(self.sent.get((self.width, a, b)) ==
                 tuple(id(bank[a, b][k]) for k in ('d', 'folded', 'q', 't')), 'missing independent search')
        need(bank[i, j]['d'] is not bank[j, i]['d'], 'reused reverse query')
        self.G.cycle(z, bank, i, j)
        self.done.add(key)

    def receipt(self):
        need(self.done == self.expected == set(self.sent), 'unpaired measurements')
        return dict(searches=len(self.sent), cycles=len(self.done), windows=[7, 5], planes=49,
                    original_per_window=6, additional_per_window=3*(len(self.depth)-3),
                    reverse_per_window=3*(len(self.depth)-3), actual=sorted(self.done))


def _measurement_inputs(C, w3, trip3, u3, wN, tripN, N):
    # Deliberately never request a ten-view source prediction, feature, motion,
    # RGB fit, anchor, support map or Gaussian. The original three slots are A.
    K, E, photos, hs = tripN
    need(K.shape == (N, 3, 3) and E.shape == (N, 4, 4) and len(photos) == len(hs) == N
         and all(x.shape == (*M.NATIVE, 3) and x.dtype == np.uint8 for x in photos), 'native cameras')
    need(all(np.array_equal(a, b[:3]) for a, b in zip(trip3, tripN)), 'different three-source photographs')
    # The solver receives the original arrays from A even when N has rounded metadata.
    tri = (np.concatenate([trip3[0], K[3:]]), np.concatenate([trip3[1], E[3:]]),
           [*trip3[2], *photos[3:]], [*trip3[3], *hs[3:]])
    aux = {key: wN[key][3:] for key in ('K', 'E', 'center')}
    need(aux['center'].shape == (N-3, *M.SIZE) and np.isfinite(aux['center']).all()
         and aux['center'].min() > .01, 'temporary depth')
    geom = {k: np.concatenate([w3[k], aux[k]]) for k in ('K', 'E')}
    z = C.T(np.concatenate([u3['z'], aux['center']]))
    M.check_trip(dict(geom, center=z), tri)
    need(torch.equal(z[:3], C.T(u3['z'])), 'A endpoint changed')
    return tri, geom, z, _arrays(C, aux)


def _maps(C, evidence, audit, N):
    expected = {prefix+k for prefix in ('', 'original_') for k in EVIDENCE}
    need(set(evidence) == expected, 'incomplete pixel evidence')
    for key, x in evidence.items():
        need(x.shape == (3, *M.SIZE) and np.isfinite(x).all(), key)
    for prefix, label, count in (('original_', 'original', 3), ('', 'current', N)):
        q = {k: evidence[prefix+k] for k in EVIDENCE}
        bits, ok = q['support_bits'], q['cycle_valid']
        need(0 <= bits.min() and bits.max() < 1 << count and ok.dtype == np.bool_, 'support index')
        pop = np.array([i.bit_count() for i in range(1 << count)], np.int32)
        need(np.array_equal(pop[bits], q['count']) and np.array_equal(bits != 0, ok) and
             np.array_equal((q['width'] == 7) | (q['width'] == 5), ok)
             and not np.any(ok & q['conflict']), 'measurement source or weight')
        need(all(not np.any(bits[i] & (1 << i)) for i in range(3)), 'self support')
        need({k: C.k.rawsha(q[k]) for k in CORE} == audit[label]['signatures'], 'map signatures')
    old, now = evidence['original_cycle_valid'], evidence['cycle_valid']
    lost, added = old & ~now, ~old & now
    used = (evidence['support_bits'] >> 3) != 0
    need(not np.any(added & ~used) and not np.any(lost & ~evidence['conflict']), 'unexplained support change')
    counts = audit['comparison']
    need(counts['added'] == int(added.sum()) and counts['lost'] == int(lost.sum()) and
         counts['used_auxiliary'] == int(used.sum()), 'transition counts')
    per_source = []
    for i, camera in enumerate(TRIO):
        votes = {}
        for j in range(3, N):
            mask = (evidence['support_bits'][i] & (1 << j)) != 0
            votes[str(M.ORDER[j])] = dict(support=int(mask.sum()), added=int((mask & added[i]).sum()))
        per_source.append(dict(source=camera, original=int(old[i].sum()), current=int(now[i].sum()),
                               shared=int((old[i] & now[i]).sum()), added=int(added[i].sum()),
                               lost_to_conflict=int(lost[i].sum()), used_aux=int(used[i].sum()),
                               observers=votes))
    return per_source


def _guard(C, w, u, obs, data):
    """The original anchor can be overridden only within the original 2.5 mm gate."""
    old = C.T(w['keep'], torch.bool)
    y = C.T(w['z'])*torch.exp(C.T(w['delta'])*.001)*1000.
    actual = C.T(u['z'])*1000.+obs['cycle']
    valid = obs['cycle_valid']
    rejected = valid & old & ((actual-y).abs() > 2.5)
    need(torch.equal(C.T(data['mask'], torch.bool), old | valid) and
         torch.equal(C.T(data['target']), torch.where(valid & ~rejected, actual, y)), 'anchor protection')
    return dict(original=int(old.sum()), additions=int((~old & valid).sum()),
                protected=int(rejected.sum()), revised=int((old & valid & ~rejected).sum()))


@torch.no_grad()
def validate(C, n, w3, trip3, data, cache, report):
    """Check B's identity and three-source scope before fitting or reloading."""
    _check(report, 'B', n)
    need(M.check_front(w3) == 3 and _arrays(C, w3) == report['source_front'], 'wrong source front')
    M.check_trip(w3, trip3)
    M.check_graph_inputs(C, {'input': report['source_input']}, trip3)
    need(_data(C, data) == report['data'] and _cache(C, n, cache, data) == report['cache'],
         'stale or different update')
    need(report['cache']['mass'] == report['mass'] and report['cache']['mean'] == report['mean'],
         'stale propagation')
    return report['digest']


@torch.no_grad()
def auxiliary(C, n, w3, trip3, u3, wN, tripN, graphN, reference, graph3, evidence=None):
    """Return (data, cache, report). Only wN['K','E','center'][3:] are ever read.

    Pass evidence={} to retain both A and B maps. Otherwise only signatures
    and counts are returned. All reported transitions concern availability or
    agreement and do not indicate accuracy, which requires separate scoring.
    """
    _check(reference, 'A', n)
    fixed = _fixed(C, n, w3, trip3, u3, graph3)
    need(fixed == reference['fixed'], 'A was changed before remeasurement')
    N = graphN['N']
    need(N in (5, 10), 'two or seven auxiliary cameras required')
    g = _graph(C, n, tripN, graphN, N)
    need(all(g[k] == fixed['camera'][k] for k in ('protocol', 'views', 'seal')), 'different view release')
    need(evidence is None or (isinstance(evidence, dict) and not evidence), 'require new evidence mapping')
    tri, geom, z, auxiliary_hashes = _measurement_inputs(C, w3, trip3, u3, wN, tripN, N)
    # No C.cache side effect. r177_optics receives this branch's cache explicitly.
    search = _Search(C.G, geom, z)
    isolated = SimpleNamespace(G=search, T=C.T, k=C.k, operators=C.operators, cache={})
    maps = {}
    obs, audit = M.measure(isolated, geom, tri, z, M.all_neighbors(N, 3), maps, auxiliary=True)
    _edge_report(audit, N)
    calls = search.receipt()
    for key in ('signatures', 'valid', 'major', 'fill', 'dismissed_conflict', 'count_hist'):
        need(audit['original'][key] == reference['observations'][key], 'A replay drift: '+key)
    per_source = _maps(C, maps, audit, N)
    data, cache, details = M.writeback(isolated, n, w3, u3, obs)
    guard = _guard(C, w3, u3, obs, data)
    need(details['anchors']['disagree'] == guard['protected'] and
         details['anchors']['extra'] == guard['additions'], 'direct accounting')
    need(_fixed(C, n, w3, trip3, u3, graph3) == fixed, 'A modified during remeasurement')
    report = _signed(dict(details, version=VERSION, role='B', scan=n, source=list(TRIO),
                          branch='auxiliary', observers=list(M.ORDER[3:N]), pins=reference['pins'],
                          reference=reference['digest'], positions=int(data['z'].size),
                          source_input=fixed['camera']['input'], source_front=fixed['front'],
                          source_motion=fixed['motion'], controller=reference['controller'],
                          observer_graph=g['graph'], temporary_depth='D7 center', temporary=auxiliary_hashes,
                          data=_data(C, data), cache=_cache(C, n, cache, data), edge_checks=calls,
                          guard=guard, by_source=per_source, evidence=_arrays(C, maps), **audit))
    validate(C, n, w3, trip3, data, cache, report)
    if evidence is not None:
        evidence.update(maps)
    return data, cache, report

