"""Registered continuation-stage synthetic candidate-construction comparison."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from . import r4_event_pilot as analytic


METHODS = ('anchor_overwrite_proxy', 'local_plane_proxy', 'full_structure_proxy')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, expected):
    if sha(path) != expected.lower():
        raise ValueError(f'Registered input changed: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def shape(name):
    sheet = analytic.sheet
    broad = (-.30, .30), (-.24, .24)
    edge = lambda x, y: np.maximum(0., 1-(x/.16)**2) * np.maximum(0., 1-(y/.14)**2)
    smooth = {
        'bump': lambda x,y: 1.20-.12*edge(x,y),
        'bowl': lambda x,y: 1.20+.12*edge(x,y),
        'saddle': lambda x,y: 1.20+.28*((x/.16)**2-(y/.14)**2)*edge(x,y),
        'arch': lambda x,y: 1.20-.105*np.sqrt(edge(x,y)),
        'slope': lambda x,y: 1.20+.4*x-.11*y,
    }
    if name in smooth:
        return [sheet(*broad, smooth[name], n=31)]
    shapes = {
        'plane': [(*broad,1.20)], 'plate': [(*broad,1.20)],
        'islands': [((-.30,-.058),broad[1],1.20),((.058,.30),broad[1],1.20)],
        'ribbon': [((-.055,.055),(-.13,.15),1.04)],
        'low_shelf': [((-.19,.19),(-.12,.12),1.34)],
        'raised_shelf': [((-.15,.16),(-.15,.14),1.15)],
        'asymmetric_islands': [((-.30,-.038),broad[1],1.20),((.087,.30),broad[1],1.20)],
        'hidden_steps': [((-.15,-.018),(-.13,.12),1.22),((-.018,.18),(-.13,.12),1.36)],
        'hidden_wedge': [((-.17,.17),(-.14,.13),lambda x,y:1.27 + .20*x)],
        'empty': [],
    }
    if name == 'diagonal_sliver':
        base = sheet((-.038,.038),(-.13,.13),1.06)
        base[:,:,0] += .42*base[:,:,1]
        return [base]
    return [sheet(x, y, z) for x,y,z in shapes[name]]


def orthoproxy(patch):
    flat = patch.reshape(-1,3)
    design = np.c_[flat[:,:2], np.ones(len(flat))]
    fitted = np.linalg.lstsq(design, flat[:,2], rcond=None)[0]
    copy = patch.copy()
    copy[:,:,2] = (design @ fitted).reshape(-1,3)
    return copy


def build(spec, branches, method):
    base = analytic.sheet((-.42,.42),(-.36,.36),1.48)
    screen = [analytic.sheet((-.32,.32),(-.25,.25),.89)] if 'screen' in spec else []
    branches = [branches[0], branches[0]] if method == 'anchor_overwrite_proxy' else branches
    out = []
    for mats in branches:
        geom = [orthoproxy(patch) for patch in mats] if method == 'local_plane_proxy' else mats
        internal = np.concatenate([base, *geom])
        depth = analytic.first_hit(internal, [analytic.CENTER_PX]*2, spec['event_x'])
        point = np.array([spec['event_x'],0.,depth])
        out.append((np.concatenate([internal, *screen]) if screen else internal, point))
    return out


def input_witnesses(spec, truth, cameras):
    refs = [[x,cameras['outer_anchor_y_m'],1.20] for x in cameras['outer_anchor_x_m']]
    if spec.get('real_center'):
        refs.append(truth[1])
    return [analytic.anchor_evidence(truth[0], np.asarray(p), cam) for p in refs
            for cam in cameras['input_camera_offsets_m']]


def execution_delta(mesh, truth, cameras):
    hits, misses = [], 0
    for cam in cameras['evaluation_camera_offsets_m']:
        target = analytic.project(truth[1], cam)
        for shift in cameras['test_offsets_px']:
            uv = target + shift
            if ((0 <= uv) & (uv < cameras['crop_px'])).all():
                z1 = analytic.first_hit(mesh, uv, cam)
                z0 = analytic.first_hit(truth[0], uv, cam)
                if z1 is None or z0 is None:
                    misses += 1
                else:
                    hits.append(abs(z1-z0)*1000.)
    return dict(n_rays=len(hits)+misses, missing=misses, max_abs_mm=max(hits, default=None))


def apply(spec, method, alternatives, truth, camera):
    anchors = input_witnesses(spec, truth, camera)
    compat = [i for i, (mesh,_) in enumerate(alternatives)
              if all(analytic.check_anchor(mesh,w)['passes'] for w in anchors)]
    votes = [0,0]
    checked = []
    decision = compat[0] if len(compat) == 1 else None
    depth_gap = abs(alternatives[0][1][2] - alternatives[1][1][2]) * 1000.
    if len(compat) == 2 and depth_gap > camera['candidate_depth_min_mm']:
        for cam in camera['virtual_camera_offsets_m']:
            tm = analytic.event_readout(*truth, cam)
            props = [analytic.event_readout(*candidate, cam) for candidate in alternatives]
            xy = np.array([p['event_uv_px'] for p in props])
            gap = float(np.linalg.norm(xy[1]-xy[0]))
            both = all(p['visible'] for p in props)
            admissible = bool(both and tm['visible'] and gap >= camera['novel_projection_min_px'])
            hits = []
            if admissible:
                error = np.linalg.norm(xy - tm['event_uv_px'], axis=1)
                hits = np.flatnonzero(error <= camera['readout_tolerance_px']).tolist()
                if len(hits) == 1:
                    votes[hits[0]] += 1
            checked.append(dict(cam_x_m=cam, projection_gap_px=gap, both_visible=both,
                                truth_visible=tm['visible'], unique_votes=hits, admissible=admissible))
        passed = [i for i in range(2) if votes[i] >= camera['min_novel_views'] and votes[1-i] == 0]
        decision = passed[0] if len(passed) == 1 else None
    # A selected label is credited only if its actual triangles reproduce the
    # controlled geometry on all independent action-audit rays.
    geometry = execution_delta(alternatives[decision][0], truth, camera) if decision is not None else None
    correct = (decision == spec['expected'] and (decision is None or
               (geometry['missing'] == 0 and geometry['max_abs_mm'] is not None
                and geometry['max_abs_mm'] <= camera['execution_first_hit_tolerance_mm'])))
    return dict(method=method, template=spec['id'], split=spec['split'], expected=spec['expected'], decision=decision,
                depth_gap_mm=depth_gap, anchors_compatible=compat, novel_votes=votes, novel_views=checked,
                execution=geometry, outcome='correct' if correct else 'missed' if decision is None else 'wrong')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('templates','cameras','out'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('template-sha','camera-sha'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    templates = load(a.templates, a.template_sha)['templates']
    cameras = load(a.cameras, a.camera_sha)
    if (len(templates) != 12 or Counter(t['split'] for t in templates) != {'dev':6,'independent_shape':6}
            or len(set(t['id'] for t in templates)) != 12):
        raise ValueError('Expected twelve distinct preregistered synthetic shape templates')
    for name,value in (('focal_length_px',analytic.FOCAL_PX),('principal_point_px',analytic.CENTER_PX),
                       ('crop_px',analytic.IMAGE_SIZE),('anchor_half_width_mm',analytic.ANCHOR_HALF_INTERVAL_M*1000)):
        if cameras[name] != value:
            raise ValueError(f'Registered {name} disagrees with frozen renderer')
    rows = []
    for spec in templates:
        branches = [shape(name) for name in spec['branches']]
        truth = build(spec, branches, 'full_structure_proxy')[spec['truth']]
        rows.extend(apply(spec, method, build(spec,branches,method), truth, cameras) for method in METHODS)
    scores = {}
    for method in METHODS:
        scores[method] = {split:dict(Counter(row['outcome'] for row in rows
                                          if row['method'] == method and row['split']==split))
                          for split in ('dev','independent_shape')}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(scope='Synthetic mechanism proxies, noiseless candidate-side and action rays; no real G1 evidence.',
         templates_sha256=a.template_sha.lower(), cameras_sha256=a.camera_sha.lower(), code_sha256=sha(Path(__file__)),
         b1_renderer_sha256=sha(Path(analytic.__file__)), scores=scores, n_trials=len(rows), results=rows),
         indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('36 sealed synthetic trials', scores, flush=True)


if __name__ == '__main__':
    main()
