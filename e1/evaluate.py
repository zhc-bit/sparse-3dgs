"""One-way audit of frozen predictions. No scoring function is used by e1.run."""
import argparse
from pathlib import Path

import numpy as np

from .io import load_npz, read_json, sha, write_json
from .policy import lattice


def audit_targets(scene, world):
    from .controlled import CARD, HIDDEN_Z, rotated_bounds
    xy, _ = lattice(scene['hidden_box'])
    lo, hi = rotated_bounds(CARD, world['turns'])
    inside = ((xy >= lo) & (xy <= hi)).all(1) & world['has_card']
    return (np.where(scene['weak'], world['weak_z'], np.nan),
            np.where(inside, HIDDEN_Z, 0.).reshape(32, 32))


def score(scene, initial, prediction, weak_gt, hidden_gt, tol):
    if (weak_gt.shape != (256, 256) or hidden_gt.shape != (32, 32)
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError('wrong audit grid or tolerance')
    if np.isinf(weak_gt).any() or np.isinf(hidden_gt).any() or (hidden_gt < 0).any():
        raise ValueError('use NaN for missing ground truth, 0 for known empty hidden cells')
    d0, d = initial['depth'], prediction['depth']
    mask = scene['weak']
    region = mask & np.isfinite(weak_gt) & (weak_gt > 0)
    use = region & np.isfinite(d0) & np.isfinite(d)
    before = np.abs(d0[use] - weak_gt[use])
    after = np.abs(d[use] - weak_gt[use])
    gain = before - after
    K = scene['K'][0]
    # Pixel footprint on the fronto-parallel plane at the reference point.
    weight = weak_gt[use].astype(float)**2 / (K[0, 0] * K[1, 1])
    protected = ~mask & np.isfinite(d0)
    bad = protected & ((np.abs(d-d0) > tol) | ~np.isfinite(d))
    weak = dict(requested_pixels=int(mask.sum()), gt_pixels=int(region.sum()),
                paired_pixels=int(use.sum()), protected_count=int(protected.sum()),
                protected_changes=int(bad.sum()), unscored_pixels=int(mask.sum()-use.sum()),
                mae_before_mm=float(before.mean()*1000) if use.any() else None,
                mae_after_mm=float(after.mean()*1000) if use.any() else None,
                projected_area_improved_m2=float(weight[gain > tol].sum()) if use.any() else None,
                projected_area_harmed_m2=float(weight[gain < -tol].sum()) if use.any() else None,
                projected_area_stable_m2=float(weight[np.abs(gain) <= tol].sum()) if use.any() else None,
                projected_area_corrected_m2=float(weight[(before > tol) & (after <= tol)].sum()) if use.any() else None,
                projected_area_broken_m2=float(weight[(before <= tol) & (after > tol)].sum()) if use.any() else None)
    # A point at the wrong depth both misses true area and hallucinates area.
    _, step = lattice(scene['hidden_box'])
    area = float(step.prod())
    pts = prediction['hidden_xyz']
    if not np.isfinite(pts).all() or (pts[:, 2] <= 0).any():
        raise ValueError('invalid predicted surface')
    ij = np.floor((pts[:, :2]-scene['hidden_box'][0, :2])/step).astype(int)
    if (ij < 0).any() or (ij >= 32).any() or len(np.unique(ij, axis=0)) != len(ij):
        raise ValueError('out-of-range or duplicate predicted cell')
    grid = np.zeros_like(hidden_gt, dtype=float)
    grid[ij[:, 1], ij[:, 0]] = pts[:, 2]
    known = np.isfinite(hidden_gt)
    truth = known & (hidden_gt > 0)
    present = known & (grid > 0)
    hit = present & truth & (np.abs(hidden_gt - grid) <= tol)
    hidden = dict(audited_cells=int(known.sum()), unverified_predictions=int(((grid > 0) & ~known).sum()),
                  valid_true_m2=float(truth.sum()*area) if known.any() else None,
                  recovered_m2=float(hit.sum()*area) if known.any() else None,
                  false_m2=float((present & ~hit).sum()*area) if known.any() else None,
                  missed_m2=float((truth & ~hit).sum()*area) if known.any() else None,
                  recall=float(hit.sum()/truth.sum()) if truth.any() else None,
                  precision=float(hit.sum()/present.sum()) if present.any() else None)
    return dict(weak=weak, hidden=hidden)


def evaluate(folder, input_path, world_path=None, labels=None, tol=.05):
    run = read_json(folder / 'run.json')
    cfg = run['config']
    if run['status'] != 'complete' or set(run['policies']) != set(run['expected']):
        raise RuntimeError('incomplete run; failures remain in run.json, no success-only scoring')
    if sha(input_path) != cfg['input_sha256']:
        raise ValueError('wrong input')
    data = load_npz(input_path)
    if (world_path is None) == (labels is None):
        raise ValueError('provide exactly one audit source')
    if world_path:
        world = read_json(world_path)
        if cfg['world_sha256'] and sha(world_path) != cfg['world_sha256']:
            raise ValueError('mismatched oracle world')
        if world['input_sha256'] != cfg['input_sha256']:
            raise ValueError('mismatched controlled world')
        weak, hidden = audit_targets(data, world)
    else:
        gt = load_npz(labels)
        if str(gt['input_sha256'].item()) != cfg['input_sha256']:
            raise ValueError('mismatched labels')
        weak, hidden = gt['weak_depth_m'], gt['hidden_z_m']
    result = dict(backend=cfg['backend'], input_sha256=cfg['input_sha256'],
                  label_sha256=sha(world_path or labels), tolerance_m=tol,
                  ideal_frames_only=cfg['backend']=='oracle', failed_attempts=len(run['failures']),
                  scope='local XY cell audit, not official DTU Chamfer', policies={})
    init = load_npz(folder / 'initial.npz')
    if sha(folder / 'initial.npz') != run['initial_sha256']:
        raise ValueError('initial surface changed')
    for name in run['expected']:
        rec = run['policies'][name]
        file = folder / rec['prediction']
        if rec['status'] != 'complete' or sha(file) != rec['sha256']:
            raise ValueError('prediction missing or changed')
        row = score(data, init, load_npz(file), weak, hidden, tol)
        attempts = [a for a in run['attempts'] if a['policy'] == name]
        row.update(calls=sum(a['calls'] for a in attempts),
                   recorded_wall_seconds=sum(a.get('seconds', 0.) for a in attempts),
                   interrupted_cost_unknown=any('seconds' not in a for a in attempts),
                   actions=rec['actions'], valid_poses=rec.get('valid_poses'))
        result['policies'][name] = row
    write_json(folder / 'metrics.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--input', required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--world', type=Path)
    group.add_argument('--labels', type=Path)
    p.add_argument('--tolerance-m', type=float, required=True)
    a = p.parse_args()
    result = evaluate(a.run, a.input, a.world, a.labels, a.tolerance_m)
    for name, r in result['policies'].items():
        print(name, 'weak MAE (mm)', r['weak']['mae_after_mm'],
              'recovered (m2)', r['hidden']['recovered_m2'], 'false (m2)', r['hidden']['false_m2'])
