"""Audit each frozen generated prediction against both indistinguishable worlds."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from e1.evaluate import audit_targets, score
from e1.io import load_npz, read_json, sha, write_json


def pose_stats(poses, command, checks):
    """Compare independently fitted camera centres with requested centres after inference."""
    if poses.shape != (16, 4, 4) or command.shape != poses.shape or len(checks) != 16:
        raise ValueError("expected 16 frame checks and camera matrices")
    good = np.isfinite(poses).all(axis=(1, 2))
    if not np.array_equal(good, [c['reason'] == 'ok' for c in checks]):
        raise ValueError('inconsistent track and diagnostic validity')
    def centres(p):
        return -(p[:, :3, :3].transpose(0, 2, 1) @ p[:, :3, 3, None])[:, :, 0]

    goal = centres(command)
    baseline = np.linalg.norm(goal[-1])
    if not baseline > 0:
        raise ValueError('zero planned displacement')
    direction = goal[-1] / baseline
    error = np.linalg.norm(centres(poses[good]) - goal[good], axis=1)
    return dict(valid=int(good.sum()), reasons=dict(Counter(c['reason'] for c in checks)),
                median_command_error_m=float(np.median(error)) if good.any() else None,
                endpoint_ratio=(float(centres(poses)[-1] @ direction / baseline)
                                if good[-1] else None))


def audit_slot(root, run, i, tol=.05):
    data_path = root / 'cases' / f'c{i}' / 'input/scene.npz'
    twin_path = root / 'cases' / f'alt{i}' / 'input/scene.npz'
    state = read_json(run / 'run.json')
    cfg = state['config']
    if cfg['backend'] != 'cami' or cfg.get('world_sha256') is not None:
        raise ValueError('only generated video without oracle conditioning is eligible')
    if state['status'] != 'complete' or set(state['policies']) != {'none', 'fixed', 'active'}:
        raise ValueError('slot incomplete')
    if not sha(data_path) == sha(twin_path) == cfg['input_sha256']:
        raise ValueError('public inputs must be byte-identical')
    if sha(run / 'initial.npz') != state['initial_sha256']:
        raise ValueError('initialization has changed')
    data, initial = load_npz(data_path), load_npz(run / 'initial.npz')
    worlds = [read_json(p.parent.parent / 'audit/world.json') for p in (data_path, twin_path)]
    if any(w['input_sha256'] != cfg['input_sha256'] or w['turns'] != i for w in worlds):
        raise ValueError('audit labels belong to other inputs')
    if not worlds[0]['has_card'] or worlds[1]['has_card'] or worlds[0]['weak_z'] == worlds[1]['weak_z']:
        raise ValueError('expected opposite controlled labels')
    row = dict(slot=i, config=cfg, git_head=state['git_head'], failed_attempts=len(state['failures']),
               scope='Two alternative labels for one prediction. Not two independent samples.',
               policies={})
    for label, rec in state['policies'].items():
        if rec['status'] != 'complete' or sha(run / rec['prediction']) != rec['sha256']:
            raise ValueError('missing or changed prediction')
        pred = load_npz(run / rec['prediction'])
        metrics = [score(data, initial, pred, *audit_targets(data, w), tol) for w in worlds]
        detail = dict(card=metrics[0], empty=metrics[1], sha256=rec['sha256'],
                      direction=rec['direction'], actions=rec['actions'])
        if label != 'none':
            d = run / rec['directory']
            gen = read_json(d / 'clip/generation.json')
            if gen['status'] != 'complete' or gen['checkpoint_sha256'] != cfg['checkpoint_sha256']:
                raise ValueError('unverified clip')
            import hashlib
            from PIL import Image
            digest = hashlib.sha256()
            for j in range(16):
                with Image.open(d / 'clip/frames' / f'{j:03d}.png') as im:
                    if im.size != (256, 256) or im.mode != 'RGB':
                        raise ValueError('invalid saved frame')
                    digest.update(im.tobytes())
            if digest.hexdigest() != gen['frames_sha256']:
                raise ValueError('frames changed after generation')
            diag = read_json(d / 'readout.json')
            command = np.asarray(read_json(d / 'command.json')['w2c'])
            detail.update(pose=pose_stats(load_npz(d / 'tracks.npz')['poses'], command,
                                          diag['frame_checks']),
                          proposed=diag['hidden_proposals'], weak_points=diag['weak_points'],
                          peak_mib=gen['peak_allocated_bytes'] / 2**20,
                          sample_seconds=gen['sample_seconds'], frames_sha256=digest.hexdigest())
        row['policies'][label] = detail
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--batch', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(4):
        r = audit_slot(args.root, args.batch / f'slot-{i}', i)
        write_json(args.out / f'slot-{i}.json', r)
        rows.append(r)
    summary = {}
    for method in ('none', 'fixed', 'active'):
        entries = [r['policies'][method] for r in rows]
        weak = [e[w]['weak']['mae_after_mm'] for e in entries for w in ('card', 'empty')]
        valid = [e['pose']['valid'] for e in entries if 'pose' in e]
        def avg(world, key):
            return float(np.mean([e[world]['hidden'][key] for e in entries]))
        summary[method] = dict(card_recall=avg('card','recall'), card_false_m2=avg('card','false_m2'),
                               empty_false_m2=avg('empty','false_m2'), twin_weak_mae_mm=float(np.mean(weak)),
                               card_weak_mae_mm=float(np.mean([e['card']['weak']['mae_after_mm'] for e in entries])),
                               empty_weak_mae_mm=float(np.mean([e['empty']['weak']['mae_after_mm'] for e in entries])),
                               valid_poses=valid, clips=len(valid))
        print(method, summary[method], flush=True)
    write_json(args.out / 'summary.json', dict(policies=summary, slots=rows))


if __name__ == '__main__':
    main()
