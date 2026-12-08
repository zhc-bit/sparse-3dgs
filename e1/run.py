"""Run no-video, fixed and selected policies on exactly one frozen three-view input."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

import cv2
import numpy as np

from .initialize import initialize
from .io import load_npz, read_json, sha, validate, write_json
from .policy import motion, plan, target_features, update
from .readout import read_video


def clock():
    return datetime.now(timezone.utc).isoformat()


def git_head():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hash():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def request_video(a, data, route, folder):
    # Only this diagnostic path has an interface to extra true views.
    if a.backend == 'oracle':
        from .controlled import audit_frames
        world = read_json(a.world)
        if world['input_sha256'] != sha(a.input):
            raise ValueError('audit world belongs to a different fixture')
        frames = audit_frames(world, route)
        folder.mkdir()
        np.savez_compressed(folder / 'ideal_frames.npz', frames=frames)
        return frames
    if a.backend != 'cami':
        raise ValueError('no video requested')
    from .cami import generate
    return generate(data['images'][0], data['K'][0], route, repo=a.repo,
                    checkpoint=a.checkpoint, seed=a.seed, model_scale=a.model_scale,
                    output=folder)


def execute(a):
    if (a.backend == 'oracle') != (a.world is not None):
        raise ValueError('only oracle requires and accepts --world')
    if a.backend == 'cami' and any(x is None for x in (a.checkpoint, a.repo, a.model_scale)):
        raise ValueError('cami requires --repo --checkpoint --model-scale')
    if (not np.isfinite(a.baseline) or a.baseline <= 0 or
            (a.model_scale is not None and (not np.isfinite(a.model_scale) or a.model_scale <= 0))):
        raise ValueError('motion scales must be positive and finite')
    config = dict(seed=a.seed, baseline_m=a.baseline, backend=a.backend,
                  input_sha256=sha(a.input), source_sha256=source_hash(),
                  model_scale=a.model_scale, world_sha256=sha(a.world) if a.world else None,
                  checkpoint_sha256=sha(a.checkpoint) if a.checkpoint else None,
                  repo=str(a.repo.resolve()) if a.repo else None, fixed=a.fixed)
    out = a.out.resolve()
    meta = out / 'run.json'
    if meta.exists():
        if not a.resume:
            raise FileExistsError('run exists, use --resume with identical inputs or a new --out')
        state = read_json(meta)
        if state['config'] != config:
            raise ValueError('input/code/config changed, choose a fresh run directory')
        if 'initial_sha256' in state and sha(out / 'initial.npz') != state['initial_sha256']:
            raise ValueError('initialization integrity check failed')
        for label, r in state['policies'].items():
            if r['status'] == 'complete' and sha(out / r['prediction']) != r['sha256']:
                raise ValueError(f'output integrity check failed for {label}')
        if state['status'] == 'complete':
            print(f'Already complete: {meta}')
            return state
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('unexpected files in output directory')
        out.mkdir(parents=True, exist_ok=True)
        state = dict(config=config, git_head=git_head(), started=clock(), output=str(out),
                     python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                     visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), policies={},
                     failures=[], attempts=[], status='running')
    state['status'] = 'running'
    write_json(meta, state)
    started = time.monotonic()
    try:
        scene = load_npz(a.input)
        keys = {'images', 'K', 'w2c', 'matches', 'mono', 'labels', 'weak', 'hidden_box'}
        if set(scene) != keys:
            raise ValueError(f'input must contain only {sorted(keys)}')
        validate(scene)
        cv2.setRNGSeed(a.seed)
        init = initialize(**{k: scene[k] for k in keys - {'weak', 'hidden_box'}})
        selected, scores = plan(scene, init, a.baseline)
        if 'initial_sha256' not in state:
            np.savez_compressed(out / 'initial.npz', **init)
            state['initial_sha256'] = sha(out / 'initial.npz')
        else:
            saved = load_npz(out / 'initial.npz')
            if set(init) != set(saved) or not all(np.array_equal(saved[k], init[k], equal_nan=True) for k in init):
                raise ValueError('initial surface changed on resume')
        state.update(ranking=scores, selected=selected, anchors=len(init['anchor_xyz']),
                     preparation_seconds=time.monotonic() - started)
        strategies = {'none': None}
        if a.backend != 'none':
            strategies.update(fixed=a.fixed, active=selected)
        state['expected'] = list(strategies)
        write_json(meta, state)
        for label, direction in strategies.items():
            if state['policies'].get(label, {}).get('status') == 'complete':
                continue
            n = len(state['attempts']) + 1
            folder = out / f'{n:02d}_{label}'
            folder.mkdir()
            rec = dict(policy=label, direction=direction, status='running', started=clock(),
                       directory=folder.name, calls=0, actual_clip_seconds=0.)
            state['attempts'].append(rec)
            state['policies'][label] = rec
            write_json(meta, state)
            t = time.monotonic()
            try:
                read = None
                if direction is not None:
                    route = motion(direction, a.baseline)
                    write_json(folder / 'command.json', dict(w2c=route, K=scene['K'][0]))
                    rec['calls'] = 1
                    write_json(meta, state)
                    t_clip = time.monotonic()
                    try:
                        frames = request_video(a, scene, route, folder / 'clip')
                    finally:
                        rec['actual_clip_seconds'] = time.monotonic() - t_clip
                    # Routed camera commands and ground truth do not enter read_video.
                    u, v = np.rint(init['anchor_uv']).astype(int).T
                    background = ~scene['weak'][v, u]
                    read = read_video(scene['images'][0], frames, scene['K'][0],
                                      init['anchor_xyz'][background], init['anchor_uv'][background],
                                      target_features(scene), scene['hidden_box'],
                                      reference_depth=init['depth'])
                    write_json(folder / 'readout.json', read['diagnostics'])
                    np.savez_compressed(folder / 'tracks.npz',
                                        **{k: v for k, v in read.items() if k != 'diagnostics'})
                    rec['valid_poses'] = read['diagnostics']['valid_poses']
                pred, actions = update(scene, init, read)
                if a.backend == 'oracle' and read is not None:
                    actions['geometry_source'] = 'ideal_frame_diagnostic'
                    if actions['hidden_cells']:
                        actions['hidden_action'] = 'new_layer_diagnostic'
                path = folder / 'prediction.npz'
                np.savez_compressed(path, **pred)
                rec.update(status='complete', prediction=path.relative_to(out).as_posix(),
                           sha256=sha(path), actions=actions)
            except Exception as exc:
                rec.update(status='failed', error=repr(exc))
                (folder / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
                state['failures'].append(dict(policy=label, folder=folder.name, error=repr(exc)))
            finally:
                rec.update(finished=clock(), seconds=time.monotonic() - t)
                write_json(meta, state)
                print(label, rec['status'], rec.get('actions', rec.get('error')), flush=True)
        state['status'] = ('complete' if all(r['status'] == 'complete' for r in
                                           state['policies'].values()) else 'failed')
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed')
        state['failures'].append(dict(time=clock(), error=repr(exc)))
        raise
    finally:
        state['last_exit'] = clock()
        write_json(meta, state)
    return state


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--backend', choices=['none', 'oracle', 'cami'], required=True)
    p.add_argument('--baseline', type=float, required=True, help='end-point offset in metres')
    p.add_argument('--fixed', choices=['down', 'up', 'left', 'right'], default='down')
    p.add_argument('--seed', type=int, default=23)
    p.add_argument('--world', type=Path, help='extra true views for oracle diagnostics only')
    p.add_argument('--repo', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--model-scale', type=float, help='CamI2V units per physical metre')
    p.add_argument('--resume', action='store_true')
    return p


if __name__ == '__main__':
    result = execute(parser().parse_args())
    raise SystemExit(0 if result['status'] == 'complete' else 1)
