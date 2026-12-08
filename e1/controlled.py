"""Analytic occlusion test. Only the audit side can render additional true views."""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .io import backproject, project, sha, validate, write_json

K = np.array([[220., 0., 127.5], [0., 220., 127.5], [0., 0., 1.]])
Y, X = np.indices((256, 256), dtype=np.float64)
RAYS = np.stack([(X - 127.5) / 220, (Y - 127.5) / 220], axis=-1)
WEAK_LIMITS = (-.292, -.08, -.096, .096)
BOX = np.array([[.23, -.40, 1.73], [.58, .40, 2.65]])
CARD = np.array([[.303, -.342], [.525, .342]])
HIDDEN_Z = 2.20


def rotation(turns):
    return np.linalg.matrix_power(np.array([[0., -1.], [1., 0.]]), turns % 4)


def rotated_bounds(bounds, turns):
    p = bounds[:, :2] @ rotation(turns).T
    return np.stack([p.min(0), p.max(0)])


@lru_cache(maxsize=64)
def texture(idx, seed):
    # Textures are procedural optical-flow targets, not a downloaded image dataset.
    rng = np.random.default_rng(seed + 1009 * idx)
    tile = rng.integers(15, 240, (128, 128, 3), dtype=np.uint8)
    tile = cv2.resize(tile, (512, 512), interpolation=cv2.INTER_CUBIC)
    for _ in range(180):
        x, y = rng.integers(0, 512, 2)
        cv2.rectangle(tile, (int(x), int(y)), (int(x + 6), int(y + 6)),
                      (245, 237, 215) if x % 2 else (20, 20, 20), -1)
    return tile


def render(world, center):
    # Parallel optical axes. Rotate the object and all input poses together.
    O = rotation(world['turns'])
    c = O.T @ np.asarray(center)[:2]
    rays = RAYS @ O
    z0 = world['weak_z']
    layers = [(1, 3.35, (-4., 4., -4., 4.)),
              (2, 2.65, (-1.48, -.87, -1.48, .79)),
              (3, 2.88, (.96, 1.61, -.85, 1.58)),
              (4, 2.41, (-.65, .65, -.99, -.77)),
              (5, z0, tuple(z0 * a for a in WEAK_LIMITS)),
              (6, 1.08, (.027, .268, -.365, .365)),
              (7, .55, (-.18, -.024, .105, .312)),
              (8, .55, (-.18, -.024, -.312, -.105))]
    if world['has_card']:
        layers.append((9, HIDDEN_Z, tuple(CARD.T.ravel())))
    dep = np.full(X.shape, np.inf)
    ids = np.zeros(X.shape, np.int32)
    rgb = np.zeros((256, 256, 3), np.uint8)
    for i, z, (xmin, xmax, ymin, ymax) in layers:
        xy = rays * z + c
        u, v = xy[..., 0], xy[..., 1]
        mask = (u >= xmin) & (u <= xmax) & (v >= ymin) & (v <= ymax) & (dep > z)
        if mask.any():
            st = (xy / z * 220 + 256).astype(np.float32)
            rgb[mask] = cv2.remap(texture(i, world['seed']), st, None,
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[mask]
            ids[mask], dep[mask] = i, z
    return rgb, dep, ids


def audit_frames(world, poses):
    if not np.allclose(poses[:, :3, :3], np.eye(3)) or not np.allclose(poses[:, 2, 3], 0):
        raise ValueError('analytic fixture supports parallel lateral queries only')
    return np.stack([render(world, -E[:3, 3])[0] for E in poses])


def observations(world):
    turns = world['turns']
    cameras = np.tile(np.eye(4), (3, 1, 1))
    cameras[1:, :2, 3] = np.array([[0., -.245], [0., .245]]) @ rotation(turns).T
    views = [render(world, -cam[:3, 3]) for cam in cameras]
    if any((v[2] == 9).any() for v in views) or any((v[2] == 5).any() for v in views[1:]):
        raise RuntimeError('fixture visibility invariant violated')
    rgb, z, labels = views[0]
    weak = labels == 5
    # Withhold target depth. Known correspondence fixtures include only common
    # visible non-target background. The ambiguous patch gets a fixed prior.
    prior = np.where(weak, 2.14, z)
    mono = (1.7 / prior + .08).astype(np.float32)
    features = cv2.goodFeaturesToTrack(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                                       1100, .015, 5, mask=(~weak).astype('uint8'))
    uv = features[:, 0, :].astype(float)
    x, y = uv.astype(int).T
    anchors = backproject(uv, z[y, x], K)
    pairs = []
    for i in [1, 2]:
        p, _ = project(anchors, K, cameras[i])
        a, b = np.rint(p).astype(int).T
        ok = (a >= 3) & (a < 253) & (b >= 3) & (b < 253)
        ok[ok] &= views[i][2][b[ok], a[ok]] == labels[y[ok], x[ok]]
        pairs.append(np.column_stack([np.full(ok.sum(), i), uv[ok], p[ok]]))
    box = BOX.copy()
    box[:, :2] = rotated_bounds(BOX, turns)
    data = dict(images=np.stack([v[0] for v in views]), w2c=cameras,
                K=np.stack([K]*3), matches=np.vstack(pairs), mono=mono, labels=labels,
                weak=weak, hidden_box=box)
    validate(data)
    return data


def create(folder, seed=23, turns=0, far=False, empty=False):
    world = dict(seed=seed, turns=turns, weak_z=2.38 if far else 1.90, has_card=not empty)
    data = observations(world)
    public, audit = Path(folder) / 'input', Path(folder) / 'audit'
    public.mkdir(parents=True, exist_ok=False)
    audit.mkdir(exist_ok=False)
    path = public / 'scene.npz'
    np.savez_compressed(path, **data)
    write_json(public / 'manifest.json', dict(kind='controlled', sha256=sha(path),
               source='known correspondences and prior, not learned features'))
    write_json(audit / 'world.json', dict(world, input_sha256=sha(path)))
    return world


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--seed', type=int, default=23)
    p.add_argument('--turns', type=int, choices=range(4), default=0)
    p.add_argument('--far', action='store_true')
    p.add_argument('--empty', action='store_true')
    create(**vars(p.parse_args()))
