"""Small, explicit data boundaries. No pickle, remote calls or implicit weights."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda a: a.tolist()) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def project(xyz, K, w2c):
    p = np.asarray(xyz) @ w2c[:3, :3].T + w2c[:3, 3]
    h = p @ K.T
    return h[:, :2] / np.maximum(h[:, 2:], 1e-10), p[:, 2]


def backproject(uv, z, K):
    uv = np.asarray(uv)
    return (np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T
            * np.asarray(z).reshape(-1, 1))


def validate(data):
    shapes = dict(images=(3, 256, 256, 3), K=(3, 3, 3), w2c=(3, 4, 4),
                  labels=(256, 256), weak=(256, 256), hidden_box=(2, 3))
    for key, shape in shapes.items():
        if key not in data or data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f'invalid {key}, expected finite {shape}')
    K, E, box = (data[k] for k in ('K', 'w2c', 'hidden_box'))
    R = E[:, :3, :3]
    if (not np.allclose(E[0], np.eye(4), atol=1e-5)
            or not np.allclose(E[:, 3], [0, 0, 0, 1])
            or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(R), 1, atol=1e-4)):
        raise ValueError('extrinsics must be rigid w2c, first frame = I')
    if (np.any(K[:, (0, 1), (0, 1)] <= 0) or not np.allclose(K[:, 2], [0, 0, 1])
            or np.any(box[1] <= box[0]) or box[0, 2] <= 0):
        raise ValueError('invalid calibration or exploration volume')
    if data['images'].dtype != np.uint8 or not data['weak'].any():
        raise ValueError('need uint8 RGB and a nonempty weak mask')
    if data['weak'].dtype != np.bool_ or not np.issubdtype(data['labels'].dtype, np.integer):
        raise ValueError('invalid mask dtypes')
