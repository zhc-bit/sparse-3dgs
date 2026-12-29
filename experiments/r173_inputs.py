"""Verified scan24 PileCenter RGB and metric calibrations, in r52_crops format.
Requires $V/raw24.zip (the three full photos only), $J/data/small_overlap/scan24
and the pinned r173_queue module. No evaluation data or old job paths are used.
"""
from pathlib import Path
import hashlib
import json
import os
import struct
import tempfile
import time
import zipfile

import cv2
import numpy as np

if __package__:
    from . import r173_queue as q
else:
    import r173_queue as q

VIEWS = (22, 25, 28)
FULL = {
    22: '1164f2428f75c9b2f7a7fdd1bc98cb5c6e453b107487a05cd7c9e2f6196f83ca',
    25: 'a79a179d3a8967f7e5ab16f15c174530b68c62dd06b995dae0b2777012be8f1d',
    28: 'e1a15de15dda31c8e33cb03cb4602ac67fb5e9d66df5d748791cb23abcd24fd0',
}
QUEUE = 'aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854'
CAMERA = 'a2aca767d84999ea76e3c002de0e21fe189b9d28c43b211862a3e31339b72705'
RELEASE = '011dce86edf96111fd86be09e84cda13799cc0573dec3b015165865c808e2dd9'
sha, require = q.digest, q.require


def safe(parent, path):
    require(path.is_absolute() and parent in path.parents and path.resolve() == path and
            '..' not in path.parts, f'unsafe path {path}')
    return path


def put(root, path, x):
    """Never overwrite a previous, different input or receipt."""
    safe(root, path)
    data = x if isinstance(x, bytes) else json.dumps(x, allow_nan=False, sort_keys=True, indent=2).encode()
    expected = hashlib.sha256(data).hexdigest()
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '-', delete=False) as tmp:
            p = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            os.link(p, path)
        finally:
            p.unlink()
    require(sha(path) == expected, f'changed input, use an independent workspace: {path}')
    return expected


def calibration(a, v):
    """Same camera-only decomposition, units and skew policy as e1.prepare."""
    p = a[f'world_mat_{v}'][:3].astype(np.float64)
    require(np.isfinite(p).all() and np.linalg.det(p[:, :3]) > 0, 'invalid world_mat')
    k, r, center = cv2.decomposeProjectionMatrix(p)[:3]
    k /= k[2, 2]
    e = np.eye(4)
    e[:3, :3] = r
    e[:3, 3] = -r @ (center[:3, 0]/center[3, 0])
    e[:3, 3] *= .001
    require(abs(k[0, 1]) < .01 and np.allclose(r @ r.T, np.eye(3), atol=1.e-6) and
            abs(np.linalg.det(r)-1) < 1.e-6, 'invalid pinhole')
    k[0, 1] = k[1, 0] = 0.
    return k, e


def colmap(d):
    cams = (d/'sparse/0/cameras.bin').read_bytes()
    require(len(cams) == 176 and struct.unpack_from('<Q', cams)[0] == 3, 'three COLMAP cameras')
    lenses = {}
    for i in range(3):
        ci, kind, w, h, fx, fy, cx, cy = struct.unpack_from('<iiQQ4d', cams, 8+56*i)
        require(ci not in lenses and (kind, w, h, cx, cy) == (1, 1554, 1162, 777., 581.), 'lens identity')
        lenses[ci] = np.array([[fx, 0, cx-.5], [0, fy, cy-.5], [0., 0., 1.]])
    buf = (d/'sparse/0/images.bin').read_bytes()
    require(struct.unpack_from('<Q', buf)[0] == 3, 'three COLMAP poses')
    pose, start = {}, 8
    for _ in range(3):
        _, w, x, y, z, tx, ty, tz, ci = struct.unpack_from('<i7di', buf, start)
        stop = buf.index(b'\0', start+64)
        filename = buf[start+64:stop].decode()
        v = int(Path(filename).stem)
        require(v in VIEWS and v not in pose and filename == f'{v:04d}.png', filename)
        start = stop+9+24*struct.unpack_from('<Q', buf, stop+1)[0]
        u = np.array([x, y, z])
        require(abs(w*w+u@u-1.) < 1.e-8, 'quaternion norm')
        cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        e = np.eye(4)
        e[:3, :3] = (w*w-u@u)*np.eye(3)+2*np.outer(u, u)+2*w*cross
        e[:3, 3] = [tx, ty, tz]
        pose[v] = (lenses[ci], e, ci)
    require(len(pose) == 3 and start == len(buf), 'unmatched poses')
    return pose


def decode(b, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.frombuffer(b, dtype=np.uint8), flag)


def prepare(v, j):
    cv2.setNumThreads(1)
    require(sha(Path(q.__file__)) == QUEUE and q.SCANS['24'] == RELEASE, 'queue identity')
    d = safe(j, j/'data/small_overlap/scan24')
    require(q.verify_data(d, 24) == RELEASE, 'scan package')
    src = safe(v, v/'raw24.zip')
    out = safe(j, j/'pile')
    dest = out/'inputs'
    cameras = d/'cameras.npz'
    require(sha(cameras) == CAMERA, 'camera archive')
    poses = colmap(d)
    with np.load(cameras, allow_pickle=False) as cal:
        native = {n: calibration(cal, n) for n in VIEWS}
        # Check equivalence only. The field uses native poses directly.
        scale = np.stack([cal[f'scale_mat_{n}'].astype(float) for n in VIEWS])
    require(np.allclose(scale, scale[0], atol=1.e-6, rtol=0) and
            np.array_equal(scale[0, :3, :3], np.eye(3)*scale[0, 0, 0]), 'world normalization')
    unit = float(scale[0, 0, 0])/1000.
    origin = scale[0, :3, 3]/1000.
    require(0 < unit < 3, 'scale')
    w, h = 1554, 1162
    sx, sy = 1600/w, 1200/h
    transform = np.array([[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]])
    corners = np.array([[-.5, -.5, 1.], [w-.5, h-.5, 1.], [776.5, 580.5, 1.]])
    photos, raw_photos, views = [], [], []
    with zipfile.ZipFile(src) as z:
        require(sorted(z.namelist()) == [f'{n:06d}.png' for n in VIEWS], 'expected exactly three full PNG images')
        for n in VIEWS:
            name = f'{n:06d}.png'
            require(0 < z.getinfo(name).file_size <= 16 << 20, 'unexpected size')
            data = z.read(name)
            require(hashlib.sha256(data).hexdigest() == FULL[n], 'wrong full RGB ' + name)
            original = decode(data)
            require(original.shape == (1200, 1600, 3) and original.dtype == np.uint8, 'full RGB')
            release = d/f'images/{n:04d}.png'
            encoded = release.read_bytes()
            require(encoded[24:26] == b'\x08\x06', 'expected 8-bit RGBA PNG')
            rgb = decode(encoded, cv2.IMREAD_COLOR)
            k, e = native[n]
            a, pose, ci = poses[n]
            offset = np.rint(k[:2, 2]-[777., 581.]).astype(int)
            x, y = map(int, offset)
            require((x, y) == (46, 38) and rgb.shape == (h, w, 3) and
                    np.array_equal(original[y:y+h, x:x+w], rgb), 'inconsistent crop')
            normalized = e.copy()
            normalized[:3, 3] = (e[:3, :3]@origin+e[:3, 3])/unit
            err = float(abs(normalized-pose).max())
            focal = float(abs((np.diag(k)-np.diag(a))[:2]).max())
            require(err < 1.e-5 and focal < .003, 'COLMAP camera mismatch')
            c = transform @ a
            rayerr = float(abs(np.linalg.inv(c)@transform@corners.T-np.linalg.inv(a)@corners.T).max())
            require(abs(c[:2, 2]-[799.5, 599.5]).max() < 1.e-8 and rayerr < 1.e-12, 'ray mismatch')
            target = out/f'photos/scan24/{name}'
            raw = out/f'raw/scan24/{name}'
            put(out, raw, data)
            resized = cv2.resize(rgb, (1600, 1200), interpolation=cv2.INTER_LINEAR)
            ok, buf = cv2.imencode('.png', resized, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            require(ok, 'PNG encoder')
            image_hash = put(out, target, buf.tobytes())
            require(np.array_equal(decode(target.read_bytes()), resized), 'PNG roundtrip')
            photos.append(dict(file=str(target), sha256=image_hash, K=c.tolist(), w2c=e.tolist()))
            raw_photos.append(dict(file=str(raw), sha256=FULL[n], K=k.tolist(), w2c=e.tolist()))
            views.append(dict(camera=n, release_camera=ci, hash=sha(release), original=FULL[n],
                              crop=[x, y, w, h], same_pixels=True, alpha_used=False, pinhole=a.tolist(),
                              pose_error=err, focal_error=focal, ray_error=rayerr,
                              rgb_sha256=hashlib.sha256(np.ascontiguousarray(resized[:, :, ::-1])).hexdigest(),
                              offset_exact_minus_center=(k[:2, 2]-offset-a[:2, 2]).tolist()))
            print('CHECK24', n, 'pose', err, 'focal', focal, 'ray', rayerr, 'resized', image_hash, flush=True)
    raw_manifest = put(out, out/'raw/scan24.json', dict(name='scan24', units='m', aperture='matched', photos=raw_photos))
    m = put(out, dest/'scan24.json', dict(name='scan24', units='m', aperture='rectified', photos=photos))
    checks = dict(manifest=m, images=[p['sha256'] for p in photos], scan=24, source=raw_manifest,
                  views=views, unit=unit, origin=origin.tolist(), script=sha(Path(__file__)),
                  protocol='R173-PileCenter-reconstruction-v1', reference='r52_crops.selected',
                  camera=CAMERA, release=RELEASE, raw_zip=sha(src), queue=QUEUE,
                  opencv=cv2.__version__, numpy=np.__version__, order=list(VIEWS),
                  note='Fresh validation on the new partition. Only RGB from the three images enters Pile.')
    h = put(out, dest/'scan24.checks.json', checks)
    pin = put(out, dest/'scan24.sealed.json', dict(scan=24, manifest=m, checks=h, script=checks['script'],
                                                    protocol=checks['protocol'], release=RELEASE))
    print('SEALED24', dest, m, h, pin, flush=True)
    return checks


def main():
    v, j = Path(os.environ['V']), Path(os.environ['J'])
    require(v.name == 'VRLab' and v.resolve(strict=True) == v and safe(v, j).is_dir(), 'root')
    for path in (Path(__file__).absolute(), Path(q.__file__).absolute(), j/'logs'):
        safe(j, path)
    log = j / 'logs' / f'pile-inputs-{time.time_ns()}.json'
    req = dict(begin=time.time(), script=sha(Path(__file__)), pid=os.getpid(), raw=str(v/'raw24.zip'),
               output=str(j/'pile/inputs'), status='started')
    q.save(log, req)
    try:
        checks = prepare(v, j)
        req.update(status='complete', checks=checks)
    except BaseException as ex:
        req.update(status='failed', error=repr(ex))
        raise
    finally:
        q.save(log, dict(req, end=time.time()))


if __name__ == '__main__':
    main()

