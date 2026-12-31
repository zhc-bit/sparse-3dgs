"""DP-GS small_overlap scan110 only. Preserve its nonstandard release PLY.
The upstream DTU colmap_sfm path points to dense/fused.ply, but this particular
file has no visibility records and unknown producer. Do not infer tracks.
FatesGS fetchPly needs normals, which create_from_pcd ignores. As in its
storePly, fill zeros. Do not change any coordinates, colors or point order.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import cv2
import numpy as np

BASE = Path('/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab')
HERE = Path(__file__).absolute()
REPO = 'a721d3181ace57f79e3e65db4a45b7501a21798e'
IDS = (22, 25, 28)
SCANS = (110,)
RAW_PLY = "610bb1cd540adb6efac94ca0a25932ae374eca3ff44982db8cde35851addd901"
RAW_SET = "5bcc237dc50b0034f9f8ac3027870a49a86679c68d9dc50764a687a1e69fdfcb"
OUTPUT_PLY = "808fdde5b6cfddeae3754f2910960f0437832817b37208e1e266fc6977a0d563"
ORIGIN = dict(release="DP-GS small_overlap scan110 dense/fused.ply",
              producer="unknown", visibility="no tracks in release .vis",
              conversion="unchanged XYZ/RGB and order, drop constant alpha=255, add zero normals",
              projected_support_note="in-frame projections only, not observed visibility")
FILES = [f'images/{v:04d}.png' for v in IDS] + [
    'cameras.npz', 'sparse/0/cameras.bin', 'sparse/0/images.bin',
    'dense/fused.ply', 'dense/fused.ply.vis']


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root, path):
    need(path.is_absolute() and root in path.parents and '..' not in path.parts
         and path.resolve() == path and not path.is_symlink(), path)
    return path


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def compact(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def roots():
    v, j, r = [Path(os.environ[k]) for k in ('V', 'J', 'R')]
    if os.name == 'nt':
        need(v.drive.upper() == 'D:' and v.name == 'VRLab', 'D: fixture only')
    else:
        need(v == BASE, 'workspace')
    need(__debug__ and v.resolve(strict=True) == v and j == v/'r173-2915348'
         and r == v/'final-31184735' and j.is_dir() and r.is_dir(), 'job folders')
    safe(v, j)
    safe(v, r)
    need(j in HERE.parents or r in HERE.parents, 'script outside job')
    safe(v, HERE)
    return safe(j, j/'data/small_overlap'), safe(r, r/'fates')


def check_or_add(root, path, blob, write):
    safe(root, path)
    if write and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.fates-', delete=False) as f:
            tmp = Path(f.name)
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    need(path.is_file() and path.read_bytes() == blob, ('different or missing output', path))
    return digest(blob)


def camera_table(cameras, images):
    need(len(cameras) == 176 and struct.unpack_from('<Q', cameras)[0] == 3
         and struct.unpack_from('<Q', images)[0] == 3, 'three calibrated cameras')
    lenses = {}
    for i in range(3):
        cid, kind, w, h, fx, fy, cx, cy = struct.unpack_from('<iiQQ4d', cameras, 8+56*i)
        need(cid not in lenses and (kind, w, h, cx, cy) == (1, 1554, 1162, 777., 581.), 'lens')
        lenses[cid] = np.array([[fx, 0., cx-.5], [0., fy, cy-.5], [0., 0., 1.]])
    pose, offset = {}, 8
    for _ in range(3):
        _, w, x, y, z, tx, ty, tz, cid = struct.unpack_from('<i7di', images, offset)
        end = images.index(b'\0', offset+64)
        name = images[offset+64:end].decode('ascii')
        vid = int(name.split('.')[0])
        need(vid in IDS and vid not in pose and name == f'{vid:04d}.png', name)
        offset = end+9+24*struct.unpack_from('<Q', images, end+1)[0]
        u = np.array([x, y, z])
        need(abs(w*w + u@u - 1.) < 1.e-8, 'quaternion')
        cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        e = np.eye(4)
        e[:3, :3] = (w*w-u@u)*np.eye(3) + 2*np.outer(u, u) + 2*w*cross
        e[:3, 3] = [tx, ty, tz]
        pose[vid] = (lenses[cid], e, [w, x, y, z, tx, ty, tz])
    need(offset == len(images) and set(pose) == set(IDS), 'wrong camera count')
    return pose


def convert(ply, vis):
    need(digest(ply) == RAW_PLY and vis == bytes(8), 'unexpected scan110 release')
    body = ply.split(b'end_header\n', 1)[1]
    points = np.frombuffer(body, dtype=[('xyz','<f4',(3,)), ('rgb','u1',(3,)), ('alpha','u1')])
    need(len(points) == 14876 and (points['alpha'] == 255).all()
         and np.isfinite(points['xyz']).all(), 'scan110 points')
    header = '\n'.join(['ply', 'format binary_little_endian 1.0', 'element vertex 14876']
                       + ['property float '+x for x in 'x y z nx ny nz'.split()]
                       + ['property uchar '+x for x in 'red green blue'.split()]
                       + ['end_header', '']).encode('ascii')
    rows = np.zeros(len(points), dtype=[('xyz','<f4',(3,)), ('n','<f4',(3,)), ('rgb','u1',(3,))])
    rows['xyz'], rows['rgb'] = points['xyz'], points['rgb']
    result = header + rows.tobytes()
    need(digest(result) == OUTPUT_PLY, 'conversion')
    return points['xyz'].astype(np.float64), result


def prepare(src, root, n, write, audit=False):
    need(n in SCANS and not (write and audit), 'outside R184 or invalid mode')
    seal = safe(root, root/'audit184'/f'scan{n}.json')
    need(audit or seal.is_file(), ('run audit first', n))
    scene = safe(src, src/f'scan{n}')
    dest = safe(root, root/f'scan{n}')
    raw = {k: safe(scene, scene/k).read_bytes() for k in FILES}
    hashes = {name: digest(data) for name, data in raw.items()}
    need(len(hashes) == 8 and len(set(hashes.values())) == 8, ('duplicate sources', n))
    need(digest(compact(hashes)) == RAW_SET, 'scan110 source signature')
    xyz, converted = convert(raw['dense/fused.ply'], raw['dense/fused.ply.vis'])
    count = len(xyz)
    support = None
    if not audit:
        need(hashes == json.loads(seal.read_bytes())['sources'], ('changed sources', n))
    pose = camera_table(raw['sparse/0/cameras.bin'], raw['sparse/0/images.bin'])
    import io
    with np.load(io.BytesIO(raw['cameras.npz']), allow_pickle=False) as a:
        scales = [a[f'scale_mat_{v}'].astype(np.float64) for v in IDS]
        world = [a[f'world_mat_{v}'][:3].astype(np.float64) for v in IDS]
    scale = scales[0]
    need(np.allclose(scales, scale, atol=1.e-6, rtol=0) and 0 < scale[0, 0] < 3000
         and np.array_equal(scale[:3, :3], np.eye(3)*scale[0, 0])
         and np.array_equal(scale[3], [0., 0., 0., 1.]), 'scale_mat')
    sx, sy = 1600/1554, 1200/1162
    resize = np.array([[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]])
    probes = np.array([[-.5, -.5, 1.], [776.5, 580.5, 1.], [1553.5, 1161.5, 1.]]).T
    cameras, images, pairs, views = [], [], ['3'], []
    in_frame = np.zeros(count, dtype=np.uint8)
    payload = {'dense/fused.ply': converted}
    for idx, vid in enumerate(IDS):
        lens, e, qt = pose[vid]
        k, rot, c = cv2.decomposeProjectionMatrix(world[idx])[:3]
        k /= k[2, 2]
        ext = np.eye(4)
        ext[:3, :3] = rot
        ext[:3, 3] = rot @ (scale[:3, 3]-c[:3, 0]/c[3, 0])/scale[0, 0]
        pose_error = float(np.max(np.abs(e-ext)))
        need(pose_error < 1.e-5 and np.max(np.abs(np.diag(k-lens)[:2])) < .003
             and np.array_equal(np.rint(k[:2, 2]-[777., 581.]), [46, 38]), 'extrinsic or crop')
        target = resize @ lens
        err = float(np.max(np.abs(np.linalg.solve(target, resize @ probes)-np.linalg.solve(lens, probes))))
        need(err < 1.e-12 and np.max(abs(target[:2, 2]-[799.5, 599.5])) < 1.e-8, 'ray mismatch')
        z = (xyz @ e[:3, :3].T + e[:3, 3]) @ target.T
        xy = z[:, :2] / z[:, 2:]
        # The centered DP aperture differs by subpixel rounding from a crop
        # projected with the nominal DTU K. Preserve every dense point.
        visible = ((xy >= -.5) & (xy < [1599.5,1199.5])).all(axis=1)
        outside = int((~visible).sum())
        need((z[:, 2] > 0).all() and np.isfinite(xy).all(), 'point depth and projection')
        # Points may lack support in the third view. Allow half a pixel of
        # rounding at the two supporting image boundaries, as in R181.
        in_frame += ((xy >= -1.) & (xy < [1600.,1200.])).all(axis=1)
        data = np.frombuffer(raw[f'images/{vid:04d}.png'], dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        need(bgr is not None and bgr.shape == (1162, 1554, 3) and bgr.dtype == np.uint8, 'source RGB')
        bgr = cv2.resize(bgr, (1600, 1200), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode('.png', bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        need(ok and np.array_equal(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), bgr), 'lossless RGB')
        name = f'{idx:04d}.png'
        payload['images/'+name] = buf.tobytes()
        cameras.append(f'{idx+1} PINHOLE 1600 1200 {target[0,0]:.17g} {target[1,1]:.17g} 800 600')
        images.append(f'{idx+1} ' + ' '.join(format(x,'.17g') for x in qt) + f' {idx+1} {name}\n')
        pairs.extend([str(idx), '2 ' + ' '.join(f'{j} 1.0' for j in range(3) if j != idx)])
        views.append(dict(index=idx, camera=vid, name=name, K_pixel_center=target.tolist(),
                          projected_outside=outside, projected_inside=len(xyz)-outside,
                          w2c_normalized=e.tolist(), pose_error=pose_error, resize_ray_error=err,
                          rgb_sha256=digest(bgr[:, :, ::-1].tobytes())))
    for key, data in [('sparse/0/cameras.txt', cameras), ('sparse/0/images.txt', images), ('pair.txt', pairs)]:
        payload[key] = ('\n'.join(data)+'\n').encode('ascii')
    # Dense points are supplied directly. No sparse tracks are synthesized.
    payload['sparse/0/points3D.txt'] = b'# Dense initialization only.\n'
    need((in_frame >= 2).all(), ('invalid projected support', n, int((in_frame < 2).sum())))
    projected = {str(k): int((in_frame == k).sum()) for k in (2, 3)}
    need(projected == {'2': 2431, '3': 12445}, 'unexpected scan110 projections')
    verified = dict(scan=n, views=views, source_order=IDS, sources=hashes,
                    sizes={k:len(b) for k,b in raw.items()}, release=digest(compact(hashes)),
                    vertices=count, visibility=support, scale_mat_to_dtu_mm=scale.tolist(),
                    projected_support=projected, origin=ORIGIN, converted_sha256=OUTPUT_PLY,
                    script=digest(HERE.read_bytes()))
    signature = check_or_add(root, seal, compact(verified)+b'\n', audit)
    if audit:
        print('R184B_AUDIT', n, count, support, [v['projected_outside'] for v in views],
              verified['release'], signature, flush=True)
        return
    depth = safe(dest, dest/'depth_npy')
    if write:
        depth.mkdir(parents=True, exist_ok=True)
    need(depth.is_dir(), 'missing depth interface')
    out = {key: check_or_add(root, dest/key, b, write) for key, b in payload.items()}
    allowed = set(out) | {f'depth_npy/{i:04d}_pred.npy' for i in range(3)}
    directories = {'sparse', 'sparse/0', 'images', 'dense', 'depth_npy'}
    for f in dest.rglob('*'):
        safe(dest, f)
        need(f.relative_to(dest).as_posix() in (directories if f.is_dir() else allowed), f)
    record = dict(scan=n, audit_sha256=signature, sources=hashes, inputs=out, script=digest(HERE.read_bytes()),
                  method='FatesGS with DP-GS small_overlap scan110 release PLY, producer unknown',
                  origin=ORIGIN, projected_support=projected,
                  upstream=REPO, views=views, source_order=IDS, visibility=support, vertices=len(xyz),
                  alpha=False, masks=False, crop=[46, 38, 1554, 1162], resolution=[1600, 1200],
                  training=[800, 600], scale_mat_to_dtu_mm=scale.tolist(),
                  depth='Marigold predictions required separately. No fallback.')
    pin = check_or_add(root, root/'records'/f'scan{n}.json', compact(record)+b'\n', write)
    print('RGB_CAMERA_DENSE_OK', n, len(xyz), support, pin, flush=True)
    return depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['audit', 'prepare', 'verify', 'check-depth'])
    parser.add_argument('--scans', nargs='+', type=int, choices=SCANS, default=list(SCANS))
    a = parser.parse_args()
    need(len(set(a.scans)) == len(a.scans), 'duplicate scan')
    src, out = roots()
    cv2.setNumThreads(1)
    for n in a.scans:
        depth = prepare(src, out, n, a.mode == 'prepare', a.mode == 'audit')
        if a.mode == 'check-depth':
            for i in range(3):
                path = safe(depth, depth/f'{i:04d}_pred.npy')
                z = np.load(path, allow_pickle=False)
                need(z.shape == (600, 800) and z.dtype == np.float32 and np.isfinite(z).all()
                     and 0 <= z.min() < z.max() <= 1 and z.std() > .001, path)
                print('DEPTH_FORMAT_OK', n, i, digest(path.read_bytes()), flush=True)
    print('FATES184B', a.mode, a.scans, 'verify Marigold provenance before training', flush=True)


if __name__ == '__main__':
    main()
