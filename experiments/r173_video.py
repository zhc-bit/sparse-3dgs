"""Post-seal local-arc display for PileCenter. Render only verified same-run assets.
Run preview first, inspect review/contact.png, then render with the same arguments.
Use an independent directory for every camera or model change. All coordinates are
OpenCV integer-centred pixel coordinates. Distances on disk and in memory are metres.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
import traceback

import cv2
import numpy as np

if __package__:
    from . import r173_video_codec as codec
else:
    import r173_video_codec as codec
need, sha, save, read, sig = codec.need, codec.sha, codec.save, codec.read, codec.sig
W, H = 1600, 1200
VIEWS = (22, 25, 28)
HELD = (23, 11)
# Pixel centres on the resampled 1600 by 1200 source, not on the compact grid.
SUGGESTED24 = ((949, 472, 1.60), (820, 630, 1.80), (1120, 389, 1.95))


def checked(base, f):
    f = Path(f)
    need(f.is_absolute() and base in f.parents and f.resolve() == f, f'unsafe path {f}')
    return f


def here():
    v = Path(os.environ['V'])
    j = checked(v, Path(os.environ['J']))
    need(v.name == 'VRLab' and v.resolve(strict=True) == v and j.is_dir(), 'workspace')
    for key in ('TMPDIR', 'HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TORCH_EXTENSIONS_DIR'):
        checked(j, os.environ[key])
    checked(j, Path(__file__).absolute())
    return j


def pixels(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flag)


def image(path, x):
    # RGB or single-channel data; save exact alpha planes in 16-bit PNG.
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = x[:, :, ::-1] if x.ndim == 3 else x
    ok, b = cv2.imencode('.png', raw, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    need(ok, str(path))
    partial = path.with_suffix('.partial')
    partial.write_bytes(b.tobytes())
    need(np.array_equal(cv2.imdecode(b, cv2.IMREAD_UNCHANGED), raw), 'PNG changed pixels')
    os.replace(partial, path)
    return sha(path)


def camera_bank(path):
    """Original held-camera aperture from world_mat, as in e1.prepare._calibration."""
    result = {}
    with np.load(path, allow_pickle=False) as f:
        for n in VIEWS + HELD:
            p = f[f'world_mat_{n}'][:3].astype(np.float64)
            need(np.linalg.det(p[:, :3]) > 0 and np.isfinite(p).all(), n)
            k, r, c = cv2.decomposeProjectionMatrix(p)[:3]
            k /= k[2, 2]
            need(abs(k[0, 1]) < .01 and abs(np.linalg.det(r)-1) < 1.e-5, 'camera calibration')
            k[0, 1] = k[1, 0] = 0.
            e = np.eye(4)
            e[:3, :3] = r
            e[:3, 3] = -r @ (c[:3, 0] / c[3, 0]) * .001
            result[n] = (k, e)
    return result


def centered_intrinsics(release):
    """Independent calibration from the checked author camera-index pair."""
    data = (release / 'sparse/0/cameras.bin').read_bytes()
    need(len(data) == 176 and struct.unpack_from('<Q', data)[0] == 3, 'camera count')
    lenses = {}
    for i in range(3):
        idx, mode, w, h, fx, fy, cx, cy = struct.unpack_from('<iiQQ4d', data, 8+i*56)
        need((mode, w, h, cx, cy) == (1, 1554, 1162, 777., 581.), 'camera model')
        lenses[idx] = np.array([[fx*W/w, 0., (cx*W/w)-.5], [0., fy*H/h, (cy*H/h)-.5], [0., 0., 1.]])
    f = (release / 'sparse/0/images.bin').read_bytes()
    need(struct.unpack_from('<Q', f)[0] == 3, 'poses')
    pos, result = 8, {}
    for _ in range(3):
        ci = struct.unpack_from('<i7di', f, pos)[-1]
        end = f.index(b'\x00', pos+64)
        name = f[pos+64:end].decode()
        n = int(Path(name).stem)
        need(name == f'{n:04d}.png' and n in VIEWS, name)
        result[n] = lenses[ci]
        pos = end+9+24*struct.unpack_from('<Q', f, end+1)[0]
    need(len(result) == 3 and pos == len(f), 'unmatched poses')
    return result


def sources(j, scan, inputs, release):
    manifest = checked(j, inputs / f'scan{scan}.json')
    checks = checked(j, inputs / f'scan{scan}.checks.json')
    ck, obs = read(checks), read(manifest)
    need(ck['manifest'] == sha(manifest) and ck['scan'] == scan and
         [q['camera'] for q in ck['views']] == list(VIEWS), 'view identity')
    need(obs['name'] == f'scan{scan}' and obs['units'] == 'm' and obs['aperture'] == 'rectified'
         and len(obs['photos']) == 3, 'source protocol')
    cams = camera_bank(release/'cameras.npz')
    lenses = centered_intrinsics(release)
    photos, hs, bank = [], [], {}
    for n, z, q in zip(VIEWS, obs['photos'], ck['views']):
        p = checked(j, Path(z['file']))
        src = release / f'images/{n:04d}.png'
        need(q['same_pixels'] and not q['alpha_used'] and q['crop'] == [46, 38, 1554, 1162]
             and q['ray_error'] < 1.e-12 and q['hash'] == sha(src), 'aperture audit')
        raw = pixels(src)
        need(raw.shape == (1162, 1554, 3), 'source dimensions')
        need(sha(p) == z['sha256'] and np.array_equal(pixels(p, cv2.IMREAD_UNCHANGED),
             cv2.resize(raw, (W, H), interpolation=cv2.INTER_LINEAR)), f'RGB mismatch {n}')
        k, e = np.array(z['K']), np.array(z['w2c'])
        np.testing.assert_allclose(k, lenses[n], atol=1.e-8, rtol=0)
        np.testing.assert_allclose(e, cams[n][1], atol=1.e-5, rtol=0)
        bank[n] = (k, e)
        hs.append(z['sha256'])
        photos.append(raw[:, :, ::-1].copy())
    need(hs == ck['images'], 'resampled identity')
    for n in HELD:
        bank[n] = cams[n]
    return bank, photos, dict(manifest=sha(manifest), rgb=hs, aperture='rectified'), sha(checks)


def inventory(j, args):
    import r173_queue
    n = args.scan
    release = checked(j, j / 'data/small_overlap' / f'scan{n}')
    identity = r173_queue.verify_data(release, n)
    bank, photos, meta, check = sources(j, n, args.inputs, release)
    d = checked(j, args.field)
    verified = checked(j, d / 'verified.json')
    proof = read(verified)
    req = proof['request']
    expected = dict(scan=n, tag='Pile', seed=601, shape=[3, 504, 672], fraction=.70,
                    fit=[180, 48, 24], widths=[7, 5], aperture=meta)
    for key, value in expected.items():
        need(req[key] == value, ('PileCenter identity', key))
    files = proof['files']
    need({'field.json', 'angles.bin', 'geometry.npz', 'surface.ply', 'median.npz',
          'optics168.json'} <= set(files), 'missing same-run products')
    for name, h in files.items():
        need(sha(checked(d, d / name)) == h, f'asset changed {name}')
    field = read(d/'field.json')
    need(read(d/'optics168.json')['label'] == 'Pile' and field['degree'] == 3 and
         field['count'] == 1016064 and field['format'] == 'K-native-SH3/3-views/centered-differences/v1',
         'not compact Pile SH3')
    need(field['files'] == {k: files[k] for k in ('angles.bin', 'geometry.npz')} and
         files['field.json'] == proof['field']['sha'] and files['surface.ply'] == proof['mesh']['sha'],
         'mesh/field mismatch')
    with np.load(d/'median.npz', allow_pickle=False) as f:
        z = dict(f)
    need(z['z'].shape == (3, 504, 672) and np.isfinite(z['z']).all(), 'median depth')
    a = np.array([[.42, 0, -.29], [0, .42, -.29], [0, 0, 1.]])
    for i, v in enumerate(VIEWS):
        k, e = bank[v]
        np.testing.assert_allclose(z['K'][i], a@k, rtol=0, atol=.0006)
        np.testing.assert_allclose(z['E'][i], e, rtol=0, atol=1.e-6)
    info = dict(scan=n, verified=sha(verified), source=identity, checks=check, files=files,
                field=str(d), inputs=str(args.inputs), camera_source=sha(release/'cameras.npz'),
                render=sha(Path(__file__)), codec=sha(Path(codec.__file__)), queue=sha(r173_queue.__file__),
                av=codec.av.__version__, cv2=cv2.__version__, numpy=np.__version__,
                encoder=codec.PARAMS, sizes=codec.SIZES, fps=codec.FPS, count=codec.COUNT,
                unit='m', scope='new local rendering, no historical performance attributed')
    return info, bank, photos, z


def unit(x):
    r = np.linalg.norm(x)
    need(r > 1.e-8, 'degenerate vector')
    return x / r


def centre(e):
    return -e[:3, :3].T @ e[:3, 3]


def unproject(k, e, uv, z):
    uv = np.atleast_2d(uv)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T
    return (rays * np.asarray(z).reshape(-1, 1) - e[:3, 3]) @ e[:3, :3]


def project(k, e, pts):
    xyz = np.atleast_2d(pts) @ e[:3, :3].T + e[:3, 3]
    p = xyz @ k.T
    return p[:, :2] / np.maximum(p[:, 2:3], 1.e-9), xyz[:, 2]


def visibility(k, e, pts, depth):
    uv, z = project(k, e, pts)
    x, y = np.rint(uv).astype('i8').T
    good = (x >= 0) & (y >= 0) & (x < depth.shape[1]) & (y < depth.shape[0]) & (z > 0)
    ok = np.zeros_like(good)
    ok[good] = np.abs(z[good]-depth[y[good], x[good]]) <= .002
    return dict(in_frame=float(good.mean()), visible_2mm=float(ok.mean()), centre=bool(ok[0]),
                pixel=uv[0].tolist(), centre_depth_m=float(z[0]))


def trajectory(bank, view, target, angle, zoom):
    need(4 <= angle <= 8 and 1 <= zoom <= 4, 'angle/zoom outside local display range')
    k0, e0 = bank[view]
    c0 = centre(e0)
    up = unit(-sum(bank[i][1][1, :3] for i in VIEWS))
    r = c0 - target
    k = k0.copy()
    k[0, 0] *= zoom
    k[1, 1] *= zoom
    k[0, 2], k[1, 2] = (W-1)/2, (H-1)/2
    out = []
    for i in range(codec.COUNT+1):
        deg = angle*math.sin(2*math.pi*i/codec.COUNT)
        t = math.radians(deg)
        c = target + math.cos(t)*r + math.sin(t)*np.cross(up, r) + (1-math.cos(t))*np.dot(up, r)*up
        fwd = unit(target-c)
        right = unit(np.cross(fwd, up))
        down = unit(np.cross(fwd, right))
        e = np.eye(4)
        e[:3, :3] = np.stack([right, down, fwd])
        e[:3, 3] = -e[:3, :3] @ c
        uv, z = project(k, e, target)
        need(abs(np.linalg.det(e[:3, :3])-1) < 1.e-9 and abs(z[0]-np.linalg.norm(r)) < 1.e-9,
             'non-rigid camera')
        need(np.max(abs(uv[0]-k[:2, 2])) < 1.e-7, 'target drift')
        out.append(dict(frame=i, time=[i, codec.FPS], degrees=deg, K=k.tolist(), E=e.tolist(),
                        C=c.tolist(), size=[W, H]))
    np.testing.assert_allclose(out[0]['E'], out[-1]['E'], atol=1.e-12, rtol=0)
    return dict(axis=up.tolist(), pivot_m=target.tolist(), radius_m=float(np.linalg.norm(r)),
                camera=view, zoom=zoom, angle=angle, frames=out[:-1], closure_test=out[-1])


# Exact r171_observe mesh171 rasterizer. Reuse r33_order.Device; do not import
# r171_observe's old job launcher or any of its paths.
KERNEL = r"""
extern "C" __global__ void mesh171(const float *px,const int *faces,float *result,int *owner,int *duplicate,
                   int n,int h,int w,int pass){
    int face=blockIdx.x*blockDim.x+threadIdx.x;
    if(face>=n)return;
    const float* p=px+3*faces[3*face];
    const float* q=px+3*faces[3*face+1];
    const float* r=px+3*faces[3*face+2];
    if(p[2]<=.01f||q[2]<=.01f||r[2]<=.01f)return;
    int x0=max(0,(int)ceilf(fminf(p[0],fminf(q[0],r[0]))));
    int x1=min(w-1,(int)floorf(fmaxf(p[0],fmaxf(q[0],r[0]))));
    int y0=max(0,(int)ceilf(fminf(p[1],fminf(q[1],r[1]))));
    int y1=min(h-1,(int)floorf(fmaxf(p[1],fmaxf(q[1],r[1]))));
    if(x1<x0||y1<y0)return;
    float u=q[0]-p[0],v=q[1]-p[1],a=r[0]-p[0],b=r[1]-p[1],area=u*b-a*v;
    if(fabsf(area)<1.e-10f)return;
    for(int j=y0;j<=y1;j++){
        for(int i=x0;i<=x1;i++){
            float x=(float)i-p[0],y=(float)j-p[1];
            float l=(x*b-y*a)/area,m=(u*y-v*x)/area,d=1.f-l-m;
            if(l< -1.e-6f||m< -1.e-6f||d< -1.e-6f)continue;
            float z=1.f/(d/p[2]+l/q[2]+m/r[2]);
            int k=j*w+i;
            if(pass==0)atomicMin((unsigned int*)(result+k),__float_as_uint(z));
            else{
               float delta=z-result[k];
               if(delta==0.f)atomicMin(owner+k,face);
               else if(delta>.00020f&&delta<=.002f)atomicExch(duplicate+k,1);
            }
        }
    }
}
"""


class Renderer:
    def __init__(self, j, d, info, median):
        import torch
        import open3d as o3d
        from experiments import r46_rowengine as row, r33_order, r7_mesh, r32_fit
        from diff_surfel_rasterization import _C
        self.torch = torch
        self.row = row
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.obj = row.fetched(d, info['files']['field.json'])
        with tempfile.TemporaryDirectory(dir=checked(j, j/'tmp'), prefix='mesh173-') as tmp:
            self.engine = r33_order.Device(Path(tmp), KERNEL, ('mesh171',))
        src = o3d.io.read_triangle_mesh(str(d/'surface.ply'))
        xyz, tri = np.asarray(src.vertices), np.asarray(src.triangles)
        # Regenerate connectivity and world positions in memory as an independent
        # provenance check. The renderer still consumes the original scored PLY.
        x, f = r7_mesh.merge(r32_fit.grid(median, median['z']))
        need(np.array_equal(f, tri) and np.array_equal(x, xyz), 'PLY differs from native median triangulation')
        self.X = self.T(xyz)
        self.F = self.T(tri, torch.int32)
        self.verify_kernel()
        self.build = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                          capability=list(torch.cuda.get_device_capability()), gpu=torch.cuda.get_device_name(),
                          ptx=self.engine.sha, rasterizer=sha(_C.__file__), open3d=o3d.__version__,
                          sources={m.__name__: sha(m.__file__) for m in
                                   (row, row.U, row.sh, r33_order, r7_mesh, r32_fit)},
                          compact=sha(row.U.place()[0]/'kernel.so'), triangles=len(f), vertices=len(x))

    def T(self, x, dtype=None):
        return self.torch.as_tensor(x, dtype=dtype or self.torch.float32, device='cuda').contiguous()

    def raster(self, p, f, h, w):
        t = self.torch
        z = t.full((h, w), float('inf'), device='cuda')
        owner = t.full((h, w), 2147483647, device='cuda', dtype=t.int32)
        other = t.zeros_like(owner)
        for i in range(2):
            self.engine('mesh171', len(f), p.contiguous(), f, z, owner, other, len(f), h, w, i)
        need(t.equal(t.isfinite(z), owner < len(f)) and bool((z > 0).all()), 'z-buffer mismatch')
        return z, owner, other

    def verify_kernel(self):
        t = self.torch
        v = self.T([[0., 0., 1.], [8., 0., 2.], [0., 8., 1.]])
        f = self.T([[0, 1, 2], [3, 5, 4]], t.int32)
        z, owner, double = self.raster(t.cat([v, v*self.T([[1., 1., 1.001]])]), f, 10, 10)
        need(int(t.isfinite(z).sum()) == 45 and int(owner[2, 2]) == 0 and int(double[2, 2]) == 1
             and abs(float(z[2, 2])-1/.875) < 1.e-6, 'perspective interpolation or overlap failed')

    def clay(self, k, e, scale=3):
        # r172_gallery.draw: the surface is immutable, double-sided, 3x3 subsampling.
        t = self.torch
        v = self.T(e)
        h = self.X @ v[:3, :3].T + v[:3, 3]
        p = h @ self.T(k).T
        p[:, :2] = scale*(p[:, :2]/p[:, 2:].clamp_min(.001)+.5)-.5
        z, owner, _ = self.raster(p, self.F, H*scale, W*scale)
        good = owner < len(self.F)
        tri = self.F.long()
        a, b, c = (h[tri[:, i]] for i in range(3))
        norm = t.nn.functional.normalize
        n = norm(t.cross(b-a, c-a, dim=1), dim=1)
        n = t.where((n*a).sum(1, keepdim=True) > 0, -n, n)
        key = norm(self.T([-.46, -.61, -.79]), dim=0)
        fill = norm(self.T([.85, .35, -.45]), dim=0)
        light = .18+.63*(n@key).clamp_min(0)+.12*(n@fill).clamp_min(0)+.07*(1+n[:, 2]).square()
        gray = t.full_like(z, 250.)
        gray[good] = 235.*light.clamp(0, 1)[owner[good].long()]
        result = gray.view(H, scale, W, scale).mean((1, 3)).round().byte()
        depth = z[scale//2::scale, scale//2::scale].contiguous().cpu().numpy()
        return np.repeat(result.cpu().numpy()[:, :, None], 3, 2), depth, float(good.float().mean())

    def frame(self, k, e):
        # One pose is shared by both branches. Recompute compressed SH3 directions,
        # footprint-dependent opacity and visibility for this exact camera.
        ray = self.row.rays(self.obj, k, e, H, W)
        for value in ray.values():
            need(bool(self.torch.isfinite(value).all()), 'nonfinite field readout')
        rgb = (ray['rgb'].clamp(0, 1)*255+.5).byte().cpu().numpy()
        z, alpha = (ray[name].cpu().numpy() for name in ('z', 'alpha'))
        clay, depth, cover = self.clay(k, e)
        valid = (z > .01) & np.isfinite(depth)
        need(valid.any() and z.shape == alpha.shape == depth.shape == (H, W), 'empty projection')
        diff = np.abs(z[valid] - depth[valid])*1000.
        row = dict(alpha=float(alpha.mean()), alpha_ge_half=float((alpha >= .5).mean()),
                   valid_depth=float((z > .01).mean()), mesh_coverage=cover,
                   common=float(valid.mean()), discrepancy_mm=np.percentile(diff, [50, 90, 99]).tolist())
        return rgb, clay, row, alpha, depth

    def replay(self, median):
        rows = []
        for i in range(3):
            z = self.row.rays(self.obj, median['K'][i], median['E'][i], 504, 672)['z'].cpu().numpy()
            d = np.abs(z - median['z'][i])
            rows.append(dict(camera=VIEWS[i], exact=bool(np.array_equal(z, median['z'][i])),
                             pixels_changed=int((d != 0).sum()), max_mm=float(d.max()*1000),
                             p99_mm=float(np.percentile(d, 99)*1000)))
        return rows


def patches(bank, images, depths, args):
    """Select the actual ray/triangle intersection. Keep a fixed grid of tracked points."""
    x, y = args.pixel
    v = args.view
    k, e = bank[v]
    z = depths[v]
    need(0 <= x < W and 0 <= y < H and np.isfinite(z[y, x]), 'pick a pixel on a visible triangle')
    radius = int(320 / args.zoom)
    gy, gx = np.mgrid[-radius:radius+1:24, -radius:radius+1:24]
    gy, gx = gy.ravel()+y, gx.ravel()+x
    inside = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
    gx, gy = gx[inside], gy[inside]
    ok = np.isfinite(z[gy, gx])
    uv = np.vstack(([x, y], np.column_stack([gx[ok], gy[ok]])))
    pts = unproject(k, e, uv, z[uv[:, 1], uv[:, 0]])
    views = {str(i): visibility(*bank[i], pts, depths[i]) for i in VIEWS}
    need(views[str(v)]['centre'] and len(pts) > 10, 'insufficient anchor samples')
    overlays = []
    for n, img in zip(VIEWS, images):
        p, _ = project(*bank[n], pts)
        canvas = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        for u, w in p[1:]:
            if 0 <= u < W and 0 <= w < H:
                cv2.circle(canvas, (int(round(u)), int(round(w))), 3, (60, 220, 246), -1)
        if 0 <= p[0, 0] < W and 0 <= p[0, 1] < H:
            cv2.drawMarker(canvas, tuple(np.rint(p[0]).astype('i4')), (255, 205, 60), cv2.MARKER_CROSS, 41, 4)
        overlays.append(cv2.resize(canvas, (480, 360), interpolation=cv2.INTER_AREA))
    image(args.out/'review'/'selection.png', np.hstack(overlays))
    return dict(view=v, pixel=[x, y], half_width_px=radius, scan=args.scan,
                tracked_m=pts.tolist(), source_visibility=views,
                visible_in=sum(int(q['centre']) for q in views.values())), pts


def preview(renderer, median, bank, photos, args, token):
    out = args.out
    dest = out / 'review'
    calibration, depths = {}, {}
    rows = renderer.replay(median)
    save(dest / 'median_replay.json', rows)
    need(all(r['exact'] for r in rows), 'median replay drift; inspect build fingerprints before publication')
    for v in (25, 23, 11, 22, 28):
        k, e = bank[v]
        rgb, clay, stat, _, depth = renderer.frame(k, e)
        if v in VIEWS:
            depths[v] = depth
            ref = cv2.resize(photos[VIEWS.index(v)], (W, H), interpolation=cv2.INTER_LINEAR)
            stat['source_rgb_mae_255'] = float(np.abs(ref.astype('f4')-rgb).mean())
        stat.update(K=k.tolist(), E=e.tolist(), kind='source centered' if v in VIEWS else 'held projection only',
                    full_pair=image(dest / f'view{v}.png', np.hstack([rgb, clay])))
        calibration[str(v)] = stat
        print('ALIGN', v, stat['mesh_coverage'], stat['discrepancy_mm'], flush=True)
    save(dest/'projection.json', calibration)
    # Official source RGB only, no alpha compositing or reconstructed photo replacement.
    image(dest/'inputs.png', np.hstack(photos))
    roi, pts = patches(bank, photos, depths, args)
    save(out/'cameras'/'roi.json', roi)
    curve = trajectory(bank, args.view, pts[0], args.angle, args.zoom)
    save(out/'cameras'/'local.json', curve)
    rows, contact = [], []
    for i in codec.KEYS:
        r = curve['frames'][i]
        k, e = np.array(r['K']), np.array(r['E'])
        rgb, clay, row, alpha, depth = renderer.frame(k, e)
        row.update(camera=sig(r), frame=i, track=visibility(k, e, pts, depth))
        row['alpha_png'] = image(dest / f'alpha_{i:03d}.png', (alpha.clip(0, 1)*65535+.5).astype('u2'))
        row['pair_png'] = image(dest / f'pair_{i:03d}.png', codec.pair(rgb, clay))
        rows.append(row)
        small = cv2.resize(np.hstack([rgb, clay]), (640, 240), interpolation=cv2.INTER_AREA)
        label = np.full((26, 640, 3), (27, 35, 46), dtype='u1')
        cv2.putText(label, f"{i:03d}    {r['degrees']:+.1f} deg    RGB / Mesh    "
                    f"coverage {100*row['valid_depth']:.1f}% / {100*row['mesh_coverage']:.1f}%",
                    (10, 18), cv2.FONT_HERSHEY_SIMPLEX, .47, (240, 244, 249), 1, cv2.LINE_AA)
        contact.append(np.vstack([label, small]))
    sheet = np.vstack([np.hstack(contact[i:i+3]) for i in range(0, 9, 3)])
    pin = image(dest/'contact.png', sheet)
    save(dest/'preview.json', dict(token=token, frames=rows, contact=pin, curve=sig(curve), roi=sig(roi),
                                   calibration=sig(calibration), replay=sig(read(dest/'median_replay.json'))))
    print('PREVIEW', dest, pin, 'source views at pivot', roi['visible_in'], flush=True)


def check_preview(out, token, bank, args):
    review = out/'review'
    p = read(review/'preview.json')
    need(p['token'] == token and p['contact'] == sha(review/'contact.png'), 'preview identity')
    roi = read(out/'cameras'/'roi.json')
    curve = read(out/'cameras'/'local.json')
    need(p['roi'] == sig(roi) and p['curve'] == sig(curve) and roi['pixel'] == list(args.pixel), 'changed ROI')
    pts = np.array(roi['tracked_m'])
    expected = trajectory(bank, args.view, pts[0], args.angle, args.zoom)
    need(sig(expected) == p['curve'], 'trajectory changed')
    need(p['calibration'] == sig(read(review/'projection.json')) and
         p['replay'] == sig(read(review/'median_replay.json')), 'replay checks changed')
    for row in p['frames']:
        i = row['frame']
        need(row['camera'] == sig(curve['frames'][i]) and
             row['alpha_png'] == sha(review/f'alpha_{i:03d}.png') and
             row['pair_png'] == sha(review/f'pair_{i:03d}.png'), 'preview frame identity')
    return curve['frames'], pts, p


def run(j, a):
    out = a.out
    info, bank, photos, median = inventory(j, a)
    info.update(pixel=list(a.pixel), angle=a.angle, zoom=a.zoom, camera=a.view)
    if a.mode == 'verify':
        need(sig(read(out/'manifest/inventory.json')) == sig(info), 'inventory changed')
    else:
        save(out / 'manifest' / 'inventory.json', info)
    if a.mode == 'inventory':
        print('INVENTORY', sig(info), flush=True)
        return
    if a.mode == 'verify':
        build = read(out/'manifest/build.json')
        renderer = None
    else:
        renderer = Renderer(j, a.field, info, median)
        build = renderer.build
        save(out/'manifest/build.json', build)
    token = sig(dict(info=info, build=build))
    if a.mode == 'preview':
        preview(renderer, median, bank, photos, a, token)
        return
    cams, pts, p = check_preview(out, token, bank, a)
    decision = out/'review'/'selection.json'
    if a.mode == 'render' and a.reason:
        save(decision, dict(reason=a.reason, preview=sig(p), trajectory=p['curve']))
    selected = read(decision)
    need(selected['reason'].strip() and selected['preview'] == sig(p) and
         selected['trajectory'] == p['curve'], 'selection missing or stale')
    task = sig(dict(inputs=token, selected=selected, cameras=sig(cams)))
    original = {row['frame']: row for row in p['frames']}

    def emit(cam):
        i = cam['frame']
        k, e = np.array(cam['K']), np.array(cam['E'])
        rgb, mesh, row, alpha, depth = renderer.frame(k, e)
        row.update(frame=i, time=cam['time'], camera=sig(cam), track=visibility(k, e, pts, depth))
        if i in original:
            # Full resolution key-frames are the actual renderer result passed to
            # the encoder. Keep preview and final hashes independently.
            refs = {}
            for name, plane in [('rgb', rgb), ('mesh', mesh),
                                 ('alpha_final', (alpha.clip(0, 1)*65535+.5).astype('u2'))]:
                filename = f'{name}_{i:03d}.png'
                refs[filename] = image(out / 'review' / filename, plane)
            row.update(keyframes=refs, same_preview_alpha=refs[f'alpha_final_{i:03d}.png'] == original[i]['alpha_png'])
            ref = pixels(out/'review'/f'pair_{i:03d}.png')[:, :, ::-1]
            row['preview_mae'] = float(np.abs(codec.pair(rgb, mesh).astype('f4')-ref).mean())
            need(row['preview_mae'] < .5, 'preview and final diverged')
        return rgb, mesh, row

    proof = codec.movies(out, task, cams, emit, check_only=(a.mode == 'verify'))
    report = dict(scan=a.scan, tag='PileCenter local display', sources=list(VIEWS), field=info['field'],
                  field_sha256=info['files']['field.json'], mesh_sha256=info['files']['surface.ply'],
                  median_sha256=info['files']['median.npz'], verified_sha256=info['verified'],
                  curve_sha256=sha(out/'cameras/local.json'), pose_list=proof['cameras'],
                  preview_sha256=sha(out/'review/preview.json'), decision=selected,
                  outputs=proof['videos'], decoder_check=sha(out/'deliver/verified.json'),
                  scoring='Display only. Held reprojections are not 25-camera performance metrics.')
    save(out/'deliver/manifest.json', report)
    print(json.dumps(report, sort_keys=True), flush=True)


def main():
    import fcntl
    import subprocess
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument('mode', choices=['inventory', 'preview', 'render', 'verify'])
    par.add_argument('--field', type=Path, required=True)
    par.add_argument('--inputs', type=Path, required=True, help='directory with scanN.json and scanN.checks.json')
    par.add_argument('--out', type=Path, required=True)
    par.add_argument('--scan', type=int, default=24)
    par.add_argument('--pixel', type=int, nargs=2, metavar=('X', 'Y'))
    par.add_argument('--view', type=int, choices=VIEWS, default=25)
    par.add_argument('--zoom', type=float, default=1.60)
    par.add_argument('--angle', type=float, default=6.)
    par.add_argument('--reason', help='selection note after inspection of preview/contact sheet')
    a = par.parse_args()
    if a.pixel is None:
        if a.scan != 24 or a.view != 25:
            par.error('choose --pixel for this scene and camera')
        a.pixel = list(SUGGESTED24[0][:2])
    need(__debug__, 'Python assertions required')
    j = here()
    cv2.setNumThreads(1)
    checked(j, a.inputs)
    checked(j, a.field)
    out = checked(checked(j, j/'out'), a.out)
    for base in (a.field, a.inputs, j/'data'):
        need(out != base and out not in base.parents and base not in out.parents, 'output overlaps inputs')
    if out.exists():
        need(all(not p.is_symlink() for p in out.rglob('*')), 'output links')
    if a.mode != 'verify':
        need(shutil.disk_usage(j).free > (1 << 30), 'less than 1 GiB remaining')
    out.mkdir(parents=True, exist_ok=True)
    log = out/'logs'
    log.mkdir(exist_ok=True)
    stamp = f'{a.mode}-{time.time_ns()}'
    with (log/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(log/f'{stamp}-start.json', dict(start=time.time(), command=sys.argv, pid=os.getpid(),
                                              free=shutil.disk_usage(j).free, output=str(out)))
        gpu = None
        status = dict(rc=1)
        try:
            if a.mode in ('preview', 'render'):
                import torch
                with (log/f'{stamp}-gpu.csv').open('x') as fp:
                    gpu = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,name,memory.used,utilization.gpu,power.draw',
                                            '--format=csv', '-l', '5'], stdout=fp, stderr=subprocess.STDOUT)
                with torch.no_grad():
                    run(j, a)
                status['peak_allocated'] = torch.cuda.max_memory_allocated()
            else:
                run(j, a)
            status['rc'] = 0
        except BaseException:
            status.update(error=traceback.format_exc())
            raise
        finally:
            if gpu is not None:
                gpu.terminate()
                status['gpu_logger_rc'] = gpu.wait()
            save(log/f'{stamp}-end.json', dict(end=time.time(), free=shutil.disk_usage(j).free, **status))


if __name__ == '__main__':
    main()

