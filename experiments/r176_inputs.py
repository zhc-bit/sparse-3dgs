"""R176 native DTU input adapter. The 45 unmodified photos are the only RGB input.

Export V and J. Run prepare --packages "$V" with only raw03-1.zip and
raw03-2.zip, or prepare after r177_fetch.unpack. Then run verify. Keep the
pinned inventory at $J/mirror-inventory.json. For the cold / resident benchmark
call read(C, scan) once inside each timed pass after C = r173_port.runtime(j)[0].
No tensor, camera or image is reused across read() calls.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
import cv2
import numpy as np

if __package__:
    from . import r177_views as V
else:
    import r177_views as V

PIN = 'a76ea725c5ff73d60bd636debb40645fbce292408a6b7f75e2b2edebdcdcf4fa'
CATALOG = '7bd6ed555f496cf874e530e3168d2ae6476ca1967ab23c71bde8dc6a0e0d4b39'
PARTS = {'raw03-1.zip': 'ecd033dcc4d4a340fe72a64df41135dd4e0b9aacbdc1cc824855759d0123cb59',
         'raw03-2.zip': '2774fa1b7574cd1f8fd739d9a643a997b5f7aafc0b1b4ee840e5ee618aa9ba1c'}
PROTOCOL = 'R176-Native-1600x1200-v1'
THIS = Path(__file__).absolute()
need, checked, sha = V.need, V.check_path, V.digest


def roots():
    v = checked(Path(os.environ['V']))
    j = checked(Path(os.environ['J']), v)
    need(v.name == 'VRLab' and v.is_dir() and j.parent == v and j.is_dir() and __debug__, 'workspace')
    if os.name == 'nt':
        need(v.drive.upper() == 'D:', 'D drive required')
    for p in (THIS, Path(V.__file__).absolute(), j/'logs'):
        checked(p, j)
    need(sha(Path(V.__file__)) == PIN and V.TRIO == (22, 25, 28), 'protocol implementation')
    return v, j


def catalog(j):
    f = checked(j/'mirror-inventory.json', j)
    need(sha(f) == CATALOG, 'changed source inventory')
    m = json.loads(f.read_bytes())
    need(V.signature(m) == V.CATALOG and m['revision'] == V.REV and
         tuple(m['excluded']) == V.TEST and not set(V.TRIO).intersection(V.TEST), 'source selection')
    return m['scans']


def images(j, n, bank):
    need(type(n) is int and n in V.SCANS, 'scan')
    for i in V.TRIO:
        key = f'scan{n}/image/{i:06d}.png'
        yield i, key, checked(j/'pile/native'/key, j), bank[str(n)]['images'][str(i)]


def unpack(j, bank, packages):
    expected = {key: (dst, info) for n in V.SCANS for _, key, dst, info in images(j, n, bank)}
    need(len(expected) == 45, 'triplet set')
    seen = set()
    for part, digest in PARTS.items():
        path = checked(packages/part, packages)
        need(path.stat().st_size < 85000000 and sha(path) == digest, f'package {part}')
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                name = member.filename
                need(name in expected and name not in seen, 'unexpected member')
                dst, info = expected[name]
                need(member.compress_type == zipfile.ZIP_STORED and member.file_size == info['size'], name)
                data = z.read(member)
                need(hashlib.sha256(data).hexdigest() == info['sha256'], name)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
                        tmp = Path(f.name)
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                    try:
                        os.link(tmp, dst)
                    finally:
                        tmp.unlink()
                need(sha(dst) == info['sha256'], f'different existing raw file {name}')
                seen.add(name)
        print('RAW', part, digest, len(seen), flush=True)
    need(seen == set(expected), 'incomplete release')


def manifest(j, n, bank):
    """Replicate e1.prepare._calibration and r42_camera.input42('Native').
    Scale after matrix multiplication to preserve the historical rounding.
    The loader's 'rectified' means the PNG itself is a calibrated pinhole.
    'matched' would invoke the older 1552 x 1164 resampling path instead.
    """
    need(type(n) is int and n in V.SCANS, 'invalid scan')
    src = checked(j/f'data/small_overlap/scan{n}/cameras.npz', j)
    rec = bank[str(n)]
    need(rec['mirror_camera_match'] is True and sha(src) == rec['camera_sha256'], 'camera archive')
    photos = []
    with np.load(src, allow_pickle=False) as cameras:
        for i, _, f, info in images(j, n, bank):
            p = cameras[f'world_mat_{i}'][:3].astype(np.float64)
            need(np.isfinite(p).all() and np.linalg.det(p[:, :3]) > 0, 'invalid projection')
            k, r, origin = cv2.decomposeProjectionMatrix(p)[:3]
            need(abs(origin[3, 0]) > 1.e-12 and abs(k[2, 2]) > 1.e-12, 'singular camera')
            k /= k[2, 2]
            e = np.eye(4)
            e[:3, :3] = r
            e[:3, 3] = -r @ (origin[:3, 0] / origin[3, 0])
            e[:3, 3] *= .001
            need(abs(k[0, 1]) < .01 and abs(k[1, 0]) < 1.e-6 and
                 np.allclose(r @ r.T, np.eye(3), atol=1.e-6) and abs(np.linalg.det(r)-1) < 1.e-6 and
                 min(k[0, 0], k[1, 1]) > 0 and 0 < k[0, 2] < 1600 and 0 < k[1, 2] < 1200, 'pinhole')
            k[0, 1] = k[1, 0] = 0.
            photos.append(dict(K=k.tolist(), w2c=e.tolist(), file=str(f), sha256=info['sha256']))
    return dict(name=f'scan{n}', units='m', aperture='rectified', photos=photos)


def pixels(rgb):
    need(rgb.dtype == np.uint8 and rgb.shape == (1200, 1600, 3), 'native image')
    return hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()


def proof(m, n, bank, f, decoded):
    return dict(scan=n, manifest=sha(f), camera=bank[str(n)]['camera_sha256'], views=list(V.TRIO),
                rgb=[p['sha256'] for p in m['photos']], pixels=decoded, native=[1600, 1200],
                protocol=PROTOCOL, source=V.REV, inventory=CATALOG, script=sha(THIS), graph=PIN)


def emit(path, record, write):
    if write:
        V.record(path, record)
    need(json.loads(path.read_bytes()) == record, f'invalid record {path}')


def process(j, bank, write):
    folder = checked(j/'pile/inputs176', j)
    if write:
        folder.mkdir(parents=True, exist_ok=True)
    proofs = {}
    for n in V.SCANS:
        m = manifest(j, n, bank)
        decoded = []
        for i, _, f, info in images(j, n, bank):
            need(f.stat().st_size == info['size'] and sha(f) == info['sha256'], f'wrong RGB {n}/{i}')
            bgr = cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            need(bgr is not None and bgr.shape == (1200, 1600, 3), 'RGB only')
            decoded.append(pixels(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        dest = checked(folder/f'scan{n}.json', folder)
        checks = checked(folder/f'scan{n}.checks.json', folder)
        emit(dest, m, write)
        emit(checks, proof(m, n, bank, dest, decoded), write)
        proofs[str(n)] = sha(checks)
        print('NATIVE', n, sha(dest), sha(checks), flush=True)
    seal = checked(folder/'sealed.json', folder)
    emit(seal, dict(protocol=PROTOCOL, script=sha(THIS), inventory=CATALOG, scans=proofs), write)
    print('VERIFIED', len(proofs), seal, sha(seal), flush=True)
    return sha(seal)


def read(C, n):
    """As in r173_port.predict, return (name, trip, meta) from k.read_inputs.
    Every invocation derives K and E afresh and checks the original file digests
    through k.read_inputs, plus the decoded RGB, order and sealed manifest here.
    """
    _, j = roots()
    need(C.J == j and tuple(C.SCANS) == V.SCANS, 'engine scan set')
    bank = catalog(j)
    m = manifest(j, n, bank)
    folder = checked(j/'pile/inputs176', j)
    path = checked(folder/f'scan{n}.json', folder)
    checks = checked(folder/f'scan{n}.checks.json', folder)
    seal = json.loads(checked(folder/'sealed.json', folder).read_bytes())
    need(seal['protocol'] == PROTOCOL and seal['script'] == sha(THIS) and seal['inventory'] == CATALOG and
         set(seal['scans']) == set(map(str, V.SCANS)) and seal['scans'][str(n)] == sha(checks), 'seal')
    emit(path, m, False)
    name, trip, meta = C.k.read_inputs(path)
    K, E, X, hs = trip
    receipt = proof(m, n, bank, path, [pixels(x) for x in X])
    emit(checks, receipt, False)
    need(name == m['name'] and len(X) == 3 and
         meta == dict(aperture='rectified', rgb=receipt['rgb'], manifest=receipt['manifest']) and
         hs == receipt['rgb'] and np.array_equal(K, [x['K'] for x in m['photos']]) and
         np.array_equal(E, [x['w2c'] for x in m['photos']]), 'native input drift')
    return name, trip, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'verify'])
    p.add_argument('--packages', type=Path, help='optional folder below V containing both raw03 ZIPs')
    a = p.parse_args()
    v, j = roots()
    stamp = time.time_ns()
    log = checked(j/'logs'/f'inputs176-{stamp}.json', j)
    entry = dict(start_ns=stamp, pid=os.getpid(), script=sha(THIS), mode=a.mode, output=str(j/'pile/inputs176'),
                 packages=str(a.packages) if a.packages else None, opencv=cv2.__version__, numpy=np.__version__)
    V.record(log.with_suffix('.start.json'), entry)
    try:
        cv2.setNumThreads(1)
        bank = catalog(j)
        if a.packages is not None:
            need(a.mode == 'prepare' and (checked(a.packages) == v or v in a.packages.parents), 'transport path')
            unpack(j, bank, a.packages)
        entry.update(seal=process(j, bank, a.mode == 'prepare'), result='complete')
    except BaseException as ex:
        entry.update(result='failed', error=repr(ex))
        raise
    finally:
        V.record(log, dict(entry, end_ns=time.time_ns()))


if __name__ == '__main__':
    main()
