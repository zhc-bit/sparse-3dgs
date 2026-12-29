"""Acquire only non-held DTU source PNGs from a pinned dataset mirror, or verify
and package existing originals. Resumable by exact file hash, no model or labels.
Afterwards r177_views.seal must still do its independent validation.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

import cv2
import numpy as np
if __package__:
    from . import r177_views as V
else:
    import r177_views as V

PIN = 'a76ea725c5ff73d60bd636debb40645fbce292408a6b7f75e2b2edebdcdcf4fa'
MIRRORS = tuple('https://hf-mirror.' + suffix + '/datasets/turandai/gaussian-surfels-dtu/resolve/' + V.REV
                for suffix in ('net', 'com'))
MAX_ARCHIVE = 85_000_000
need = V.need


def validate(p, expected):
    need(p.is_file() and p.stat().st_size == expected['size'] and V.digest(p) == expected['sha256'],
         f'wrong image hash {p}')
    x = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    need(x is not None and x.dtype == np.uint8 and x.shape == (1200, 1600, 3), f'not full RGB {p}')


def plan(catalog, cameras, raw):
    need(V.digest(Path(V.__file__)) == PIN, 'graph implementation')
    m, cams = V.common_inputs(catalog, cameras)
    order = V.angular_order(cams)['order']
    need(len(order) == len(set(order)) == 10 and not set(order) & set(V.TEST) and tuple(order[:3]) == V.TRIO,
         'unapproved camera')
    items = V.check_images(m, raw, order)
    need(len(items) == 150, 'selected file count')
    return order, items


def fetch(item, raw, existing):
    start = time.time()
    n, i = item['scan'], item['camera']
    rel, expected = item['path'], item['expected']
    need(rel == f'scan{n}/image/{i:06d}.png' and i not in V.TEST and n in V.SCANS, 'source only')
    dst = V.check_path(raw / rel, raw)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        validate(dst, expected)
        return 'existing', 0, time.time()-start
    tmp = V.check_path(dst.with_suffix('.png.partial'), raw)
    if existing:
        old = V.check_path(existing / f'scan{n}/{i:06d}.png', existing)
        if old.exists():
            validate(old, expected)
            tmp.write_bytes(old.read_bytes())
            validate(tmp, expected)
            os.replace(tmp, dst)
            return 'reused', 0, time.time()-start
    if tmp.is_file() and tmp.stat().st_size == expected['size'] and V.digest(tmp) == expected['sha256']:
        validate(tmp, expected)
        os.replace(tmp, dst)
        return 'resumed', 0, time.time()-start
    cmd = ['curl', '-q', '-4', '-fLsS', '--connect-timeout', '12', '--max-time', '75',
           '--proto', '=https', '--proto-redir', '=https', '--max-redirs', '6',
           '--max-filesize', str(expected['size']), '--output', str(tmp), '--write-out', '%{http_code}']
    for attempt in range(4):
        host = MIRRORS[attempt % 2]
        url = f'{host}/{rel}' + ('?download=true' if attempt < 2 else '')
        p = subprocess.run(cmd+[url], capture_output=True)
        code = p.stdout.decode(errors='ignore')[:3]
        if not p.returncode and code == '200':
            validate(tmp, expected)
            os.replace(tmp, dst)
            return host.split('/')[2], attempt+1, time.time()-start
        print('RETRY', time.time(), rel, host.split('/')[2], attempt+1, p.returncode, code, flush=True)
        if attempt < 3:
            time.sleep(3*(2**attempt))
    raise RuntimeError((rel, 'incomplete', p.returncode, code))


def groups(items):
    # Keep the 3-source subset together, then the two extra views and the last
    # five. Split only at a scene boundary, respecting the upload size limit.
    by_scan = {n: [item for item in items if item['scan'] == n] for n in V.SCANS}
    for lo, hi in ((0, 3), (3, 5), (5, 10)):
        group, part, total = [], 1, 0
        for n in V.SCANS:
            picked = by_scan[n][lo:hi]
            size = sum(x['expected']['size']+512 for x in picked)
            need(size < MAX_ARCHIVE, 'oversized scene')
            if total+size > MAX_ARCHIVE:
                yield f'raw{hi:02d}-{part}.zip', group
                group, part, total = [], part+1, 0
            group.extend(picked)
            total += size
        if group:
            yield f'raw{hi:02d}-{part}.zip', group


def package(items, raw, target):
    target.mkdir(exist_ok=True, parents=True)
    expected = {q['path'] for q in items}
    found, summary = set(), {}
    for name, group in groups(items):
        path = V.check_path(target / name, target)
        tmp = V.check_path(path.with_suffix('.zip.partial'), target)
        if not path.exists():
            with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as z:
                for item in group:
                    rel = item['path']
                    f = V.check_path(raw/rel, raw)
                    validate(f, item['expected'])
                    entry = zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0))
                    entry.create_system = 3
                    entry.external_attr = 0o100644 << 16
                    z.writestr(entry, f.read_bytes())
        src = path if path.exists() else tmp
        need(src.stat().st_size < MAX_ARCHIVE, 'oversize archive')
        with zipfile.ZipFile(src) as z:
            need(z.namelist() == [item['path'] for item in group], 'member identity')
            for item in group:
                rel = item['path']
                need(rel not in found and rel.endswith('.png'), 'extra file')
                data = z.read(rel)
                need(len(data) == item['expected']['size'] and
                     hashlib.sha256(data).hexdigest() == item['expected']['sha256'], 'zip content changed')
                found.add(rel)
        if src == tmp:
            os.replace(tmp, path)
        summary[name] = dict(sha256=V.digest(path), bytes=path.stat().st_size, count=len(group),
                             members=[item['path'] for item in group])
        print('ARCHIVE', name, summary[name]['bytes'], summary[name]['count'], summary[name]['sha256'], flush=True)
    need(found == expected and len(found) == 150, 'incomplete transport')
    V.record(target/'packages.json', summary)
    lines = ''.join(f"{x['sha256']}  {k}\n" for k, x in summary.items()).encode()
    p = target/'packages.sha256'
    if not p.exists():
        with p.open('xb') as fp:
            fp.write(lines)
    need(p.read_bytes() == lines, 'hash list mismatch')



def unpack(items, raw, archives):
    # Compare to the independently pinned LFS manifest; no trust in file names
    # or checksums supplied by an archive. Materialize regular PNG bytes only.
    for name, group in groups(items):
        path = V.check_path(archives / name, archives)
        need(path.stat().st_size < MAX_ARCHIVE, 'too large')
        with zipfile.ZipFile(path) as z:
            need(z.namelist() == [item['path'] for item in group], 'wrong members')
            for item in group:
                rel, x = item['path'], item['expected']
                entry = z.getinfo(rel)
                need(entry.compress_type == zipfile.ZIP_STORED and entry.file_size == x['size'], 'wrong size or encoding')
                data = z.read(entry)
                need(hashlib.sha256(data).hexdigest() == x['sha256'], rel)
                dst = V.check_path(raw/rel, raw)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    tmp = V.check_path(dst.with_suffix('.png.unpack'), raw)
                    tmp.write_bytes(data)
                    validate(tmp, x)
                    os.replace(tmp, dst)
                validate(dst, x)
        print('UNPACKED', name, V.digest(path), len(group), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fetch', 'package', 'verify', 'unpack'])
    for k in ('catalog', 'cameras', 'raw', 'out'):
        parser.add_argument('--'+k, required=True, type=Path)
    parser.add_argument('--existing', type=Path, help='Optional parent of scanN/NNNNNN.png')
    parser.add_argument('--jobs', type=int, default=3, choices=[1, 2, 3, 4])
    parser.add_argument('--packages', type=Path, help='Folder with the independently verified ZIPs')
    a = parser.parse_args()
    need((a.mode == 'unpack') == (a.packages is not None), '--packages is used only for unpack')
    paths = [a.catalog, a.cameras, a.raw, a.out] + ([a.existing] if a.existing else [])
    if os.name == 'nt':
        need(all(V.check_path(p).drive.upper() == 'D:' for p in paths + ([a.packages] if a.packages else [])), 'D drive required')
    else:
        v = V.check_path(Path(os.environ['V']))
        j = V.check_path(Path(os.environ['J']), v)
        need(v.name == 'VRLab', 'workspace')
        if a.packages is not None:
            need(V.check_path(a.packages) == v or v in a.packages.parents, 'package root')
        for p in paths + [Path(__file__).absolute(), Path(V.__file__).absolute()]:
            V.check_path(p, j)
    a.out.mkdir(parents=True, exist_ok=True)
    need(not any(f.is_symlink() for f in a.out.rglob('*')), 'output links')
    cv2.setNumThreads(1)
    start = time.time()
    order, items = plan(a.catalog, a.cameras, a.raw)
    print('ORDER', order, 'existing', sum(i['verified'] for i in items), flush=True)
    stamp = f'{a.mode}-{time.time_ns()}'
    V.record(a.out/(stamp+'.json'), dict(begin=start, argv=vars_for_log(a), order=order, catalog=V.CATALOG,
                                         source=V.digest(Path(__file__)), requests=items))
    failures = []
    if a.mode == 'unpack':
        unpack(items, a.raw, a.packages)
    if a.mode == 'fetch':
        with (a.out/(stamp+'.jsonl')).open('x', encoding='utf8') as log, ThreadPoolExecutor(a.jobs) as ex:
            future = {ex.submit(fetch, q, a.raw, a.existing): q for q in items}
            for i, f in enumerate(as_completed(future), 1):
                item = future[f]
                try:
                    status, attempts, seconds = f.result()
                    event = dict(path=item['path'], time=time.time(), status=status, attempts=attempts,
                                 seconds=seconds, sha256=item['expected']['sha256'])
                except Exception as exc:
                    event = dict(path=item['path'], time=time.time(), status='failed', error=repr(exc))
                    failures.append(item['path'])
                print(json.dumps(event), file=log, flush=True)
                print(i, event['path'], event['status'], flush=True)
    need(not failures, failures)
    m = json.loads(a.catalog.read_bytes())
    check = V.check_images(m, a.raw, order)
    need(all(q['verified'] for q in check), 'missing selected images')
    V.record(a.out/'verified_originals.json', dict(order=order, source=V.CATALOG, items=check))
    if a.mode == 'package':
        package(check, a.raw, a.out/'transport')
    print('VERIFIED', len(check), a.mode, time.time()-start, flush=True)


def vars_for_log(args):
    return {k: str(v) for k, v in vars(args).items()}


if __name__ == '__main__':
    main()

