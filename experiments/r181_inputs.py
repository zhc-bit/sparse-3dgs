"""Recover the exact R177 schedule, reuse historical R47 raw inputs, then
fetch only missing non-held source PNGs. Run after env48.sh, with R exported.
No images, calibration archives or weights are included in r181_schedule.json.
The archived seal is the reference, while ready-N-scanX.json records which
local files have actually passed verification on this host.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import json
import os
import time

import cv2
import r176_inputs as I
import r177_fetch as F
import r177_views as V

HASH = 'efbcb85b1bd87ab778f5302412da4f775fcccd54d1be5f32495c76c6c7726f78'
SEAL = 'bf60dd7f826d0695f5b20e6ea01f88076e26631a8e712c488480a98198ad2389'
ORDER = (22, 25, 28, 4, 38, 0, 8, 44, 18, 40)
need, safe, sha = V.need, V.check_path, V.digest


def install(dst, data, root):
    safe(dst, root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        tmp = safe(dst.with_suffix(dst.suffix + '.partial181'), root)
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    need(dst.read_bytes() == data, dst)


def schedule(j):
    source = safe(Path(__file__).absolute().with_name('r181_schedule.json'), j)
    need(sha(source) == HASH, 'schedule bundle')
    bundle = json.loads(source.read_bytes())
    install(j/'mirror-inventory.json', bundle['catalog'].encode('ascii'), j)
    bank = I.catalog(j)
    out = safe(j/'out/views177', j)
    out.mkdir(parents=True, exist_ok=True)
    for file, data in bundle['graphs'].items():
        V.record(safe(out/file, out), data)
    need(sha(out/'sealed.json') == SEAL, 'R177 seal')
    ref = bundle['graphs']['sealed.json']
    need(sha(out/'views.json') == ref['views'], 'R177 order')
    for file, pin in ref['graphs'].items():
        need(sha(out/file) == pin, file)
    meta = bundle['graphs']['views.json']
    need(sha(out/'summary.json') == meta['graph_summary'] and tuple(meta['order']) == ORDER
         and not set(ORDER).intersection(V.TEST), 'source order')
    return bank, meta['data']


def old_dirs(v, n):
    old = v/'sparse-round47/job-18193332/data'
    original = safe(old/f'handoff/inputs/scan{n}.json', v)
    if original.is_file():
        file = Path(json.loads(original.read_bytes())['photos'][0]['file'])
        if file.is_absolute() and v in file.parents:
            yield safe(file.parent.parent, v)
    yield safe(old/f'scan{n}', v)
    for key, part in [('TRIVIEW_DATA', ''), ('R1', 'data'), ('R2', 'e2/data')]:
        if key in os.environ:
            path = Path(os.environ[key])/part/f'scan{n}'
            if v in path.parents:
                yield safe(path, v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('dev', 'all'), default='dev')
    parser.add_argument('--n', choices=(3, 5, 10), type=int, default=10)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=4)
    a = parser.parse_args()
    os.environ['J'] = os.environ['R']
    v, j = I.roots()
    if os.name != 'nt':
        need(v == Path('/UNICOMFS/sysu_xdliang_5/VRLab'), 'outside workspace')
    cv2.setNumThreads(1)
    bank, reference = schedule(j)
    logs = safe(j/'logs', j)
    logs.mkdir(exist_ok=True)
    raw = safe(j/'pile/native', j)
    cameras = safe(j/'data/small_overlap', j)
    selected = V.DEV if a.scope == 'dev' else V.SCANS
    previous = {n: list(dict.fromkeys(old_dirs(v, n))) for n in V.SCANS}
    for n in V.SCANS:
        rel = f'scan{n}/cameras.npz'
        dst = safe(cameras/rel, j)
        pin = bank[str(n)]['camera_sha256']
        if not dst.exists():
            for folder in previous[n]:
                src = safe(folder/'cameras.npz', v)
                if src.is_file() and sha(src) == pin:
                    install(dst, src.read_bytes(), j)
                    print('CAMERA', n, src, flush=True)
                    break
        need(dst.exists() and sha(dst) == pin, ('missing original camera', n, previous[n]))

    def get(q):
        n, i, x = q['scan'], q['camera'], q['expected']
        rel = f'scan{n}/image/{i:06d}.png'
        need(q['path'] == rel and i in ORDER and i not in V.TEST and
             x == bank[str(n)]['images'][str(i)], rel)
        dst = safe(raw/rel, j)
        origin = 'existing'
        if not dst.exists():
            for folder in previous[n]:
                src = safe(folder/f'image/{i:06d}.png', v)
                if src.is_file() and src.stat().st_size == x['size'] and sha(src) == x['sha256']:
                    install(dst, src.read_bytes(), j)
                    origin = str(src)
                    break
        if not dst.exists():
            need(not a.offline, ('missing offline', rel))
            origin = F.fetch(q, raw, None)[0]
        F.validate(dst, x)
        print('VERIFIED', rel, origin, x['sha256'], flush=True)
        return x['sha256']

    def ready(n, size):
        images = [q for q in reference if q['scan'] == n and q['camera'] in ORDER[:size]]
        need([q['camera'] for q in images] == list(ORDER[:size]), 'order')
        paths = [safe(raw/q['path'], j) for q in images]
        if not all(p.exists() for p in paths):
            return
        for p, q in zip(paths, images):
            F.validate(p, q['expected'])
        V.record(safe(logs/f'ready-{size}-scan{n}.json', j),
                 dict(scan=n, cameras=ORDER[:size], source=V.REV, graph=SEAL,
                      calibration=bank[str(n)]['camera_sha256'], images=[sha(p) for p in paths]))
        print('READY', n, size, flush=True)

    errors = []
    stamp = time.time_ns()
    with ThreadPoolExecutor(a.jobs) as workers:
        photos = [q for q in reference if q['camera'] in V.TRIO]
        need(len(photos) == 45, 'core count')
        list(workers.map(get, photos))
        I.process(j, bank, True)
        for n in selected:
            ready(n, 3)
        for low, high in [(3, 5), (5, 10)]:
            if high > a.n:
                break
            extra = [q for q in reference if q['scan'] in selected and q['camera'] in ORDER[low:high]]
            need(len(extra) == len(selected)*(high-low), 'extra count')
            pending = {n: high-low for n in selected}
            futures = {workers.submit(get, q): q for q in extra}
            for fut in as_completed(futures):
                q = futures[fut]
                n = q['scan']
                try:
                    fut.result()
                except Exception as e:
                    errors.append((q['path'], repr(e)))
                    print('FAILED', errors[-1], flush=True)
                pending[n] -= 1
                if pending[n] == 0:
                    ready(n, high)
    V.record(logs/f'inputs181-{stamp}.json', dict(scans=selected, N=a.n,
                                                failures=errors, schedule=HASH, code=sha(Path(__file__))))
    need(not errors, errors)
    need(all((logs/f'ready-{a.n}-scan{n}.json').is_file() for n in selected), 'incomplete')
    print('INPUTS181_OK', selected, a.n, flush=True)


if __name__ == '__main__':
    main()
