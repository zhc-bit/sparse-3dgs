"""R170 matched-aperture Pile display for six additional DTU scenes.

Use the R173 Pile runtime environment and --scan N on every call.
inputs -> predict -> inventory -> preview --pixel X Y -> render --reason ...
-> verify. Later phases reuse the selected camera from the preview manifest.
Give each different reconstruction a --trial and each different view a --clip.
A failed model attempt remains in place. Rerun predict for the same trial to
reuse its verified stages. A rendered clip resumes on 60-frame boundaries.
"""
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
import argparse
import ast
import difflib
import hashlib
import json
import os
import re
import sys
import time

THIS = Path(__file__).absolute()
SCANS = (114, 55, 69, 37, 63, 110)
CATALOG = '7bd6ed555f496cf874e530e3168d2ae6476ca1967ab23c71bde8dc6a0e0d4b39'
REV = '70ec15cd824556d17493e1c18e7e6c8b79f3ad94'
PORT = '2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c'


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def safe(base, p):
    need(p.is_absolute() and p.resolve() == p and base in p.parents and '..' not in p.parts, p)
    return p


def load(name, path, expected):
    """Execute precisely the verified bytes, without touching the old modules on disk."""
    raw = path.read_bytes()
    need(digest(raw) == expected and path.name == name+'.py' and name not in sys.modules, name)
    mod = ModuleType(name)
    mod.__file__ = str(path)
    mod._source = raw.decode('utf8')
    sys.modules[name] = mod
    exec(compile(raw, str(path), 'exec'), vars(mod))
    return mod


def bootstrap():
    v, j = Path(os.environ['V']), Path(os.environ['J'])
    need(__debug__ and v.is_absolute() and v.resolve(strict=True) == v and v.name == 'VRLab'
         and j.parent == v and safe(v, j).is_dir(), 'allocation')
    if os.name == 'nt':
        need(v.drive.upper() == 'D:', 'local workspace')
    else:
        need(Path('/XYAIFS00/HOME') in v.parents, 'allocation root')
    safe(j, THIS)
    for key in ('HOME', 'TMPDIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TORCH_EXTENSIONS_DIR'):
        safe(j, Path(os.environ[key]))
    need(safe(j, j/'logs').is_dir(), 'log directory')
    x = safe(j, Path(os.environ['X']))
    def script(key, file):
        return safe(j, Path(os.environ.get(key, x/file)))
    port = load('r173_port', script('GALLERY_PORT', 'r173_port.py'), PORT)
    queue = load('r173_queue', safe(j, Path(os.environ['Q'])), port.QUEUE)
    inputs = load('r173_inputs', script('GALLERY_INPUT', 'r173_inputs.py'), port.INPUT)
    return SimpleNamespace(v=v, j=j, x=x, P=port, Q=queue, I=inputs, code=sha(THIS))


def video(env):
    for name in ('r173_video_codec', 'r173_video'):
        f = name+'.py'
        mod = load(name, safe(env.x, env.x/f), env.P.TOOLS[f])
    need(mod.here() == env.j and mod.VIEWS == env.I.VIEWS and mod.codec.COUNT == 240
         and mod.codec.FPS == 30 and mod.codec.SEG == 60, 'video protocol')
    return mod


def function(mod, name):
    fn, = [x for x in ast.parse(mod._source).body if isinstance(x, ast.FunctionDef) and x.name == name]
    return ast.get_source_segment(mod._source, fn)+'\n'


def change(src, old, new, count=1):
    need(src.count(old) == count, ('adapter drift', old))
    return src.replace(old, new)


def inputs_code(src, n):
    """Only the storage backend changes. Keep exact original RGB/camera tests."""
    src = change(src, "q.SCANS['24']", f"q.SCANS['{n}']")
    src = change(src, 'q.verify_data(d, 24)', f'q.verify_data(d, {n})')
    src = change(src, "src = safe(v, v/'raw24.zip')", f"src = safe(j, j/'pile/native/scan{n}/image')")
    src = change(src, "out = safe(j, j/'pile')", "out = safe(j, j/'pile/gallery')")
    src = change(src, """    with zipfile.ZipFile(src) as z:
        require(sorted(z.namelist()) == [f'{n:06d}.png' for n in VIEWS], 'expected exactly three full PNG images')""",
                 """    with ExitStack() as stack:
        files = {i: stack.enter_context(safe(src, src/f'{i:06d}.png').open('rb')) for i in VIEWS}""")
    src = change(src, '0 < z.getinfo(name).file_size <= 16 << 20',
                 '0 < os.fstat(files[n].fileno()).st_size == SIZES[n] <= 16 << 20')
    src = change(src, 'data = z.read(name)', 'data = files[n].read()')
    src = change(src, """            raw = out/f'raw/scan24/{name}'
            put(out, raw, data)""", """            raw = safe(src, src/name)
            require(sha(raw) == FULL[n], 'native changed')""")
    src = change(src, 'raw_zip=sha(src)', 'native_catalog=CATALOG, adapter=ADAPTER')
    src = change(src, "protocol=checks['protocol'], release=RELEASE", "protocol=checks['protocol'], release=RELEASE, adapter=ADAPTER")
    src = change(src, 'scan24', f'scan{n}', 8)
    src = change(src, 'scan=24', f'scan={n}', 2)
    return change(change(src, 'CHECK24', f'CHECK{n}'), 'SEALED24', f'SEALED{n}')


def predict_code(src, n):
    # The last 24 in fit=[180,48,24] and the crop header encoded[24:26]
    # in prepare are not scene numbers. Never use global integer substitution.
    src = change(src, 'j/"pile/inputs"', 'j/"pile/gallery/inputs"')
    src = change(src, 'scan24",24)', f'scan24",{n})')
    src = change(src, 'scan24', f'scan{n}', 6)
    src = change(src, 'scan=24,program=sha(THIS)', f'scan={n},program=sha(THIS),adapter=ADAPTER')
    src = change(src, 'A.motion(24,w,key,work/', f'A.motion({n},w,key,motion_root/')
    src = change(src, 'C.prep(24,w,trip,u)', f'C.prep({n},w,trip,u)')
    src = change(src, 'VERIFIED24', f'VERIFIED{n}')
    # Resume only trusted complete stages. Unsealed work stays in a separate take.
    src = change(src, 'work.mkdir(parents=True,exist_ok=False)',
                 'work.mkdir(parents=True,exist_ok=(d/"verified.json").is_file())')
    left = src.index('    model,api,_=k.setup()')
    right = src.index('    assert w["z"].shape', left)
    block = ''.join('    '+s for s in src[left:right].splitlines(keepends=True))
    src = src[:left]+"""    if prior_front is not None:
        w,peak=prior_front
    else:
"""+block+src[right:]
    src = change(src, '    R.put(work/"front.json",req)',
                 '    R.put(work/"front.json",req)\n    motion_root=checkpoint(w,peak,req)')
    src = change(src, '    with torch.no_grad():\n        data,info=',
                 '    seal_moves(motion_root,req,moves)\n    with torch.no_grad():\n        data,info=')
    return src


def bind(mod, original, adjusted, **scope):
    ns = dict(vars(mod), **scope)
    exec(compile(adjusted, '<r173_gallery.'+original+'>', 'exec'), ns)
    return ns[original]


def prepare(env, n, create):
    """Recompute the original audit on every entry, without replacing prior artifacts."""
    need(type(n) is int and n in SCANS, 'unsupported scene')
    j, I, P, Q = env.j, env.I, env.P, env.Q
    src = safe(j, j/'mirror-inventory.json')
    need(sha(src) == CATALOG, 'inventory hash')
    catalog = json.loads(src.read_bytes())
    row = catalog['scans'][str(n)]
    need(catalog['revision'] == REV and row['mirror_camera_match'] and I.VIEWS == (22,25,28)
         and not set(I.VIEWS).intersection(catalog['excluded']), 'native archive')
    base = safe(j, j/'pile/gallery')
    folder = safe(base, base/'inputs')
    def put(root, path, value):
        need(root == base and (create or path.is_file()), f'missing required stage {path}')
        return I.put(root, path, value)
    original = [function(I, 'prepare'), function(P, 'predict')]
    adjusted = [inputs_code(original[0], n), predict_code(original[1], n)]
    ledger = dict(scan=n, gallery=env.code, port=PORT, queue=P.QUEUE, inputs=P.INPUT, video=P.TOOLS,
                  camera=row['camera_sha256'], catalog=CATALOG, release=Q.SCANS[str(n)], views=list(I.VIEWS),
                  native=[row['images'][str(i)] for i in I.VIEWS], changes={})
    for key, before, after in zip(('prepare','predict'), original, adjusted):
        compile(after, key, 'exec')
        diff = ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), key, key+'-gallery'))
        ledger['changes'][key] = dict(original=digest(before.encode()), applied=digest(after.encode()), diff=diff)
    pin = put(base, folder/f'scan{n}.adapter.json', ledger)
    images = {i: row['images'][str(i)] for i in I.VIEWS}
    run = bind(I, 'prepare', adjusted[0], RELEASE=ledger['release'], CAMERA=ledger['camera'],
               FULL={i:r['sha256'] for i,r in images.items()}, SIZES={i:r['size'] for i,r in images.items()},
               CATALOG=CATALOG, ExitStack=ExitStack, ADAPTER=pin, put=put)
    ck = run(env.v, j)
    sealed = folder/f'scan{n}.sealed.json'
    identity = dict(adapter=pin, scan=n, source=sha(sealed), program=PORT,
                    aperture=dict(aperture='rectified', rgb=ck['images'], manifest=ck['manifest']))
    return SimpleNamespace(folder=folder, code=adjusted[1], request=identity, checks=ck)


class Trial:
    """A trial binds one source, engine and implementation to immutable stages."""
    def __init__(self, env, C, plan, src, trial, create):
        self.C, self.R = C, C.R
        self.expected = dict(src.request, plan=plan, upstream=C.P, control=C.A.VERSION, field=C.B.PROGRAM,
                             weights=C.k.base.FILES, raft=C.k.SHA, seed=601, shape=[3,504,672],
                             fit=[180,48,24], widths=[7,5], fraction=.70)
        need(type(trial) is str and re.fullmatch('[a-zA-Z0-9]{1,32}', trial), 'trial')
        self.root = safe(C.J, C.J/f"out/gallery173/scan{src.request['scan']}"/trial)
        need(not any(p.is_symlink() for p in self.root.rglob('*')), 'linked model files')
        key = self.root/'request.json'
        if create:
            self.R.put(key, self.expected)
        need(self.R.read(key) == self.expected, 'different trial inputs, version or engine')
        self.take = self.choose(create)
        self.front = self.restore()
        self.moves = self.root/'moves.json'
        if self.moves.exists():
            need(self.front is not None, 'orphan motion')
        if (self.take/'complete.json').exists() or (self.take/'Pile/verified.json').exists():
            need(self.front is not None and self.moves.is_file(), 'incomplete stage seals')

    def locate(self, name):
        need(re.fullmatch(r'take[0-9]{5}', name) is not None, 'take number')
        return safe(self.root, self.root/name)

    def choose(self, create):
        completed = self.root/'model.json'
        if completed.exists():
            r = self.R.read(completed)
            take = self.locate(r['take'])
            self.R.match(take/'complete.json', r['complete'])
            return take
        need(create, 'run predict before reading this trial')
        prior = sorted(self.root.glob('take*'))
        if prior:
            last = self.locate(prior[-1].name)
            if (last/'complete.json').exists() or (last/'Pile/verified.json').exists():
                return last
        return self.locate(f'take{len(prior)+1:05d}')

    def restore(self):
        f = self.root/'init.json'
        if not f.exists():
            return None
        q = self.R.read(f)
        prior = self.locate(q['take'])
        self.initial = self.R.read(prior/'front.json', q['front'])
        need(dict(self.initial, **self.expected) == self.initial, 'front belongs to a different trial')
        for k in ('intrinsics.json','sensors.csv','matches.csv','state.npz'):
            self.R.match(prior/k, q['files'][k])
        w = self.C.load(prior/'state.npz')
        need(self.C.B.sig(w) == q['arrays'] and
             {k:q['arrays'][k] for k in self.initial['front']} == self.initial['front'], 'front state')
        print('RESTORED FRONT', prior, flush=True)
        return w, q['peak']

    def checkpoint(self, w, peak, req):
        if self.front is None:
            self.C.save(self.take/'state.npz', **w)
            files = {k:sha(self.take/k) for k in ('intrinsics.json','sensors.csv','matches.csv','state.npz')}
            self.R.put(self.root/'init.json', dict(take=self.take.name, files=files, peak=int(peak),
                       front=sha(self.take/'front.json'), arrays=self.C.B.sig(w)))
            self.front = self.restore()
        need(self.initial == req, 'changed initialization')
        if self.moves.exists():
            q = self.R.read(self.moves)
            prior = self.locate(q['take'])
            for key in ('C','U70'):
                self.R.match(prior/f'move-{key}/verified.json', q[key])
            return prior
        return self.take

    def seal_moves(self, folder, req, moves, write=True):
        row = dict(take=folder.name)
        for key in ('C', 'U70'):
            expected = dict(req, tag=key)
            if key == 'U70':
                expected['parent'] = row['C']
            path = folder/('move-'+key)
            q = self.R.verify(path, expected)
            need(q['metrics']['parameters'] == 3024 and q['output'] == moves[key] ==
                 self.C.B.sig(self.C.load(path/'motion.npz')), 'control or motion hash')
            row[key] = sha(path/'verified.json')
        if write:
            self.R.put(self.moves, row)
        need(self.R.read(self.moves) == row, 'motion stage changed')

    def predict(self, env, src):
        run = bind(env.P, 'predict', src.code, ADAPTER=src.request['adapter'], prior_front=self.front,
                   checkpoint=self.checkpoint, seal_moves=self.seal_moves)
        run(self.C, self.expected['plan'], self.take)

    def verify(self, create=False):
        d = self.take/'Pile'
        record = self.R.read(self.take/'complete.json')
        proof = self.R.verify(d)
        req = proof['request']
        need(record['proof'] == sha(d/'verified.json') and record['configuration'] == self.expected['plan']
             and record['field'] == str(d) and record['vertices'] == proof['mesh']['vertices'] > 0
             and record['mesh'] == proof['mesh']['sha'] == proof['files']['surface.ply']
             and proof['field']['count'] == 1016064 and proof['field']['sha'] == proof['files']['field.json'],
             'model binding')
        need(self.R.read(self.take/'front.json') == self.initial and dict(req, **self.initial) == req
             and req['tag'] == 'Pile' and self.R.read(d/'optics168.json')['program'] == self.C.P, 'method')
        self.seal_moves(self.locate(self.R.read(self.moves)['take']), self.initial, req['moves'], False)
        for f in ('field.json','geometry.npz','angles.bin','median.npz','surface.ply','optics168.json'):
            self.R.match(d/f, proof['files'][f])
        row = dict(take=self.take.name, complete=sha(self.take/'complete.json'), proof=record['proof'],
                   stages={k:sha(self.root/k) for k in ('request.json','init.json','moves.json')})
        if create:
            self.R.put(self.root/'model.json', row)
        need(self.R.read(self.root/'model.json') == row, 'prior model differs')
        return d


def display(env, src, trial, field, a):
    """The video entry point is unmodified. The gallery locks all paths and the shot."""
    V = video(env)
    out = safe(env.j, env.j/f'out/video/scan{a.scan}-{a.trial}-{a.clip}')
    need(not any(p.is_symlink() for p in out.rglob('*')), 'linked video files')
    info, bank, _, _ = V.inventory(env.j, SimpleNamespace(scan=a.scan, inputs=src.folder, field=field))
    inventory = trial.root/'inventory.json'
    if a.phase != 'verify':
        V.save(inventory, info)
    need(V.sig(V.read(inventory)) == V.sig(info), 'changed model inventory')
    if a.phase == 'inventory':
        print('INVENTORY', inventory, V.sig(info), flush=True)
        return
    saved = out/'manifest/inventory.json'
    if saved.exists():
        old = V.read(saved)
        for name, key in (('view','camera'), ('pixel','pixel'), ('angle','angle'), ('zoom','zoom')):
            need(getattr(a,name) in (None, old[key]), f'new --clip needed for different {name}')
            setattr(a, name, old[key])
    else:
        need(a.phase == 'preview' and a.pixel is not None, 'first preview requires --pixel X Y')
        a.view = 25 if a.view is None else a.view
        a.angle = 6. if a.angle is None else a.angle
        a.zoom = 1.6 if a.zoom is None else a.zoom
    x, y = a.pixel
    need(a.view in V.VIEWS and 0 <= x < V.W and 0 <= y < V.H and 4 <= a.angle <= 8
         and 1 <= a.zoom <= 4, 'display parameters')
    if a.phase == 'preview' and (out/'review/preview.json').exists():
        info.update(pixel=a.pixel, camera=a.view, angle=a.angle, zoom=a.zoom)
        need(V.sig(V.read(saved)) == V.sig(info), 'stale preview')
        token = V.sig(dict(info=info,build=V.read(out/'manifest/build.json')))
        V.check_preview(out, token, bank, a)
        print('REUSED PREVIEW', out, flush=True)
        return
    if a.phase in ('render','verify'):
        need((out/'review/preview.json').is_file(), 'review missing')
        note = out/'review/selection.json'
        if note.exists():
            need(a.reason is None or a.reason == V.read(note)['reason'], 'changed selection')
        else:
            need(a.phase == 'render' and a.reason and a.reason.strip(), 'inspect preview and supply --reason')
    argv = [V.__file__, a.phase, '--scan', str(a.scan), '--field', str(field), '--inputs', str(src.folder),
            '--out', str(out), '--view', str(a.view), '--pixel', str(x), str(y),
            '--angle', str(a.angle), '--zoom', str(a.zoom)]
    if a.reason:
        argv += ['--reason',a.reason]
    prev, sys.argv = sys.argv, argv
    try:
        V.main()
    finally:
        sys.argv = prev
    if a.phase in ('render','verify'):
        report = V.read(out/'deliver/manifest.json')
        need(report['scan'] == a.scan and report['verified_sha256'] == info['verified'] and
             report['field'] == str(field) and report['decoder_check'] == sha(out/'deliver/verified.json')
             and set(report['outputs']) == {'rgb','mesh','pair'}, 'display/model relation')


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('phase', choices=('inputs','predict','inventory','preview','render','verify'))
    p.add_argument('--scan', required=True, choices=SCANS, type=int)
    p.add_argument('--trial', default='p1')
    p.add_argument('--clip', default='v1')
    p.add_argument('--view', type=int, choices=(22,25,28))
    p.add_argument('--pixel', type=int, nargs=2, metavar=('X','Y'))
    p.add_argument('--angle', type=float)
    p.add_argument('--zoom', type=float)
    p.add_argument('--reason')
    a = p.parse_args()
    need(all(re.fullmatch('[a-zA-Z0-9]{1,32}', s) for s in (a.trial,a.clip)), 'invalid trial or clip')
    need(a.reason is None or a.phase == 'render', 'selection applies only to render')
    return a


def main():
    a = arguments()
    env = bootstrap()
    j = env.j
    stamp = time.time_ns()
    log = safe(j, j/f'logs/gallery-{a.scan}-{a.phase}-{stamp}.json')
    entry = dict(pid=os.getpid(), start_ns=stamp, gallery=env.code, command=sys.argv, trial=a.trial,
                 phase=a.phase, scan=a.scan, clip=a.clip, port=PORT)
    env.Q.save(log.with_suffix('.start.json'), entry)
    try:
        with ExitStack() as stack:
            if os.name == 'nt':
                need(a.phase == 'inputs', 'local input tests only')
            else:
                import fcntl
                lock = stack.enter_context(safe(j, j/'logs/r173.lock').open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            src = prepare(env, a.scan, a.phase in ('inputs','predict'))
            entry.update(inputs=str(src.folder), identity=src.request)
            if a.phase != 'inputs':
                C, plan = env.P.runtime(j)
                trial = Trial(env, C, plan, src, a.trial, a.phase == 'predict')
                entry.update(take=str(trial.take), plan=plan)
                if a.phase == 'predict':
                    trial.predict(env, src)
                field = trial.verify(a.phase == 'predict')
                entry.update(field=str(field), verified=sha(field/'verified.json'))
                if a.phase != 'predict':
                    display(env, src, trial, field, a)
            entry['status'] = 'complete'
    except BaseException as ex:
        entry.update(status='failed', error=repr(ex))
        raise
    finally:
        env.Q.save(log, dict(entry, end_ns=time.time_ns()))


if __name__ == '__main__':
    main()
