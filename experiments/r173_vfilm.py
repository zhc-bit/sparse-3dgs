"""V100 display only. Consume a sealed A800 R173 Pile, never dispatch a prediction.

CUDA_VISIBLE_DEVICES=0 python -Bu r173_vfilm.py prepare --gpu 0
Use preview, render --reason ..., verify on one GPU and one v100* clip.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

THIS = Path(__file__).absolute()
GALLERY = '715174d2e3c462f8950d348761e891845cae026a17f72e0599918709aea5347a'
SCANS = (24, 114, 55, 69, 37, 63, 110)
SURF = 'matcha/2d-gaussian-splatting/submodules/diff-surfel-rasterization'


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def safe(root, p):
    need(p.is_absolute() and root in p.parents and p.resolve() == p and '..' not in p.parts, p)
    return p


def directory(root, path):
    safe(root, path).mkdir(parents=True, exist_ok=True)
    return safe(root, path)


def tree(root):
    need(not any(p.is_symlink() for p in root.rglob('*')), ('links', root))


@contextmanager
def locked(root, filename):
    import fcntl
    path = safe(root, root/filename)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def options(argv=None):
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('phase', choices=('prepare','inventory','preview','render','verify'))
    p.add_argument('--gpu', type=int, choices=(0, 1), required=True)
    p.add_argument('--scan', type=int, choices=SCANS, default=24)
    p.add_argument('--trial', default='p1')
    p.add_argument('--clip', default='v100a')
    p.add_argument('--view', type=int, choices=(22, 25, 28))
    p.add_argument('--pixel', type=int, nargs=2)
    p.add_argument('--angle', type=float)
    p.add_argument('--zoom', type=float)
    p.add_argument('--reason')
    a = p.parse_args(argv)
    need(re.fullmatch('[a-zA-Z0-9]{1,32}', a.trial) and re.fullmatch('v100[a-zA-Z0-9]{1,28}', a.clip),
         'use a new alphanumeric v100* clip')
    need(a.reason is None or (a.phase == 'render' and a.reason.strip()), 'selection note only at render')
    return a


def setup(a):
    need(__debug__ and sys.version_info[:2] == (3, 12) and sys.platform == 'linux', 'Linux Python 3.12 -B')
    sys.dont_write_bytecode = True
    v, j, new, x = (Path(os.environ[k]) for k in ('V','J','NEW','X'))
    need(v.name == 'VRLab' and Path('/XYAIFS00/HOME') in v.parents and v.resolve(strict=True) == v and
         j == v/'r173-2915348' and new == v/'r174-2918555' and safe(v, j).is_dir() and
         safe(v, new).is_dir() and safe(j, x).is_dir() and (new in THIS.parents or j in THIS.parents), 'allocation')
    safe(v, THIS)
    pc = safe(j, j/'pile')
    need(pc.is_dir() and Path(os.environ.get('PC', pc)) == pc, 'PC')
    slot = str(a.gpu)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1')
    need(visible in (slot, '0,1'), 'set CUDA_VISIBLE_DEVICES to the allocated --gpu')
    work = directory(pc, pc/f'v100/gpu{slot}')
    logs = directory(new, new/f'vfilm/gpu{slot}')
    outputs = directory(j, j/'out/video-v100')
    build = directory(work, work/sha(THIS)[:16])
    for key, name in dict(HOME='home', TMPDIR='tmp', TEMP='tmp', TMP='tmp', CUDA_CACHE_PATH='cuda',
                          TORCH_EXTENSIONS_DIR='extensions', XDG_CACHE_HOME='cache', XDG_CONFIG_HOME='config',
                          HF_HOME='hf', TORCH_HOME='torch', NUMBA_CACHE_DIR='numba', MPLCONFIGDIR='mpl',
                          TRITON_CACHE_DIR='triton', TORCHINDUCTOR_CACHE_DIR='inductor',
                          PYTHONPYCACHEPREFIX='pycache', PIP_CACHE_DIR='pip').items():
        os.environ[key] = str(directory(work, work/name))
    os.environ.update(CUDA_VISIBLE_DEVICES=slot, TORCH_CUDA_ARCH_LIST='7.0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      GIT_OPTIONAL_LOCKS='0', GIT_TERMINAL_PROMPT='0', MAX_JOBS='2', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', PIP_NO_INDEX='1', MPLBACKEND='Agg',
                      R2=str(pc), R4=str(pc), R27=str(pc/'raft'), SURF=str(safe(pc, pc/SURF)))
    for r in range(42,47):
        os.environ['W' if r == 42 else f'W{r}'] = str(safe(pc, pc/f'work{r}'))
    tempfile.tempdir = str(work/'tmp')
    os.chdir(work)
    return NS(j=j, v=v, x=x, pc=pc, logs=logs, work=work, build=build, outputs=outputs, gpu=a.gpu)


def scripts(b):
    def script(key, filename):
        return safe(b.j, Path(os.environ.get(key, b.x/filename)))
    src = script('GALLERY', 'r173_gallery.py')
    raw = src.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == GALLERY, 'gallery pin')
    g = ModuleType('r173_gallery')
    g.__file__ = str(src)
    exec(compile(raw, str(src), 'exec'), vars(g))
    P = g.load('r173_port', script('PORT','r173_port.py'), g.PORT)
    Q = g.load('r173_queue', script('Q','r173_queue.py'), P.QUEUE)
    I = g.load('r173_inputs', script('GALLERY_INPUT','r173_inputs.py'), P.INPUT)
    env = NS(v=b.v, j=b.j, x=b.x, P=P, Q=Q, I=I, code=GALLERY)
    V = g.video(env)
    need((24, *g.SCANS) == SCANS and V.codec.av.codec.Codec('libx264','w').is_encoder and
         hasattr(V.codec.av.container.OutputContainer, 'add_stream_from_template'), 'video dependencies')
    b.G, b.env, b.video = g, env, V


def deployment(b):
    """Check the A800 installation without calling its installer, runtime or build paths."""
    P, G = b.env.P, b.G
    port = safe(b.pc, b.pc/f'port-{G.PORT[:12]}')
    target = safe(port, port/'engine')
    old = safe(b.pc, b.pc/'engine')
    for path, rev in ((old,P.ENGINE),(safe(b.pc,b.pc/'matcha'),P.MATCHA)):
        head = subprocess.check_output(['git','rev-parse','HEAD'], cwd=path, text=True).strip()
        need(head == rev, ('source revision', path))
    subprocess.run(['git','diff','--quiet','HEAD'], cwd=b.pc/'matcha', check=True)
    plan, ledger = safe(port,port/'config.json'), safe(port,port/'deployment.json')
    config, proof = b.video.read(plan), b.video.read(ledger)
    need(proof['installer'] == G.PORT and proof['code'] == P.ENGINE and config['deployment'] == sha(ledger)
         and all(config[k] == v for k,v in dict(engine=P.ENGINE, gpu='sm80', cuda='12.8', da3=P.DA3,
                                               matcha=P.MATCHA).items()), 'A800 configuration')
    lines = subprocess.check_output(['git','ls-tree','-r',P.ENGINE,'--','experiments','e1'], cwd=old, text=True)
    selected = set()
    for line in lines.splitlines():
        info, name = line.split('\t', 1)
        if not (name.endswith('.py') and name.count('/') == 1):
            continue
        selected.add(name)
        blob = info.split()[-1]
        raw = safe(old, old/name).read_bytes()
        need(info.startswith('100') and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == blob,
             ('engine source', name))
        original = raw.decode('utf-8-sig').replace('\r\n','\n')
        adjusted = P.adapt(Path(name).name, original, b.v, b.pc)
        src = raw if adjusted == original else adjusted.encode()
        m = proof['sources'][name]
        need(m['original'] == G.digest(raw) and m['from_git'] == blob and
             m['installed'] == G.digest(src) == sha(safe(target,target/name)), ('deployment',name))
    need(set(proof['sources']) == selected == {p.relative_to(target).as_posix() for p in target.rglob('*.py')},
         'deployment file set')
    for name,expected in P.CORE.items():
        need(proof['sources']['experiments/'+name]['original'] == expected, name)
    b.plan, b.config, b.target = sha(plan), config, target
    return target


def gpu_check(b):
    import torch
    need(str(torch.__version__) == '2.5.1+cu124' and torch.version.cuda == '12.4' and
         torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (7,0) and
         'V100' in torch.cuda.get_device_name() and 'sm_70' in torch.cuda.get_arch_list(), 'V100 and PyTorch')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cuda = Path(shutil.which('nvcc') or 'missing').resolve(strict=True).parent.parent
    version = subprocess.check_output([str(cuda/'bin/nvcc'), '--version'], text=True)
    need('release 12.8,' in version, 'nvcc 12.8')
    os.environ['CUDA_HOME'] = str(cuda)
    nv = ctypes.CDLL('libnvrtc.so.12')
    major, minor = ctypes.c_int(), ctypes.c_int()
    need(nv.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) == 0 and major.value == 12, 'NVRTC')
    b.gpu_info = dict(gpu=b.gpu, name=torch.cuda.get_device_name(), capability=[7,0],
                      torch=str(torch.__version__), nvcc=version.strip(), nvrtc=[major.value,minor.value],
                      python=sys.version, cuda_home=str(cuda))
    print('V100', b.gpu_info, flush=True)
    return torch


def surf_sources(folder):
    """Only copy source and GLM headers. Never reuse a sm80 binary or build directory."""
    result = {}
    for rel in ('setup.py','ext.cpp','rasterize_points.cu','rasterize_points.h',
                'cuda_rasterizer','diff_surfel_rasterization','third_party/glm/glm'):
        src = safe(folder,folder/rel)
        for f in ([src] if src.is_file() else sorted(src.rglob('*'))):
            need(not f.is_symlink(), f)
            if f.is_file() and f.suffix in ('.h','.hpp','.inl','.cuh','.cpp','.cu','.py','.tpp','.hxx'):
                result[f.relative_to(folder).as_posix()] = sha(f)
    need({'setup.py','third_party/glm/glm/glm.hpp','rasterize_points.cu','ext.cpp',
          'diff_surfel_rasterization/__init__.py','cuda_rasterizer/forward.cu'} <= set(result), 'surfel source')
    return result


def binary_arch(lib):
    tool = shutil.which('cuobjdump')
    if tool:
        rows = subprocess.check_output([tool,'--list-elf',str(lib)], text=True)
        need('sm_70' in rows, ('missing sm_70 code',lib))
    return bool(tool)


def surfel(b, row):
    src = safe(b.pc, b.pc/SURF)
    row.Rows.validate()
    files = surf_sources(src)
    need(all(files.get(k) == v for k,v in row.Rows.CHECK.items()), 'surfel pins')
    original = list((src/'diff_surfel_rasterization').glob('_C*.so'))
    need(any(sha(safe(src,f)) == b.config['surfel'] for f in original + list((src/'build').rglob('_C*.so'))),
         'A800 surfel digest')
    root = directory(b.build,b.build/'surfel')
    tree(root)
    recipe = dict(sources=files, gpu=b.gpu_info, arch='7.0', source=b.env.P.MATCHA)
    receipt = b.build/'surfel.json'
    if not receipt.exists():
        for name,pin in files.items():
            dst = safe(root,root/name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                with dst.open('xb') as fp:
                    fp.write((src/name).read_bytes())
            need(sha(dst) == pin, ('surfel copy',name))
        need(surf_sources(root) == files, 'staged surfel')
        env = dict(os.environ)
        # Torch can be a verified --target install outside site-packages.
        # Keep its path, excluding the A800 rasterizer and its build tree.
        env['PYTHONPATH'] = os.pathsep.join(s for s in env.get('PYTHONPATH','').split(os.pathsep)
                                            if s and src != Path(s) and src not in Path(s).parents)
        subprocess.run([sys.executable,'-B','setup.py','build_ext','--inplace','--force'],
                       cwd=root, env=env, check=True)
    tree(root)
    binaries = list((root/'diff_surfel_rasterization').glob('_C*.so'))
    need(len(binaries) == 1 and surf_sources(root) == files, 'V100 build products')
    so = binaries[0]
    need(not any(n.startswith('diff_surfel_rasterization') for n in sys.modules), 'surfel preloaded')
    b.video.save(receipt, dict(recipe=recipe, binary=sha(so), arch_checked=binary_arch(so)))
    sys.path.insert(0,str(root))
    from diff_surfel_rasterization import _C
    need(Path(_C.__file__).resolve() == so, 'V100 rasterizer import')
    return sha(so)


def direct_code(g, mod):
    original = g.function(mod, 'build')
    return g.change(g.change(original, 'cuda12.sm80', 'cuda12.sm70'), '-arch=sm_80', '-arch=sm_70')


def build_direct(b, u):
    # change only place() in this process and the two architecture flags in build().
    h = b.G.digest(u.SOURCE.encode())
    place = directory(b.build,b.build/'compact')
    tree(place)
    u.place = lambda: (place,h)
    u._source = Path(u.__file__).read_text(encoding='utf8')
    code = direct_code(b.G,u)
    b.G.bind(u, 'build', code)()
    proof = u.rec.verify(place)
    need(proof['request']['source'] == h == sha(place/'kernel.cu') and proof['request']['abi'] == 'cuda12.sm70'
         and '-arch=sm_70' in proof['request']['options'], 'compact SH3')
    binary = place/'kernel.so'
    return dict(source=h, build=b.G.digest(code.encode()), binary=sha(binary), arch_checked=binary_arch(binary))


def probe(b, torch, row, order):
    """Exercise clay, compact colour and surfel forward before using a real field."""
    V = b.video
    mock = V.Renderer.__new__(V.Renderer)
    mock.torch = torch
    with tempfile.TemporaryDirectory(dir=b.work/'tmp', prefix='clay-') as tmp:
        mock.engine = order.Device(Path(tmp),V.KERNEL,('mesh171',))
    mock.verify_kernel()
    t = mock.T
    xyz = t([[0.,0.,1.]])
    params = (t([[.5,.5,.5]]),t([[.01,.02,.03]]),t([3 << 24],torch.int32),
              t([[-.1,0.,0.],[.1,0.,0.],[0.,.1,0.]]))
    run = row.U.runner(row.U.load(),xyz,params)
    need(not torch.equal(run(params[3][0]),run(params[3][1])), 'compact SH3 synthetic colour')
    geo = dict(xyz=xyz,quat=t([[1.,0.,0.,0.]]),scale=t([[.08,.08]]),reference=t([60.]),axis=t([[.8,.8]]))
    rays = row.rays(NS(run=run,geo=geo), [[60,0,31.5],[0,60,31.5],[0,0,1]], V.np.eye(4), 64,64)
    need(all(torch.isfinite(x).all() for x in rays.values()) and float(rays['alpha'].max()) > 0 and
         float(rays['rgb'].max()) > 0, 'surfel synthetic forward')
    torch.cuda.synchronize()
    return mock.engine.sha


def runtime(b):
    target = deployment(b)
    torch = gpu_check(b)
    sys.path[:0] = [str(target), str(target/'experiments')]
    from experiments import r46_rowengine as row, r33_order as order
    for module in (row, row.sh, row.U, row.k, row.Rows, order, order.nv):
        safe(target, Path(module.__file__))
    need(row.rec.ROOT == b.v and row.identity() == b.config['k5'], 'A800 K5 receipt')
    surf = surfel(b,row)
    direct = build_direct(b,row.U)
    with torch.no_grad():
        ptx = probe(b,torch,row,order)
    # Use only the two array readers required by gallery.Trial. Importing r168_pair15
    # would run the training device checks and change the meaning of the worker.
    def helper(name, fun):
        mod = ModuleType(name)
        mod._source = (target/'experiments'/name).read_text(encoding='utf8')
        return b.G.bind(mod,fun,b.G.function(mod,fun),np=b.video.np,k=row.k)
    b.C = NS(R=row.rec,J=b.j,P=sha(target/'experiments/r168_pair15.py'),k=row.k,
             A=NS(VERSION=sha(target/'experiments/r52_msa.py')),
             B=NS(PROGRAM=sha(target/'experiments/r48_factor.py'),sig=helper('r48_factor.py','sig')),
             load=helper('r48_front.py','load'))
    need(b.C.P == b.env.P.CORE['r168_pair15.py'], 'Pile implementation')
    b.runtime = dict(script=sha(THIS), gallery=GALLERY, port=b.G.PORT, plan=b.plan, build=b.gpu_info,
                     source_gpu='A800', rasterizer=surf, surfel_recipe=sha(b.build/'surfel.json'),
                     compact=direct, clay_ptx=ptx, video=b.env.P.TOOLS)
    b.video.save(b.build/'runtime.json', b.runtime)
    print('V100_READY', b.build, b.video.sig(b.runtime), flush=True)


def existing(root, path, value):
    """The input audit may only compare bytes, even if an original file has disappeared."""
    data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False,sort_keys=True,indent=2).encode()
    h = hashlib.sha256(data).hexdigest()
    need(sha(safe(root,path)) == h, ('input changed',path))
    return h


def model(b,a):
    G, env, C = b.G, b.env, b.C
    R = C.R
    n = a.scan
    if n == 24:
        folder = safe(b.pc, b.pc/'inputs')
        seal = safe(folder,folder/'scan24.sealed.json')
        audit = R.read(seal)
        checks = R.read(folder/'scan24.checks.json',audit['checks'])
        m = R.match(folder/'scan24.json',audit['manifest'])
        need(audit['scan'] == checks['scan'] == 24 and audit['script'] == checks['script'] == env.P.INPUT and
             audit['manifest'] == checks['manifest'] and audit['release'] == env.Q.SCANS['24'] and
             checks['queue'] == env.P.QUEUE and checks['camera'] == env.I.CAMERA, 'scan24 input receipt')
        for v in env.I.VIEWS:
            R.match(b.pc/f'raw/scan24/{v:06d}.png',env.I.FULL[v])
        d = safe(b.j, b.j/f'out/pile24/{a.trial}/Pile')
        tree(d)
        expected = dict(scan=n,program=G.PORT,upstream=C.P,source=sha(seal),plan=b.plan,control=C.A.VERSION,
                        field=C.B.PROGRAM,weights=C.k.base.FILES,raft=C.k.SHA,
                        aperture=dict(aperture='rectified',rgb=checks['images'],manifest=sha(m)))
    else:
        with patch.object(env.I,'put',existing):
            src = G.prepare(env,n,False)
        trial = G.Trial(env,C,b.plan,src,a.trial,False)
        d, folder, expected = trial.verify(False), src.folder, trial.initial
    rec = R.read(d.parent/'complete.json')
    proof = R.verify(d)
    req = proof['request']
    front = R.read(d.parent/'front.json')
    need(dict(front,**expected) == front and dict(req,**front) == req and
         rec['configuration'] == req['plan'] == b.plan and req['scan'] == n and
         rec['proof'] == sha(d/'verified.json') and rec['field'] == str(d) and
         rec['mesh'] == proof['mesh']['sha'] == proof['files']['surface.ply'] and
         rec['vertices'] == proof['mesh']['vertices'] > 0 and
         R.read(d/'optics168.json')['program'] == C.P, 'sealed model identity')
    return d, folder, dict(field=str(d),complete=sha(d.parent/'complete.json'),verified=rec['proof'],
                           front=sha(d.parent/'front.json'), mesh=rec['mesh'], source=req['source'])


def shot(a, saved):
    fields = [('view','camera'), ('pixel','pixel'), ('angle','angle'), ('zoom','zoom')]
    if saved is not None:
        for name,key in fields:
            need(getattr(a,name) in (None,saved[key]), ('use a new clip',name))
            setattr(a,name,saved[key])
    else:
        a.view = 25 if a.view is None else a.view
        if a.pixel is None and a.scan == 24 and a.view == 25:
            a.pixel = [949,472]
        a.angle = 6. if a.angle is None else a.angle
        a.zoom = 1.6 if a.zoom is None else a.zoom
    need(a.view in (22,25,28) and a.pixel is not None and 0 <= a.pixel[0] < 1600 and 0 <= a.pixel[1] < 1200
         and 4 <= a.angle <= 8 and 1 <= a.zoom <= 4, 'choose --pixel X Y, --angle 4..8, --zoom 1..4')
    return {key:getattr(a,name) for name,key in fields}


def check_build(b, build):
    need(build['capability'] == [7,0] and build['gpu'] == b.gpu_info['name'] and
         build['torch'] == b.gpu_info['torch'] and build['cuda'] == '12.4' and
         build['rasterizer'] == b.runtime['rasterizer'] and build['compact'] == b.runtime['compact']['binary']
         and build['ptx'] == b.runtime['clay_ptx'], 'V100 renderer drift')


def display(b, a, out):
    V = b.video
    field, inputs, identity = model(b,a)
    info, bank, _, _ = V.inventory(b.j, NS(scan=a.scan,field=field,inputs=inputs))
    saved, build = out/'manifest/inventory.json', out/'manifest/build.json'
    preview = out/'review/preview.json'
    lock = out/'manifest/v100.json'
    if not lock.exists():
        need(a.phase in ('preview','inventory') and not any(out.iterdir()), 'unbound or foreign clip')
    record = dict(runtime=b.runtime, model=identity, trial=a.trial, clip=a.clip, scan=a.scan)
    if a.phase == 'inventory':
        # Model-only inventory. Do not freeze a camera until preview.
        V.save(lock,record)
        V.save(out/'manifest/model.json',info)
        print('V100_INVENTORY', out, V.sig(info),flush=True)
        return
    camera = shot(a, V.read(saved) if saved.is_file() else None)
    V.save(lock,record)
    info.update(camera)
    if saved.exists():
        need(V.sig(V.read(saved)) == V.sig(info), 'V100 inventory mismatch')
    if build.exists():
        check_build(b,V.read(build))
    if preview.exists():
        need(build.is_file() and saved.is_file(), 'preview manifest')
        token = V.sig(dict(info=info,build=V.read(build)))
        _,_,p = V.check_preview(out,token,bank,a)
        need([r['frame'] for r in p['frames']] == list(V.codec.KEYS), 'preview keys')
        replay = V.read(out/'review/median_replay.json')
        need(len(replay) == 3 and all(r['exact'] for r in replay), 'cross-device median drift')
        if a.phase == 'preview':
            print('V100_REUSED_PREVIEW',out,p['contact'],flush=True)
            return
    else:
        need(a.phase == 'preview','V100 preview required')
    if a.phase in ('render','verify'):
        note = out/'review/selection.json'
        if note.exists():
            need(a.reason in (None,V.read(note)['reason']), 'selection changed')
        else:
            need(a.phase == 'render' and a.reason and a.reason.strip(), 'inspect V100 contact sheet first')
    argv = [V.__file__,a.phase,'--field',str(field),'--inputs',str(inputs),'--out',str(out),
            '--scan',str(a.scan),'--view',str(a.view),'--pixel',*map(str,a.pixel),
            '--angle',str(a.angle),'--zoom',str(a.zoom)]
    if a.reason:
        argv += ['--reason',a.reason]
    def isolated(*,dir,prefix):
        need(Path(dir) == b.j/'tmp' and prefix == 'mesh173-', 'unexpected video scratch path')
        return tempfile.TemporaryDirectory(dir=b.work/'tmp',prefix=prefix)
    with patch.object(V,'tempfile',NS(TemporaryDirectory=isolated)), patch.object(sys,'argv',argv):
        V.main()
    check_build(b,V.read(build))
    need(V.sig(V.read(saved)) == V.sig(info), 'V100 camera changed')
    if a.phase in ('render','verify'):
        report = V.read(out/'deliver/manifest.json')
        need(report['scan'] == a.scan and report['verified_sha256'] == identity['verified'] and
             report['mesh_sha256'] == identity['mesh'] and report['field'] == str(field) and
             report['decoder_check'] == sha(out/'deliver/verified.json') and
             set(report['outputs']) == {'rgb','mesh','pair'}, 'V100 delivery')
        V.save(out/'deliver/v100.json',dict(runtime=sha(lock),
               manifest=sha(out/'deliver/manifest.json'), build=sha(build)))


def main():
    a = options()
    b = setup(a)
    name = f'scan{a.scan}-{a.trial}-{a.clip}'
    with locked(b.logs,'gpu.lock'):
        event = dict(pid=os.getpid(),start=time.time_ns(),command=sys.argv,script=sha(THIS),gpu=a.gpu)
        log = safe(b.logs,b.logs/f"{name}-{a.phase}-{event['start']}.json")
        try:
            scripts(b)
            runtime(b)
            if a.phase != 'prepare':
                with locked(b.outputs, name+'.lock'):
                    out = directory(b.outputs,b.outputs/name)
                    tree(out)
                    display(b,a,out)
            event['status'] = 'complete'
        except BaseException as exc:
            event.update(status='failed',error=repr(exc))
            raise
        finally:
            with log.open('x',encoding='utf8') as f:
                json.dump(dict(event,end=time.time_ns()), f, sort_keys=True,indent=2)


if __name__ == '__main__':
    main()
