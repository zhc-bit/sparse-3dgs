"""R178. Score a frozen Pile field and its own original meshes on 25 cameras.

No estimator or fitting stage is invoked. Both inputs are externally pinned
before a held image can be opened. A resumed run must match the first release.
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).absolute()
DRIVER = '470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537'
PORT = '2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c'
CORE = '1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0'
MESH = 'ad2e15a42fd23f26290a4f19a921ebfb205dffa4cbc67afa649c6fc64b48cd65'
HELD = 'e81d00fce0c34eb2c3da35582e931b9c39bb16c5a67b5b0326ddaacd4c08c7b3'
INVENTORY = '7bd6ed555f496cf874e530e3168d2ae6476ca1967ab23c71bde8dc6a0e0d4b39'
PINS = dict(r177_sh='44f72dafea5172feb0163d51b7b61d7129b4bbffbcae63bfa3f74cd2813a9325',
            r177_appearance='1517237ff5bde1202273920500d8ae30a2af550a017f5eff8b721ce44c3142fc')
HW = (1200, 1600)
REPS = ('gaussian', 'mesh_three', 'mesh_all')
CHECKS = (11, 23)


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def safe(base, p):
    need(p.is_absolute() and base in p.parents and p.resolve() == p and not p.is_symlink(), p)
    return p


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p, pin=None):
    need(p.is_file() and not p.is_symlink() and p.resolve()==p, p)
    b = p.read_bytes()
    need(pin is None or hashlib.sha256(b).hexdigest() == pin, p)
    return json.loads(b)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def signature(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def raw(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def load_module(j, p, pin, name):
    need(sha(safe(j, p)) == pin and name not in sys.modules, ('module', name))
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    need(Path(m.__file__).absolute() == p and sha(p) == pin, name)
    return m


def files(d):
    table = {}
    for p in sorted(d.rglob('*')):
        safe(d, p)
        if p.is_dir() or p == d/'complete.json':
            continue
        need(p.is_file(), p)
        table[p.relative_to(d).as_posix()] = sha(p)
    return table


def pinned(d, pin):
    need(re.fullmatch('[0-9a-f]{64}', pin), 'external complete.json SHA256 required')
    q = read(d/'complete.json', pin)
    need(q['files'] == files(d) and sha(d/'complete.json') == pin, ('changed product', d))
    return q


def graph(d, H, cfg, count):
    n = cfg['scan']
    ids = list(H.SOURCES[:count])
    g = read(d)
    need(g['scan'] == n and g['N'] == count and g['source'] == ids and
         not set(ids).intersection(H.TEST) and g['strategy'] == cfg['strategy'], 'physical camera order')
    return g


def model(j, d, pin, H):
    safe(j/'out', d)
    path = d.relative_to(j/'out').parts
    need(len(path) == 4 and path[0] in ('R177', 'R178', 'R179') and
         re.fullmatch(r'attempt-\d+', d.name), 'input must be a sealed Pile attempt')
    q = pinned(d, pin)
    cfg, tag, proof = q['config'], q['release'], q['proof']
    n, N, s, arm = (cfg[k] for k in ('scan', 'N', 'sources', 'variant'))
    ids = list(H.SOURCES[:s])
    need(n in H.SCANS and N in (3,5,10) and s == (3 if arm == 'aux' else N) and
         path[1:3] == (f'scan{n}-n{N}',arm) and arm in (
             'primary','nearest','random','equal180','full','none','third','MeanPile','Original','aux') and
         (N != 3 or arm == 'primary'), 'arm identity')
    need(cfg['strategy'] == (arm if arm in ('nearest','random') else 'information') and
         cfg['optics'] == (arm if arm in ('Original','MeanPile') else 'Pile') and
         cfg['branch'] == (arm if arm in ('none','full','aux') else 'sparse') and
         cfg['third'] == (arm == 'third') and cfg['seed'] == 601 and cfg['size'] == [504,672] and
         cfg['fit'] == [48,24] and cfg['windows'] == [7,5] and cfg['fraction'] == .70 and
         cfg['steps'] == (180 if arm == 'equal180' else 60*s), 'different build protocol')
    expected = os.environ.get('RUN'+path[0][1:]+'_SHA',DRIVER)
    need(re.fullmatch('[0-9a-f]{64}',expected) and tag['driver']==expected, 'training driver')
    man = read(d/'manifest.json')
    need(tag['port'] == PORT and all(tag['modules'][k] == v for k,v in PINS.items()) and
         re.fullmatch('[0-9a-f]{64}', q['engine']) and man['config'] == cfg and
         man['release'] == tag and man['root'] == str(d), 'release or path')
    g = graph(d/'graph.json', H, cfg, s)
    obs = graph(d/'observers.json', H, cfg, N) if arm == 'aux' else g
    need(all(g[k] == obs[k] for k in ('protocol','views','seal')) and
         all(g['input'][k] == obs['input'][k][:s] for k in ('rgb','pixels')), 'observer mismatch')
    f = d/'Pile'
    request = read(d/'request.json')
    need(request['graph'] == signature(g) and request['upstream'] == CORE and
         all(request[k] == q[k] for k in ('config','parents','front','release','engine')) and
         all(request[k] == q['files'][k+'.json'] for k in ('motion','observations')), 'request mismatch')
    motion = read(d/'motion.json')
    optics = read(d/'optics.json')
    need(motion == q['motion'] and motion['source'] == optics['source'] == ids and
         motion['scan'] == optics['scan'] == n and motion['parameters'] == s*3*16*21 and
         motion['steps'] == cfg['steps'] and optics['label'] == cfg['optics'] and
         optics['points'] == q['points'] == s*504*672, 'solver scope')
    mesh = proof['mesh']
    need(read(f/'verification.json') == proof and proof['fit']['steps'] == 24 and
         proof['fit']['cameras'] == ids and 0 <= proof['angular']['bound'] <= 1.e-5 and
         mesh['field'] == proof['field_sha'] == q['files']['Pile/field.json'], 'field receipt')
    meta = read(f/'field.json')
    need(meta['format'] == 'R177-SH3-v2' and meta['request'] == request and
         meta['degree'] == 3 and meta['count'] == q['points'] and meta['geometry'] == proof['digest'] and
         meta['camera_ids'] == ids and meta['files'] == {
             k:q['files']['Pile/'+k] for k in ('geometry.npz','angles.bin')}, 'wrong model')
    need([a['id'] for a in mesh['projections']] == [a['camera'] for a in mesh['sources']] == ids,
         'projection records')
    for key in ('three','all'):
        name = 'surface_all.ply' if key == 'all' and s > 3 else 'surface.ply'
        m = mesh[key]
        blocks = mesh['sources'][:3 if key == 'three' else s]
        need(m['path'] == str(f/name) and m['sha'] == q['files']['Pile/'+name] and
             all(m[k] == sum(x[k] for x in blocks) > 0 for k in ('vertices','faces')), 'mesh provenance')
    need(s > 3 or mesh['all'] == mesh['three'], 'N3 alias')
    stamp = dict(attempt=str(d.relative_to(j)), complete=pin, config=cfg, field=mesh['field'],
                 meshes={k:mesh[k]['sha'] for k in ('three','all')}, engine=q['engine'], release=tag,
                 graph=request['graph'], source=ids, observer=obs['source'], points=q['points'],
                 bytes=sum((d/k).stat().st_size for k in q['files']))
    return SimpleNamespace(d=d, f=f, n=n, s=s, ids=ids, cfg=cfg, q=q, g=g, obs=obs, mesh=mesh, stamp=stamp)


def pair(a, b):
    if b is None:
        need(a.cfg['N'] == 3, 'a sealed three-camera primary reference is required')
        return
    need(a.n == b.n and b.cfg['N'] == 3 and b.cfg['variant'] == 'primary' and
         a.cfg['N'] > 3 and a.q['engine'] == b.q['engine'] and
         all(a.g[k] == b.g[k] for k in ('protocol','views','seal')) and
         all(a.g['input'][k][:3] == b.g['input'][k] for k in ('rgb','pixels')), 'unmatched reference')
    if a.cfg['variant'] == 'aux':
        need(a.q['parents']['trio'] == b.stamp['complete'] and a.g == b.g and
             a.q['front'] == b.q['front'] and a.q['motion'] == b.q['motion'], 'changed auxiliary source')


def sources(j, H, a):
    """Independent camera, photo and aperture checks. Do not load any target pixels."""
    n = a.n
    inv = read(safe(j, j/'mirror-inventory.json'), INVENTORY)['scans'][str(n)]
    buf = H.bytes_checked(safe(j, j/f'data/small_overlap/scan{n}/cameras.npz'), inv['camera_sha256'])
    cams = [H._calibration(buf, i)[:2] for i in H.SOURCES]
    folder = safe(j, j/'out/views177')
    seal = read(safe(folder, folder/'sealed.json'), a.g['seal'])
    table = read(safe(folder, folder/'views.json'), a.g['views'])
    need(seal['views'] == a.g['views'] and table['order'] == list(H.SOURCES) and
         table['test'] == list(H.TEST) and not table['test_intersection'] and table['verified'] == 150 and
         table['camera_sha256'][str(n)] == inv['camera_sha256'], 'source protocol')
    for g in [a.g] + ([a.obs] if a.g != a.obs else []):
        name = f"scan{n}-n{g['N']}.json"
        need(g['layout'] == seal['graphs'][name] and g['folder'] == str(folder) and
             read(safe(folder, folder/name), g['layout'])['protocol'] == g['protocol'], 'graph seal')
        k, e = map(np.stack, zip(*cams[:g['N']]))
        need(raw(k) == g['input']['K'] and raw(e) == g['input']['E'], 'original calibration')
    for i,v in enumerate(a.obs['source']):
        h = inv['images'][str(v)]['sha256']
        data = H.bytes_checked(safe(j, j/f'pile/native/scan{n}/image/{v:06d}.png'), h)
        bgr = H.cv2.imdecode(np.frombuffer(data, np.uint8), H.cv2.IMREAD_UNCHANGED)
        need(h == a.obs['input']['rgb'][i] and bgr.shape == (*HW, 3) and
             raw(bgr[:,:,::-1]) == a.obs['input']['pixels'][i], ('source image', v))
    with np.load(a.f/'median.npz', allow_pickle=False) as z:
        k, e = map(np.stack, zip(*cams[:a.s]))
        zoom = np.array([[.42,0.,-.29],[0.,.42,-.29],[0.,0.,1.]])
        need(z['z'].shape == (a.s,504,672) and np.isfinite(z['z']).all() and
             all(raw(z[t]) == a.q['front'][t] for t in ('K','E')), 'median source grid')
        np.testing.assert_allclose(z['K'], zoom @ k, rtol=0, atol=.0005)
        np.testing.assert_allclose(z['E'], e, rtol=0, atol=1.e-7)
    return cams, inv['camera_sha256']


def regions(view, cams):
    """Backproject independent target Z, checking sensor footprint, not visibility."""
    need(len(cams) == 10, 'fixed source set')
    h, w = view.valid.shape
    labels = np.full((h,w), 255, np.uint8)
    inverse = np.linalg.inv(view.K).T
    R, t = view.E[:3,:3], view.E[:3,3]
    for start in range(0,h,64):
        y,x = np.nonzero(view.valid[start:start+64])
        y += start
        z = view.depth_mm[y,x].astype(np.float64)*.001
        rays = np.column_stack((x,y,np.ones(len(x)))) @ inverse
        world = (rays*z[:,None]-t) @ R
        inside = np.zeros(len(x), np.uint8)
        for i,(k,e) in enumerate(cams):
            p = (world @ e[:3,:3].T + e[:3,3]) @ k.T
            u,v,d = p.T
            hit = (d>0) & (u>=-.5*d) & (u<(w-.5)*d) & (v>=-.5*d) & (v<(h-.5)*d)
            inside[hit & (inside==0)] = 1 if i<3 else 2
            if inside.all():
                break
        labels[y,x] = inside
    masks = dict(frustum3=labels==1, frustum_extra7=labels==2, frustum_none10=labels==0)
    need(np.array_equal(sum(masks.values()),view.valid), 'invalid target partition')
    return masks


def mesh_api(path, torch, O):
    """Reuse only the pinned double-sided ray kernel and its independent checks."""
    code = path.read_bytes()
    need(hashlib.sha256(code).hexdigest() == MESH, 'mesh code identity')
    names = {'T','arr','raster','engine','check_image','reference'}
    tree = ast.parse(code)
    body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    kernel, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign) and
               len(x.targets)==1 and getattr(x.targets[0],'id',None)=='KERNEL']
    need(len(body)==len(names) and {x.name for x in body}==names and isinstance(kernel,str), 'mesh API')
    env = dict(np=np, torch=torch, O=O, H=HW[0], W=HW[1], KERNEL=kernel)
    exec(compile(ast.Module(body=body,type_ignores=[]), str(path),'exec'), env)
    return SimpleNamespace(**{name:env[name] for name in names})


def project(X, K, E):
    p = (X @ E[:3,:3].T + E[:3,3]) @ K.T
    p[:,:2] /= p[:,2:].clamp_min(.001)
    return p


def clock(t):
    t.cuda.synchronize()
    return time.perf_counter()


class Frozen:
    def __init__(self, C, A, U, eng, a):
        import open3d as o
        from experiments import r7_mesh
        self.C, self.A, self.U, self.eng = C, A, U, eng
        self.geo, self.reader, meta = A.restore(C, a.f, a.stamp['field'])
        src = C.load(a.f/'median.npz')
        eyes = np.stack([A.pose_center(e) for e in src['E']])
        np.testing.assert_allclose(self.reader.eye.cpu().numpy(), eyes, rtol=0, atol=1.e-6)
        for i,(k,e) in enumerate(zip(src['K'],src['E'])):
            ray = self.rays(k,e,(504,672))
            need(np.array_equal(U.arr(ray['z']),src['z'][i]) and
                 {name:raw(U.arr(x)) for name,x in ray.items()} == a.mesh['projections'][i]['sha'],
                 ('source readback',a.ids[i]))
        blocks = C.k.grid(src,src['z'])
        need([dict(camera=v,vertices=len(x),faces=len(f)) for v,(x,f) in zip(a.ids,blocks)] ==
             a.mesh['sources'], 'source triangulation')
        self.surfaces = {}
        for key,count in ([('three',3),('all',a.s)] if a.s>3 else [('three',3)]):
            part = a.mesh[key]
            obj = o.io.read_triangle_mesh(part['path'])
            x,f = np.array(obj.vertices),np.array(obj.triangles)
            del obj
            # Only the original PLY arrays go to the GPU. Regeneration is an identity check.
            k,t = r7_mesh.merge(blocks[:count])
            need(np.array_equal(x,k) and np.array_equal(f,t) and f.min()>=0 and f.max()<len(x) and
                 len(x)==part['vertices'] and len(f)==part['faces'], ('original mesh',key))
            self.surfaces['mesh_'+key] = (U.T(x),U.T(f,C.torch.int32))
            del x,f,k,t
        self.alias = a.s==3

    def rays(self, K, E, shape):
        col = self.reader.color(self.A.pose_center(E))
        return self.A.render(self.C,self.geo,col,K,E,*shape)

    def draw(self, v, K, E):
        U, t = self.U, self.C.torch
        begin = clock(t)
        ray = self.rays(K,E,HW)
        elapsed = clock(t)-begin
        gauss = {k:U.arr(x) for k,x in ray.items()}
        del ray
        need(all(x.dtype==np.float32 and x.shape==(HW+(3,) if k=='rgb' else HW) and
                 np.isfinite(x).all() for k,x in gauss.items()), 'finite native field readout')
        info = dict(gaussian=dict(seconds=elapsed,sha={k:raw(x) for k,x in gauss.items()}))
        pred = dict(gaussian=gauss)
        for key,(X,F) in self.surfaces.items():
            start = clock(t)
            pix = project(X,U.T(K),U.T(E))
            depth, owner, dup = U.raster(self.eng,pix,F,*HW)
            elapsed = clock(t)-start
            del pix, owner
            test = None
            if v in CHECKS:
                cpu = U.check_image(U.arr(X),U.arr(F))
                test = U.reference(cpu,K,E,depth)
                del cpu
                need(test['median']<.005 and test['off_005']<.005*test['N'], ('mesh check',v,key,test))
            z = U.arr(depth)
            info[key] = dict(seconds=elapsed,sha=dict(z=raw(z)),open3d=test,
                             hits=int(np.isfinite(z).sum()),second_layer_02_2mm=int(dup.sum()))
            pred[key] = dict(z=z)
            del depth, dup
        if self.alias:
            info['mesh_all'] = dict(alias='mesh_three',sha=info['mesh_three']['sha'])
            pred['mesh_all'] = pred['mesh_three']
        return pred, info


def publish(p, data):
    data = data if isinstance(data,bytes) else canonical(data)+b'\n'
    safe(p.parent,p)
    if not p.exists():
        # The shared job lock excludes other writers. Interrupted temp files stay outside the result.
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        Path(f.name).replace(p)
    need(p.read_bytes()==data, ('changed output, choose another tag',p))


def table(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def frame(M, metric, bank, n, v, K, E, cams, current, reference):
    # Neither field receives RGB, foreground or depth, including on a resumed pass.
    start = time.perf_counter()
    pred, timings = current.draw(v,K,E)
    if reference is None:
        old, baseline = {}, None
    else:
        old, baseline = reference.draw(v,K,E)
    view = bank.read(n,v)
    need(np.array_equal(view.K,K) and np.array_equal(view.E,E), 'target camera changed')
    parts = regions(view,cams)
    scores = {}
    for key in REPS:
        if key=='mesh_all' and current.alias:
            need(reference is None or reference.alias, 'mesh reference alias')
            scores[key] = scores['mesh_three']
            continue
        ref = old[key]['z'] if reference else None
        kwargs = dict(partitions=parts,reference_z=ref)
        if key=='gaussian':
            scores[key] = M.gaussian_score(view,**pred[key],**kwargs,lpips=metric)
        else:
            scores[key] = M.mesh_score(view,**pred[key],**kwargs)
    return dict(scores=scores,candidate=timings,reference=baseline,
                seconds=time.perf_counter()-start,
                target={k:raw(getattr(view,k)) for k in ('rgb','fg','depth_mm','valid')},
                groups={k:dict(n=int(a.sum()),sha=raw(a)) for k,a in parts.items()})


def stream(out, man, bank, M, make_frame=None, event=print):
    """Exactly one completed checkpoint per camera. Never aggregate a partial set."""
    job = signature(man)
    n = man['candidate']['config']['scan']
    rows, frame_table, metrics, frames = {}, [], [], {}
    tests = man['protocol']['views']
    need(len(set(tests))==len(tests)==25, 'held camera count')
    for v in tests:
        K,E = bank.camera(n,v)
        camera = dict(scan=n,id=v,K=raw(K),E=raw(E),job=job)
        p = safe(out,out/f'cam-{v:02d}.json')
        if not p.exists() and make_frame is not None:
            result = make_frame(n,v,K,E)
            row = dict(camera=camera,**result)
            publish(p,dict(record=row,sha=signature(row)))
            event('scored',v)
        checkpoint = read(p)
        r = checkpoint['record']
        need(signature(r)==checkpoint['sha'] and r['camera']==camera and
             set(r['scores'])==set(REPS) and (r['reference'] is None)==(man['reference'] is None),
             ('checkpoint',v))
        for kind in ('candidate','reference'):
            data = r[kind]
            if data is None:
                continue
            need(set(data)==set(REPS), 'readout missing representation')
            if len(man[kind]['source'])==3:
                need(data['mesh_all'].get('alias')=='mesh_three' and
                     data['mesh_all']['sha']==data['mesh_three']['sha'], 'non-identical mesh alias')
                if kind=='candidate':
                    need(r['scores']['mesh_all']==r['scores']['mesh_three'], 'mesh score alias')
            else:
                need('alias' not in data['mesh_all'], 'missing all-view PLY')
            for key in REPS[1:]:
                if v in CHECKS and 'alias' not in data[key]:
                    test = data[key]['open3d']
                    need(test['median']<.005 and test['off_005']<.005*test['N'], 'missing CPU cross-check')
        rows[v] = r['scores']
        frames[str(v)] = sha(p)
        for name in REPS:
            evidence = r['candidate'][name]
            if 'alias' not in evidence:
                frame_table.append(dict(scan=n,camera=v,output=name,seconds=evidence['seconds'],
                                        frame_total_s=r['seconds']))
            for region,score in r['scores'][name].items():
                metrics.append(dict(scan=n,camera=v,output=name,region=region,**{
                    k:score.get(k) for k in ('n','hit1','hit5','miss_rate','L5','L20','L200',
                                            'pixels','windows','psnr','ssim','lpips')}))
    summary = {k:M.summarize({v:row[k] for v,row in rows.items()}) for k in REPS}
    fps = {}
    for name in REPS:
        elapsed = [r['seconds'] for r in frame_table if r['output']==name]
        need(len(elapsed)==25 or (name=='mesh_all' and not elapsed), 'timing coverage')
        fps[name] = len(elapsed)/sum(elapsed) if elapsed else None
    result = dict(job=job, scan=n, cameras=frames, summary=summary, render_fps=fps)
    return {'summary.json':canonical(result)+b'\n','timing.csv':table(frame_table),'metrics.csv':table(metrics)}


def verify(out, identity, bank, M, pin=None):
    end = out/'complete.json'
    q = pinned(out, pin or sha(end))
    manifest = read(out/'manifest.json')
    need(manifest['identity']==identity and q['job']==signature(manifest), 'wrong readout')
    need(manifest['candidate']['complete']==identity['candidate'] and
         (manifest['reference'] or {}).get('complete')==identity['reference'] and
         manifest['protocol']==M.protocol(), 'mixed readout versions')
    for name,data in stream(out,manifest,bank,M).items():
        need((out/name).read_bytes()==data, ('summary mismatch',name))
    need(q['views']==25 and q['summary']==sha(out/'summary.json'), 'summary receipt')
    print('VERIFIED178',out,sha(end),flush=True)


def held(j,H,n,camera):
    bank = H.Held()
    p = safe(j,bank.d/'verified.json')
    receipt = read(p)
    need(receipt['ready']==bank.ready and receipt['views']==375 and receipt['members']==1125 and
         receipt['packages']==bank.db['packages'] and receipt['cameras']==bank.db['cameras'] and
         camera==receipt['cameras'][str(n)] and set(receipt['scans'])==set(map(str,H.SCANS)) and
         all(x['views']==25 for x in receipt['scans'].values()), 'run r178_held.py verify first')
    pack = bank.db['packages'][H.SCANS.index(n)//3]
    H._zip_check(bank.paths[pack['file']], bank.db, pack)
    return bank,dict(archive=pack['sha256'],camera=camera,receipt=sha(p),manifest=H.MANIFEST)


def run(j,out,P,H,M,bank,cams,a,b,paths,identity,event):
    start = time.perf_counter()
    need(shutil.disk_usage(j).free > (1<<30), 'less than 1 GiB scratch space available')
    C, engine = P.runtime(j)
    need(C.P==CORE and engine==a.q['engine'], 'engine changed')
    C.A.init()
    C.k.precise()
    C.k.reset39()
    for k,h in PINS.items():
        load_module(j,paths[k],h,k)
    A = sys.modules['r177_appearance']
    import open3d
    t = C.torch
    U = mesh_api(paths['mesh'], t, C.O)
    t.cuda.reset_peak_memory_stats()
    device = t.cuda.current_device()
    metric = M.LPIPS()
    event('runtime',engine)
    with tempfile.TemporaryDirectory(prefix='readout178-') as d, t.no_grad():
        eng = U.engine(Path(d))
        current = Frozen(C,A,U,eng,a)
        reference = Frozen(C,A,U,eng,b) if b is not None else None
        event('replayed',a.ids)
        man = dict(identity=identity, candidate=a.stamp, reference=b.stamp if b else None,
                   device=t.cuda.get_device_name(device), capability=list(t.cuda.get_device_capability(device)),
                   engine=engine, cuda=t.version.cuda, torch=str(t.__version__), python=sys.version,
                   open3d=open3d.__version__, kernel=eng.sha, protocol=M.protocol(), lpips=metric.status,
                   mesh_all_alias=current.alias, independent_checks=list(CHECKS),
                   readout='raw PLY, pinhole integer centres, SH3 black background, full 1600x1200',
                   seconds='CUDA synchronized full render with SH3 and mesh projection. Excludes D2H and scoring.',
                   partition='independent positive held Z, footprint [-0.5,width-0.5), first 3 vs additional 7',
                   visibility=None)
        out.mkdir(parents=True,exist_ok=True)
        publish(out/'manifest.json',man)
        def make(n,v,K,E):
            return frame(M,metric,bank,n,v,K,E,cams,current,reference)
        data = stream(out,man,bank,M,make,event)
        for name,buf in data.items():
            publish(out/name,buf)
    for x in (a,b):
        if x is not None:
            pinned(x.d,x.stamp['complete'])
    need(sha(bank.d/'verified.json')==identity['data']['receipt'] and M.protocol()==man['protocol'],
         'changed evaluation protocol')
    expected = {'manifest.json',*data,*(f'cam-{v:02d}.json' for v in H.TEST)}
    hashes = files(out)
    need(set(hashes)==expected, 'incomplete output or unexpected files')
    q = dict(job=signature(man),views=25,summary=sha(out/'summary.json'),files=hashes,
             gpu_peak_allocated=t.cuda.max_memory_allocated(),gpu_peak_reserved=t.cuda.max_memory_reserved(),
             last_process_seconds=time.perf_counter()-start)
    publish(out/'complete.json',q)
    verify(out,identity,bank,M)
    event('complete',sha(out/'complete.json'))


METRICS = '62773c622f3b23cc3207db0eeca4d8d1c3b1efb9ae5ae84a1daf59077dac3cf7'


def execute(j,a,event):
    root = Path(os.environ.get('R177_ROOT',HERE.parent))
    paths = {k:root/(k+'.py') for k in PINS}
    paths['mesh'] = Path(os.environ.get('MESH171',HERE.parent/'r171_observe.py'))
    paths['port'] = Path(os.environ['PORT'])
    pins = dict(PINS,mesh=MESH,port=PORT)
    need(all(sha(safe(j,paths[k]))==v for k,v in pins.items()), 'pinned source required')
    H = load_module(j,HERE.parent/'r178_held.py',HELD,'r178_held')
    M = load_module(j,HERE.parent/'r178_metrics.py',METRICS,'r178_metrics')
    H.cv2.setNumThreads(1)
    H.cv2.ocl.setUseOpenCL(False)
    model_a = model(j,a.attempt,a.sha,H)
    model_b = model(j,a.reference,a.reference_sha,H) if a.reference else None
    pair(model_a,model_b)
    cams,cam = sources(j,H,model_a)
    if model_b:
        need(sources(j,H,model_b)[1]==cam,'source calibration mismatch')
    event('pinned',a.sha)
    bank,data = held(j,H,model_a.n,cam)
    identity = dict(code=dict(pins,driver=sha(HERE),held=HELD,metrics=METRICS),
                    data=data,candidate=a.sha,reference=a.reference_sha,tag=a.tag,
                    lpips_pin=os.environ.get('R178_LPIPS_SHA256'))
    path = model_a.d.relative_to(j/'out')
    out = safe(j,j/'out/readout178'/a.tag/path/signature(identity)[:16])
    print('READOUT178',out,flush=True)
    if a.operation=='audit':
        print('AUDITED178',signature(identity),model_a.ids,flush=True)
    elif a.operation=='verify' or (out/'complete.json').exists():
        verify(out,identity,bank,M,a.result_sha)
    else:
        P = load_module(j,paths['port'],PORT,'r173_port')
        run(j,out,P,H,M,bank,cams,model_a,model_b,paths,identity,event)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('audit','run','verify'))
    p.add_argument('--attempt',type=Path,required=True)
    p.add_argument('--sha','--sha256',required=True,help='external SHA256 of the sealed complete.json')
    p.add_argument('--reference',type=Path)
    p.add_argument('--reference-sha','--reference-sha256')
    p.add_argument('--result-sha','--result-sha256',help='external readout complete.json SHA256 for verify')
    p.add_argument('--tag',default='v1')
    a = p.parse_args()
    if a.operation=='verify':
        need(a.result_sha is not None, 'use --result-sha with the recorded readout complete.json digest')
    need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}',a.tag) and
         (a.reference is None)==(a.reference_sha is None) and
         (not a.result_sha or a.operation=='verify'), 'invalid arguments')
    v,j = (Path(os.environ[k]) for k in ('V','J'))
    need(__debug__ and v.resolve(strict=True)==v and v.name=='VRLab' and
         Path('/XYAIFS00/HOME') in v.parents and j.parent==v and safe(v,j).is_dir() and
         sha(safe(j,HERE))==os.environ['READOUT178_SHA'], 'deployment')
    for name in ('HOME','TMPDIR','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR','XDG_CACHE_HOME'):
        safe(j,Path(os.environ[name]))
    tempfile.tempdir = str(safe(j,Path(os.environ['TMPDIR'])))
    import fcntl
    with safe(j,j/'logs/r173.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log = safe(j,j/'logs'/f'readout178-{time.time_ns()}.jsonl')
        with log.open('x') as f:
            def event(stage,detail):
                record = dict(stage=stage,detail=detail,utc_ns=time.time_ns())
                print(canonical(record).decode(),file=f,flush=True)
                print('STAGE178',stage,detail,flush=True)
            event('start',{k:str(v) for k,v in vars(a).items()})
            try:
                execute(j,a,event)
            except BaseException:
                event('failure',traceback.format_exc())
                raise


if __name__=='__main__':
    main()
