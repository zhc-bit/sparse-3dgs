"""Run official FatesGS optimization and bounded TSDF on a sealed ten-photo input.

  python -Bu r182_frun.py "$R/tnt/Truck/input.json" --repo "$F"
  python -Bu r182_frun.py "$R/gof/tnt/Barn/input.json" --repo "$F"
  Add --until check to stop before training. --resume ATTEMPT keeps earlier logs.
  --adopt MODEL --train-log LOG verifies an independently launched, finished fit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import r182_fates as ad
from r181_marigold import safe, need, encode, write

HERE = Path(__file__).absolute()
OFFICIAL = 'a721d3181ace57f79e3e65db4a45b7501a21798e'
BLOBS = {
    "train.py": "1110f26dc0238ee8275274ca236bf597927672df",
    "utils/camera_utils.py": "1b42532a95b02605e958f261b9b7737a9bb6074b",
    "render.py": "2133eea10adf3603d0a84ff4dccf6a2a93855466",
    "utils/mesh_utils.py": "37bf6df27441b673a6dc6d4f046f31d4d74273d1",
    "utils/feat_utils.py": "ce9db311853cac5d800bbc4ddcef70cf7656b5d5",
    "utils/render_utils.py": "096f02f48cb9ebef3a0c5bdb4ecaf6d0f4daacdc",
    "utils/loss_utils.py": "0894853920fe82e222377dc077d09e4004b24eef",
    "utils/point_utils.py": "5193fe9ea475bb592a1926f908eb6db0dda3b9ff",
    "scene/__init__.py": "6a18cc3d09d66271defe5a929d93d02280f52b9e",
    "scene/dataset_readers.py": "d8b95be4ef0fa9b3f3a2eed5e7a55d802f79f470",
    "scene/cameras.py": "a68e12f6cadf20fa7fd57e9fec11cc23eafeae3b",
    "arguments/__init__.py": "5808ee3f8695899727fefd1410c27a5b64c9bafd",
    "scene/gaussian_model.py": "ef56e0b6479ad88c5de3f05f18db820c32d5ae97",
    "utils/general_utils.py": "540d807287031ba12dcda78b2731257a19843d36",
    "gaussian_renderer/__init__.py": "c76c60e951df1c3d8e4352a6134df3b11abcd990",
    "utils/vismvsnet.pt": "56b317914af0a8c7a2b621c0a72cb77ee22dfd37"
}
SCENES = dict(Truck=251, Barn=410, Caterpillar=383, Ignatius=263)
CLOUD = 'point_cloud/iteration_15000/point_cloud.ply'
MESH = 'mesh/surface_world.ply'
STEPS = [3000,7000,12000,15000]


def digest(p, blob=False):
    need(p.resolve(strict=True)==p and p.is_file() and p.stat().st_size>0, p)
    h = hashlib.sha1(('blob '+str(p.stat().st_size)+'\0').encode()) if blob else hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20), b''):
            h.update(chunk)
    return h.hexdigest()


def official(repo):
    actual = {k:digest(safe(repo,repo/k),True) for k in BLOBS}
    changed = [k for k,v in actual.items() if BLOBS[k]!=v]
    need(set(changed)<={'utils/general_utils.py'}, ('different official training or render files', changed))
    return dict(root=str(repo),commit=OFFICIAL,expected_git_blobs=BLOBS,observed_git_blobs=actual,
                changed=changed,interpreter=sys.executable,python=sys.version)


def source(root, inp):
    import numpy as np
    info = json.loads(safe(root,inp).read_bytes())
    scene = info['scene']
    need(scene in SCENES and inp in [root/k/scene/'input.json' for k in ['tnt','gof/tnt']],
         'unknown source')
    if inp==root/'tnt/Truck/input.json':
        base, photos, pin = ad.original(root)
        train, hashes = ad.images(root,base,photos,pin,False)
        ad.verify(root,train,hashes,pin,True)
        proof = root/'fates182/Truck.json'
        scale = 1.
    else:
        import r182_fset as other
        train, proof, scale = other.verify(root,inp)
    record = json.loads(proof.read_bytes())
    need(record['input']==digest(inp) and record['upstream']==OFFICIAL,'different dataset or source')
    photos = info['photos']
    need(len(photos)==10 and [p['name'] for p in photos] ==
         [f'{i+1:06d}.jpg' for i in range(0,SCENES[scene],SCENES[scene]//9)],'source order')
    files = dict(record['files'])
    for i in range(10):
        key = f'depth_npy/{i:04d}_pred.npy'
        files[key] = digest(train/key)
    need({p.relative_to(train).as_posix() for p in train.rglob('*') if p.is_file()}==set(files),
         'unexpected files in source tree')
    cams = (train/'sparse/0/cameras.txt').read_text().splitlines()
    poses = (train/'sparse/0/images.txt').read_text().splitlines()
    pairs = (train/'pair.txt').read_text().splitlines()
    need(len(cams)==10 and len(poses)==20 and len(pairs)==21 and pairs[0]=='10','ten views')
    rows = []
    for i,p in enumerate(photos):
        image = safe(inp.parent, inp.parent/p['file'])
        need(digest(image)==p['sha256'],'original image digest')
        c = cams[i].split()
        s = poses[2*i].split()
        name = f'{i:04d}.png'
        need(c[:4]==[str(i+1),'PINHOLE','1600','1200'] and s[0]==s[-2]==str(i+1)
             and s[-1]==name and not poses[2*i+1].strip(),'camera table')
        K = np.array(p['K'],float)
        w,h = p['width'],p['height']
        cx,cy = K[:2,2]
        sx,sy = 800/min(cx,w-cx),600/min(cy,h-cy)
        expected = [sx*K[0,0], sy*K[1,1], 800.,600.]
        need(np.allclose(np.array(c[4:],float),expected,atol=1.e-7,rtol=1.e-9),'adjusted intrinsics')
        quat = np.array(s[1:5],float)
        a = quat[1:]
        cross = np.array([[0.,-a[2],a[1]],[a[2],0.,-a[0]],[-a[1],a[0],0.]])
        r = np.eye(3)+2*(quat[0]*cross+cross@cross)
        e = np.array(p['E'],float)
        e[:3,3] /= scale
        need(abs(np.linalg.norm(quat)-1)<1.e-7 and np.max(abs(r-e[:3,:3]))<1.e-6 and
             np.allclose(np.asarray(s[5:8],float),e[:3,3],atol=1.e-8,rtol=0),'adjusted camera pose')
        v = pairs[2*i+2].split()
        neighbors = list(map(int,v[1::2]))
        need(pairs[2*i+1]==str(i) and len(v)==5 and v[0]=='2' and
             len(set(neighbors))==2 and all(0<=j<10 and i!=j for j in neighbors),'two distinct sources')
        rows.append(dict(name=p['name'],file=str(image),sha256=p['sha256'],original_w2c=p['E'],
            original_K=p['K'],width=w,height=h,converted=name,train_w2c=e.tolist(),
            source_intrinsics=expected,train_intrinsics=[k/2 for k in expected],neighbors=neighbors,
            retained_fraction=float(1600*1200/(w*h*sx*sy))))
    return dict(input=str(inp),input_sha256=digest(inp),scene=scene,cameras=rows,
                gauge=dict(scale=scale,rule='original_xyz = scale * training_xyz'),
                training_directory=str(train),source=files,adapter_record=str(proof),
                adapter_sha256=digest(proof),initial_points=record['points'])


def check_fit(model, receipt):
    import numpy as np
    source = Path(receipt['training_directory'])
    need(digest(model/'input.ply')==receipt['source']['dense/fused.ply'],'different initialization')
    cfg = (model/'cfg_args').read_text()
    need(f"source_path='{source}'" in cfg and 'resolution=2' in cfg and 'eval=False' in cfg
         and 'use_mask=False' in cfg, 'dataset mismatch in cfg_args')
    cams = json.loads((model/'cameras.json').read_bytes())
    need(len(cams)==10,'number of trained cameras')
    for c,r in zip(cams,receipt['cameras']):
        pose = np.linalg.inv(np.array(r['train_w2c']))
        need(c['img_name']==r['converted'][:-4] and (c['width'],c['height'])==(1600,1200)
             and np.allclose([c['fx'],c['fy']],r['source_intrinsics'][:2],atol=1.e-6,rtol=1.e-7)
             and np.max(abs(np.array(c['position'])-pose[:3,3]))<1.e-4
             and np.max(abs(np.array(c['rotation'])-pose[:3,:3]))<1.e-5, 'trained pose or focal drift')
    p = model/CLOUD
    with p.open('rb') as f:
        header = f.read(8192).split(b'end_header',1)[0]
    n = int(re.search(rb'element vertex (\d+)',header).group(1))
    need(n>0 and p.stat().st_size>n*40,'empty or truncated field')
    return n


def meshfile(d, model, scale, log):
    import numpy as np
    import open3d as o
    meshes = model/'train/ours_15000'
    raw, post = meshes/'fuse.ply', meshes/'fuse_post.ply'
    def stats(p):
        mesh = o.io.read_triangle_mesh(str(p))
        v,f = np.asarray(mesh.vertices),np.asarray(mesh.triangles)
        need(v.shape[0] and f.shape[0] and v.shape[1]==f.shape[1]==3 and np.isfinite(v).all()
             and f.min()>=0 and f.max()<len(v),'invalid triangles '+str(p))
        return mesh,dict(path=str(p),sha=digest(p),vertices=len(v),faces=len(f))
    _, raw_info = stats(raw)
    mesh, post_info = stats(post)
    target = safe(d,d/MESH)
    target.parent.mkdir(exist_ok=True)
    if scale==1:
        if not target.exists():
            os.link(post,target)
        need(digest(post)==digest(target),'linked mesh changed')
    else:
        np.asarray(mesh.vertices)[:] *= scale
        if not target.exists():
            need(o.io.write_triangle_mesh(str(target),mesh),'world mesh export')
    check, world = stats(target)
    need(np.array_equal(np.asarray(check.triangles),np.asarray(mesh.triangles)) and
         np.allclose(np.asarray(mesh.vertices),np.asarray(check.vertices),rtol=1.e-7,atol=1.e-8),
         'inverse world mapping')
    world.update(sources=10,coordinates='original input COLMAP',scale_to_input=scale)
    text = log.read_text(errors='replace')
    val = {k:float(re.search(k+r':\s*([0-9.eE+-]+)',text).group(1))
           for k in ['voxel_size','sdf_trunc','depth_truc']}
    need(val['voxel_size']>0 and np.isclose(val['voxel_size']*1024,val['depth_truc'])
         and np.isclose(val['sdf_trunc'],5*val['voxel_size']),'default TSDF parameters')
    return world,dict(raw=raw_info,post=post_info,volume=val,open3d=o.__version__)


def run(args):
    root, _ = ad.setup()
    safe(root,HERE)
    repo = safe(root,args.repo or root/'FatesGS')
    inp = args.input/'input.json' if args.input.is_dir() else args.input
    scene = inp.parent.name
    need(scene in SCENES and inp.resolve()==inp and root in inp.parents,'scene input')
    base = safe(root,root/'out/R182-FatesGS'/scene)
    d = args.resume or base/f'attempt-{time.time_ns()}'
    need(d.parent==base and d.name.startswith('attempt-') and safe(root,d)==d and
         not (d/'complete.json').exists(), 'new run or incomplete attempt required')
    d.mkdir(parents=True,exist_ok=bool(args.resume))
    print('ATTEMPT182_FATES',d,flush=True)
    import fcntl
    lock = safe(d,d/'writer.lock').open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    t = time.monotonic()
    def event(action,**detail):
        obj = dict(action=action,utc_ns=time.time_ns(),elapsed_seconds=time.monotonic()-t,
                   free_bytes=shutil.disk_usage(root).free,**detail)
        with safe(d,d/'events.jsonl').open('a') as f:
            print(json.dumps(obj),file=f,flush=True)
            os.fsync(f.fileno())
        print('FATES182',json.dumps(obj),flush=True)
    def save(key,item):
        return write(d,d/key,encode(item))
    def execute(stage,argv):
        log = d/f'{stage}-{time.time_ns()}.log'
        event('start',stage=stage,argv=argv,log=str(log),gpu=os.getenv('CUDA_VISIBLE_DEVICES'))
        need(shutil.disk_usage(root).free>=args.min_free_gib*2**30,'insufficient free space under R')
        start = time.monotonic()
        with log.open('xb') as f:
            subprocess.run(argv,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        item = dict(log=str(log),sha=digest(log),argv=argv,seconds=time.monotonic()-start)
        event('finished',stage=stage,**item)
        return item
    try:
        event('begin',scene=scene,adopt=str(args.adopt) if args.adopt else None)
        receipt = source(root,inp)
        src = Path(receipt['training_directory'])
        save('inputs.json',receipt)
        up = official(repo)
        save('upstream.json',up)
        cfg = dict(scene=scene,dataset='Tanks and Temples',method='FatesGS',N=10,sources=10,
              driver=digest(HERE),input_sha256=receipt['input_sha256'],resolution=2,iterations=15000,
              official_commit=OFFICIAL,init='ten-input sparse SIFT DLT; two feature neighbors per reference',
              model='Marigold v1.0',training_shape=[800,600],mask=False,eval=False,
              extraction='author bounded TSDF: depth_trunc=2*radius, voxel=depth_trunc/1024, sdf=5*voxel',
              selection='fuse_post.ply fixed before evaluation, author 50-cluster postprocess')
        save('config.json',cfg)
        event('preflight',scene=scene,inputs=digest(d/'inputs.json'),gauge=receipt['gauge'],
              changed=up['changed'],initial_points=receipt['initial_points'])
        if args.until=='check':
            return
        env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        for k in ('TMPDIR','HOME','TORCH_HOME','HF_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH',
                  'TORCH_EXTENSIONS_DIR','XDG_CACHE_HOME','XDG_CONFIG_HOME'):
            path = safe(d,d/'runtime'/k)
            path.mkdir(parents=True,exist_ok=True)
            env[k]=str(path)
        env.update(TEMP=env['TMPDIR'],TMP=env['TMPDIR'])
        def train_args(model,iterations):
            return [sys.executable,'-Bu','train.py','-s',str(src),'-m',str(model),'-r','2',
                    '--port',str(args.port),'--iterations',str(iterations)]
        if args.until=='smoke':
            execute('smoke',train_args(d/f'smoke-{time.time_ns()}',50))
            return
        if (d/'training.json').is_file():
            fit = json.loads((d/'training.json').read_bytes())
            model = safe(root,Path(fit['model']))
            need(digest(Path(fit['log']))==fit['sha'] and digest(model/CLOUD)==fit['cloud'],'stale model')
        else:
            if args.adopt:
                model = safe(root,args.adopt)
                need(args.train_log is not None,'provide the original fit log')
                log = safe(root,args.train_log)
                fit = dict(log=str(log),sha=digest(log),seconds=None,argv=None,
                           provenance='outside this driver; verified output and log, exact launch not attested')
            else:
                model = d/f'fit-{time.time_ns()}'
                argv = train_args(model,15000)+['--checkpoint_iterations',*map(str,STEPS)]
                if args.resume:
                    choices = [(s,p) for s in STEPS[:-1] for p in d.glob(f'fit-*/chkpnt{s}.pth')
                               if safe(d,p)==p and zipfile.is_zipfile(p)]
                    if choices:
                        s,ckpt = max(choices,key=lambda a:(a[0],a[1].stat().st_mtime_ns))
                        event('resume',step=s,path=str(ckpt),sha=digest(ckpt),
                              note='RNG and camera draw order restart in official checkpoint restoration')
                        argv += ['--start_checkpoint',str(ckpt)]
                fit = execute('train',argv)
                fit['provenance']='launched by driver'
                need((model/'chkpnt15000.pth').is_file(),'last checkpoint missing')
            log_data = Path(fit['log']).read_text(errors='replace')
            need('Training complete.' in log_data and '[ITER 15000] Saving Gaussians' in log_data
                 and not re.search(r'Loss=[+-]?(?:nan|inf)',log_data,re.I), 'incomplete or nonfinite optimizer log')
            fit.update(model=str(model),gaussians=check_fit(model,receipt),cloud=digest(model/CLOUD),
                       checkpoints={str(p):digest(p) for p in model.glob('chkpnt*.pth')})
            save('training.json',fit)
        need(fit['gaussians']==check_fit(model,receipt),'changed trained field')
        if args.until=='train':
            return
        # New render directory avoids writing into an adopted model. Link only immutable fit artifacts.
        run_dir = d/f'render-{time.time_ns()}'
        for k in ['cfg_args',CLOUD]:
            dst = run_dir/k
            dst.parent.mkdir(exist_ok=True,parents=True)
            os.link(safe(root,model/k),dst)
        argv = [sys.executable,'-Bu','render.py','-s',str(src),'-m',str(run_dir),'-r','2',
                '--iteration','15000','--skip_train','--skip_test']
        render = execute('render',argv)
        world, details = meshfile(d,run_dir,receipt['gauge']['scale'],Path(render['log']))
        save('rendering.json',dict(run=render,**details))
        need(source(root,inp)==receipt and official(repo)==up,'source changed during run')
        need(digest(model/CLOUD)==fit['cloud'] and digest(Path(fit['log']))==fit['sha'],'changed fit')
        event('sealed',world=world,fit_seconds=fit['seconds'],render_seconds=render['seconds'])
        files = {p.relative_to(d).as_posix():digest(p) for p in d.rglob('*')
                 if p.is_file() and p.stat().st_size and p.name!='writer.lock' and d/'runtime' not in p.parents}
        need(files[MESH]==world['sha'] and files['inputs.json']==digest(d/'inputs.json'),'mesh seal mismatch')
        summary = dict(config=cfg,world=world,files=files,training=fit,rendering=render,
                       seconds_this_invocation=time.monotonic()-t,visible_devices=env.get('CUDA_VISIBLE_DEVICES'))
        print('DONE182_FATES',d,save('complete.json',summary),flush=True)
    except BaseException:
        with (d/f'failure-{time.time_ns()}.log').open('x') as f:
            traceback.print_exc(file=f)
        event('failure',error=str(sys.exc_info()[1]))
        raise
    finally:
        lock.close()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--repo',type=Path)
    cli.add_argument('--resume',type=Path)
    cli.add_argument('--adopt',type=Path)
    cli.add_argument('--train-log',type=Path)
    cli.add_argument('--until',choices=['check','smoke','train','mesh'],default='mesh')
    cli.add_argument('--port',type=int,default=6120)
    cli.add_argument('--min-free-gib',type=float,default=.5)
    run(cli.parse_args())
