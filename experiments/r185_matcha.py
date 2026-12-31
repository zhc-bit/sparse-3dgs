"""TNT, five frozen frames. Run once per setting, e.g.
  python -Bu r185_matcha.py Truck --mode unposed
  python -Bu r185_matcha.py Truck --mode posed
Upstream default SfM receives RGB only. The calibrated comparison gets the
same decoded RGB plus five pinhole cameras with empty points and tracks.
The paper does not specify the exact T&T SfM configuration or frame IDs.
Official selection: mast3r/run_mast3r.py, i * (n_all // (n_images - 1)).
Official training defaults: train.py, b119fd96e484fc81eb40623c1ea92ad3dbd3c21e.
No evaluation, scan, or external view is used here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

V = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
HERE = Path(__file__).resolve()
OFFICIAL = 'b119fd96e484fc81eb40623c1ea92ad3dbd3c21e'
MA = 'mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric'
DA = 'Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth'
MESH = 'mesh/tetra_mesh_binary_search_7.ply'
SCENES = {'Truck':251, 'Barn':410, 'Caterpillar':383, 'Ignatius':263}
SCRIPTS = dict(sfm='run_sfm', align='align_charts', refine='refine_free_gaussians', mesh='extract_tetra_mesh')
NAMES = [f'{i:06d}.png' for i in range(5)]
OUTPUTS = dict(sfm=['sfm/cameras.json', 'sfm/points.ply',
                    *['sfm/sparse/0/'+i+'.bin' for i in ('cameras','images','points3D')],
                    *['sfm/images/'+i for i in NAMES],
                    *[f'sfm/pointmaps/{i:06d}.json' for i in range(5)]],
               align=['sfm/charts_data.npz'],
               refine=['model/point_cloud/iteration_7000/point_cloud.ply','model/cfg_args'],
               mesh=[MESH])


def need(v, msg):
    if not v:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20), b''):
            h.update(b)
    return h.hexdigest()


def report(p, rec):
    if p.exists():
        need(json.loads(p.read_bytes()) == rec, 'changed receipt: '+str(p))
        return
    temp = p.with_name(p.name+f'.{time.time_ns()}.tmp')
    with temp.open('x') as f:
        json.dump(rec,f,indent=2,sort_keys=True,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,p)


def qvec(r):
    # World-to-camera rotation -> COLMAP quaternion, including near 180 degree rotations.
    x,y,z = r
    s = np.array([[x[0]-y[1]-z[2],x[1]+y[0],x[2]+z[0],z[1]-y[2]],
                  [x[1]+y[0],y[1]-x[0]-z[2],y[2]+z[1],x[2]-z[0]],
                  [x[2]+z[0],y[2]+z[1],z[2]-x[0]-y[1],y[0]-x[1]],
                  [z[1]-y[2],x[2]-z[0],y[0]-x[1],np.trace(r)]])
    q = np.linalg.eigh(s)[1][[3,0,1,2],-1]
    return q if q[0] >= 0 else -q


def prepare(d, inp, meta, posed):
    scene = meta['scene']
    n = SCENES[scene]
    photos = meta['photos']
    need(meta['convention']=='colmap' and meta['extrinsic']=='world_to_camera','camera convention')
    need([p['name'] for p in photos]==[f'{i*(n//4)+1:06d}.jpg' for i in range(5)]
         and len(photos)==5 and meta['n_all']==n, 'five frozen frames in official stride order required')
    src = d/'source'
    sparse = src/'sparse/0'
    images = src/'images' if posed else src
    for folder in ((sparse,images) if posed else (images,)):
        need(folder.resolve()==folder, 'redirected input folder')
        folder.mkdir(exist_ok=True,parents=True)
    cams = bytearray(struct.pack('<Q',5))
    poses = cams.copy()
    rows = []
    for i,(p,name) in enumerate(zip(photos,NAMES)):
        need(p['file']=='images/'+p['name'], 'image path')
        img = inp.parent/p['file']
        need(img.resolve()==img and sha(img)==p['sha256'],'input hash or path '+str(img))
        w,h = p['width'],p['height']
        out = images/name
        need(not out.is_symlink(),'source link')
        with Image.open(img) as image:
            need(image.size==(w,h) and image.getexif().get(274,1)==1,'image shape or EXIF')
            rgb = image.convert('RGB')
            if not out.exists():
                rgb.save(out,compress_level=1)
            with Image.open(out) as check:
                need(np.array_equal(np.asarray(rgb),np.asarray(check)), 'source pixels changed')
        if not posed:
            rows.append(dict(name=name,sha256=sha(out)))
            continue
        K,E = np.array(p['K'],float),np.array(p['E'],float)
        need(K.shape==(3,3) and E.shape==(4,4) and np.isfinite(K).all() and np.isfinite(E).all()
             and min(K[0,0],K[1,1])>0 and K[0,1]==K[1,0]==0 and list(K[2])==[0,0,1]
             and list(E[3])==[0,0,0,1] and np.linalg.det(E[:3,:3])>0,'pinhole calibration')
        np.testing.assert_allclose(E[:3,:3].T@E[:3,:3],np.eye(3),atol=1e-7,rtol=0)
        cid = i+1
        cams += struct.pack('<iiQQ4d',cid,1,w,h,K[0,0],K[1,1],K[0,2],K[1,2])
        poses += struct.pack('<i7di',cid,*qvec(E[:3,:3]),*E[:3,3],cid)+name.encode()+b'\0'+struct.pack('<Q',0)
        rows.append(dict(name=p['name'],file=str(img),sha256=p['sha256'],original_w2c=p['E'],
                         original_K=p['K'],width=w,height=h,converted=name))
    if not posed:
        need(sorted(q.name for q in src.iterdir())==NAMES, 'only five RGB images allowed')
        return dict(input=str(inp),input_sha256=sha(inp),scene=scene,photos=rows,
                    frame_names=[p['name'] for p in photos],input_calibration=False,
                    input_points=0,input_tracks=0,source={k:sha(src/k) for k in NAMES})
    for key,b in [('cameras',cams),('images',poses),('points3D',struct.pack('<Q',0))]:
        f = sparse/(key+'.bin')
        need(not f.is_symlink(),'source link')
        if not f.exists():
            with f.open('xb') as out:
                out.write(b)
        need(f.read_bytes()==b,'track or calibration mismatch')
    expected = ['images/'+k for k in NAMES] + ['sparse/0/'+k+'.bin' for k in ('cameras','images','points3D')]
    need(set(p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file())==set(expected),
         'extra files in source directory')
    return dict(input=str(inp),input_sha256=sha(inp),scene=scene,cameras=rows,input_calibration=True,gauge={'scale':1.0},
                input_points=0,input_tracks=0,geometry='original input COLMAP',source={k:sha(src/k) for k in expected})


def upstream(repo,env):
    def git(*argv):
        return subprocess.check_output(['git','-c','safe.directory='+str(repo),*argv],
                                       cwd=repo,env=env,text=True).strip()
    need(git('rev-parse','HEAD')==OFFICIAL and not git('status','--porcelain','--untracked-files=no'),
         'official commit or working tree mismatch')
    files = [MA+'.pth',DA,MA+'_retrieval_trainingfree.pth',MA+'_retrieval_codebook.pkl',
             *['scripts/'+f+'.py' for f in SCRIPTS.values()],
             'configs/mast3r/posed.yaml','configs/mast3r/unposed.yaml','train.py','mast3r/run_mast3r.py',
             '2d-gaussian-splatting/extract_mesh_adaptive_tsdf.py','matcha/dm_extractors/adaptive_tsdf.py','configs/charts_alignment/default.yaml',
             'configs/free_gaussians_refinement/default.yaml','configs/adaptive_tetrahedralization/default.yaml']
    digests = {}
    for key in files:
        need(V in (repo/key).resolve(strict=True).parents,'dependency outside V')
        digests[key] = sha(repo/key)
    need(digests[MA+'.pth']=='e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2'
         and digests[DA]=='a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345','weights')
    return dict(repo=str(repo),commit=OFFICIAL,files=digests,python=sys.executable)


# Upstream wrappers discard os.system's exit code. Keep all scientific arguments and propagate failures.
RUN = """
import sys,os,subprocess,shlex,runpy,json
from unittest.mock import patch
stage=sys.argv[1]
sys.argv=sys.argv[2:]
def call(cmd):
    argv=shlex.split(cmd)
    if argv[0]!='python' or '--dense_data_path' in argv:
        raise ValueError(cmd)
    argv[0]=sys.executable
    if stage=='sfm':
        mode=sys.argv[sys.argv.index('--config')+1]
        required={'--use_all_images','--fix_principal_point'}
        calibrated={'--use_calibrated_poses','--fix_rotation','--fix_translation',
                    '--fix_focal','--align_camera_locations'}
        if not required<=set(argv) or {'--randomize_images','--image_idx'}&set(argv):
            raise ValueError(cmd)
        if (mode=='posed' and not calibrated<=set(argv)) or (mode=='unposed' and calibrated&set(argv)):
            raise ValueError(cmd)
        if argv[argv.index('--n_images')+1]!='-1' or argv[argv.index('--scene_path')+1]!=sys.argv[2]:
            raise ValueError(cmd)
    if stage=='refine':
        if argv[argv.index('--iterations')+1]!='7000' or argv[argv.index('--densify_until_iter')+1]!='3500' or '--use_mip_filter' not in argv:
            raise ValueError(cmd)
        argv.extend(['--checkpoint_iterations','3500','6000'])
    if stage=='mesh' and (argv[argv.index('--iteration')+1]!='7000' or '--interpolate_cameras' not in argv):
        raise ValueError(cmd)
    print('ACTUAL185',json.dumps(argv),flush=True)
    with open('actual.json','x') as f: json.dump(argv,f)
    subprocess.run(argv,check=True)
    return 0
with patch.object(os,'system',call):
    runpy.run_path(sys.argv[0],run_name='__main__')
"""


def zero_patch(d,wd,repo,env):
    """A retry only. Preserve upstream checkout, record the instrumented module."""
    previous = [p for p in (d/'work').glob('mesh-*/stage.log')
                if 'cannot reshape tensor of 0 elements into shape [-1, 0]' in p.read_text(errors='replace')]
    need(previous and (d/'refine.json').exists(), 'zero compatibility requires failed empty mesh interpolation')
    root = wd/'compat'
    rel = 'matcha/dm_extractors/adaptive_tsdf.py'
    ff = repo/rel
    old = 'interpolated_value.reshape(-1, n_points)'
    new = 'interpolated_value.reshape(interpolated_value.shape[1], n_points)'
    text = ff.read_text()
    need(text.count(old)==1, 'upstream shape changed')
    shutil.copytree(repo/'matcha', root/'matcha',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (root/rel).write_text(text.replace(old,new))
    updated = dict(env,PYTHONPATH=str(root)+os.pathsep+env['PYTHONPATH'])
    check = subprocess.check_output([sys.executable,'-B','-c','import matcha;print(matcha.__file__)'],
                                    cwd=wd, env=updated, text=True).strip()
    need(Path(check).resolve()==root/'matcha/__init__.py', 'incompatible override')
    report(wd/'zero.json',dict(prior={str(p):sha(p) for p in previous},source=str(ff),before=sha(ff),
                               applied=str(root/rel),after=sha(root/rel),old=old,new=new))
    return updated


def stage_run(d,repo,env,stage,cmd,receipt,event,zero=False):
    proof = d/(stage+'.json')
    if proof.exists():
        entry = json.loads(proof.read_bytes())
        need(entry['command']==cmd and all(sha(d/k)==h for k,h in entry['files'].items()),'invalid seal '+stage)
        event('verified',stage)
        return entry
    wd = d/'work'/f'{stage}-{time.time_ns()}'
    wd.mkdir(parents=True)
    for key in ('scripts','configs','mast3r','Depth-Anything-V2','matcha','2d-gaussian-splatting'):
        need(V in (repo/key).resolve(strict=True).parents,'dependency path')
        (wd/key).symlink_to(repo/key,target_is_directory=True)
    if stage=='mesh' and zero:
        env = zero_patch(d,wd,repo,env)
    log = wd/'stage.log'
    event('start',dict(stage=stage,command=cmd,log=str(log)))
    t = time.monotonic()
    with log.open('xb') as stream:
        subprocess.run([sys.executable,'-Bu','-c',RUN,stage,*cmd],cwd=wd,env=env,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)
    seconds = time.monotonic()-t
    files = list(OUTPUTS[stage])+[log.relative_to(d).as_posix()]
    if stage!='align':
        files.append((wd/'actual.json').relative_to(d).as_posix())
    if stage=='mesh' and zero:
        files.extend(str((wd/k).relative_to(d)) for k in ('zero.json','compat/matcha/dm_extractors/adaptive_tsdf.py'))
    if stage=='refine':
        files.extend(f'model/chkpnt{k}.pth' for k in (3500,6000))
    record = dict(command=cmd,log=str(log),seconds=seconds)
    if stage=='sfm':
        pos = json.loads((d/'sfm/cameras.json').read_bytes())
        need([Path(i).name for i in pos['filepaths']]==NAMES,'SfM five frame names')
        got = np.array(pos['cams2world'])
        need(got.shape==(5,4,4) and np.isfinite(got).all() and
             (np.linalg.det(got[:,:3,:3])>0).all() and np.ptp(got[:,:3,3],axis=0).max()>0,'camera output')
        if receipt['input_calibration']:
            expect = np.linalg.inv(np.array([p['original_w2c'] for p in receipt['cameras']]))
            need(abs(got-expect).max()<1.e-3,'SfM camera pose drift')
            record.update(max_pose_error=float(abs(got-expect).max()))
        record.update(processed_sizes=[])
        need(sorted(p.name for p in (d/'sfm/images').iterdir())==NAMES,'unexpected SfM image files')
        for name in NAMES:
            with Image.open(d/'sfm/images'/name) as im:
                record['processed_sizes'].append(list(im.size))
    need(all((d/k).stat().st_size>0 and (d/k).resolve()==d/k for k in files),'missing or redirected '+stage)
    record['files'] = {k:sha(d/k) for k in files}
    report(proof,record)
    event('completed',dict(stage=stage,seconds=seconds,receipt=sha(proof)))
    return record


def mesh_stats(p):
    entries = {}
    with p.open('rb') as f:
        need(f.readline().strip()==b'ply','PLY')
        for _ in range(128):
            line = f.readline(2048).split()
            if line[:1]==[b'element']:
                entries[line[1]]=int(line[2])
            if line==[b'end_header']:
                break
        need(line==[b'end_header'] and min(entries[b'vertex'],entries[b'face'])>0 and f.read(1),'empty mesh')
    return dict(path=str(p),sha=sha(p),vertices=entries[b'vertex'],faces=entries[b'face'],
                coordinates='original input COLMAP',sources=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=SCENES)
    p.add_argument('--mode',choices=['posed','unposed'],default='unposed')
    p.add_argument('--zero-compat',action='store_true',help='retry after a logged empty-tensor failure only')
    p.add_argument('--repo',type=Path,default=V/'sparse-round2/job-911430/src/MAtCha-official')
    p.add_argument('--resume',type=Path,help='resume at the first unfinished stage')
    p.add_argument('--until',choices=['source',*SCRIPTS],default='mesh')
    a = p.parse_args()
    root = Path(os.environ['R'])
    inp = root/'tnt5'/a.scene/'input.json'
    posed = a.mode=='posed'
    if a.zero_compat:
        need(a.resume and a.until=='mesh','only on resumed extraction')
    need(root==V/'final-31184330' and root.resolve()==root and root in HERE.parents and
         root in inp.parents and inp.resolve()==inp and not any(ch.isspace() for ch in str(root)), 'workspace')
    meta = json.loads(inp.read_bytes())
    scene = meta['scene']
    need(scene==a.scene, 'manifest scene')
    base = root/'out'/('R185-MAtCha' if posed else 'R185-Unposed')/scene
    d = a.resume or base/f'attempt-{time.time_ns()}'
    need(d.parent==base and d.resolve()==d and d.name.startswith('attempt-') and not (d/'complete.json').exists(),
         'new attempt or incomplete attempt required')
    if a.resume:
        need((d/'inputs.json').is_file(),'resume requires sealed inputs')
    else:
        d.mkdir(parents=True)
    print('ATTEMPT185_MATCHA',d,flush=True)
    start = time.monotonic()
    def event(action,detail):
        obj = dict(action=action,utc_ns=time.time_ns(),detail=detail,elapsed=time.monotonic()-start)
        with (d/'events.jsonl').open('a') as f:
            print(json.dumps(obj),file=f,flush=True)
        print('MATCHA185',action,detail,flush=True)
    try:
        receipt = prepare(d,inp,meta,posed)
        report(d/'inputs.json',receipt)
        cfg = dict(scene=scene,dataset='Tanks and Temples',method='MAtCha',sources=5,N=5,
                   driver=sha(HERE),input_sha256=receipt['input_sha256'],posed=posed,interpolate_views=True,mode=a.mode,
                   frame_names=[p['name'] for p in meta['photos']],selection='i * (n_all // 4), zero-based',
                   provenance='public release with frozen RGB selection, not a verified copy of Table 3',
                   adapter='lossless decoded PNG, checkpoint logging, short temp root and stage exit checks',
                   refinement_steps=7000,checkpoints=[3500,6000],depth_model='depthanythingv2_vitl')
        report(d/'config.json',cfg)
        event('inputs',dict(sha=sha(d/'inputs.json'),points=0,tracks=0))
        if a.until=='source':
            return
        repo = a.repo.resolve(strict=True)
        need(V in repo.parents and not any(ch.isspace() for ch in str(repo)), 'official repo')
        env = dict(os.environ,GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                   PYTHONHASHSEED='601',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                   GRADIO_ANALYTICS_ENABLED='False',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                   PYTHONPATH=os.pathsep.join([str(repo),str(repo/'2d-gaussian-splatting'),os.getenv('PYTHONPATH','')]))
        for k in ('HOME','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME','HF_HOME','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR'):
            f = root/'mt5tmp'/d.name[-13:] if k=='TMPDIR' else d/'cache'/k
            need(f.resolve()==f and root in f.parents,'cache path')
            f.mkdir(exist_ok=True,parents=True)
            env[k] = str(f)
        env.update(TMP=env['TMPDIR'],TEMP=env['TMPDIR'])
        official = upstream(repo,env)
        report(d/'upstream.json',official)
        sfm,model,mesh = [str(d/k) for k in ('sfm','model','mesh')]
        args = dict(sfm=['--source_path',str(d/'source'),'--output_path',sfm,'--config',a.mode],
                    align=['--source_path',sfm,'--mast3r_scene',sfm,'--output_path',sfm],
                    refine=['--mast3r_scene',sfm,'--output_path',model],
                    mesh=['--mast3r_scene',sfm,'--model_path',model,'--output_path',mesh,'--interpolate_views'])
        files = {}
        timing = {}
        for stage,wrapper in SCRIPTS.items():
            cmd = [str(repo/'scripts'/(wrapper+'.py')),*args[stage]]
            entry = stage_run(d,repo,env,stage,cmd,receipt,event,a.zero_compat)
            files.update(entry['files'])
            timing[stage] = entry['seconds']
            if stage==a.until and stage!='mesh':
                return
        need(receipt==prepare(d,inp,meta,posed),'original inputs changed')
        world = mesh_stats(d/MESH)
        if not posed:
            world['coordinates'] = 'unposed MASt3R estimate, arbitrary origin, orientation and scale'
        need(world['sha']==files[MESH],'mesh changed')
        event('verified_world',world)
        for name in ['inputs.json','config.json','upstream.json','events.jsonl',*[s+'.json' for s in SCRIPTS]]:
            files[name]=sha(d/name)
        report(d/'complete.json',dict(config=cfg,world=world,files=files,stage_seconds=timing,
               zero_compat=any(k.endswith('/zero.json') for k in files),
               seconds=sum(timing.values()),timing='sum of four official subprocess stages, excluding adapter checks and I/O',
               last_invocation_seconds=time.monotonic()-start,visible_devices=env.get('CUDA_VISIBLE_DEVICES')))
        print('DONE185_MATCHA',d,sha(d/'complete.json'),timing,flush=True)
    except BaseException:
        with (d/f'failure-{time.time_ns()}.log').open('x') as f:
            traceback.print_exc(file=f)
        event('failure',str(sys.exc_info()[1]))
        raise


if __name__=='__main__':
    main()
