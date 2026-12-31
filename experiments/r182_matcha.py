"""Ten calibrated TNT inputs for upstream MAtCha. No full-SfM tracks, points or target views."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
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
NAMES = [f'{i:06d}.png' for i in range(10)]
OUTPUTS = dict(sfm=['sfm/cameras.json', 'sfm/points.ply',
                    *['sfm/sparse/0/'+i+'.bin' for i in ('cameras','images','points3D')],
                    *['sfm/images/'+i for i in NAMES],
                    *[f'sfm/pointmaps/{i:06d}.json' for i in range(10)]],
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


def prepare(d, inp, meta):
    scene = meta['scene']
    n = SCENES[scene]
    photos = meta['photos']
    need(meta['convention']=='colmap' and meta['extrinsic']=='world_to_camera','camera convention')
    need([p['name'] for p in photos]==[f'{i+1:06d}.jpg' for i in range(0,n,n//9)]
         and len(photos)==10, 'ten frozen frames in stride order required')
    src = d/'source'
    sparse = src/'sparse/0'
    for folder in (sparse,src/'images'):
        need(folder.resolve()==folder, 'redirected input folder')
        folder.mkdir(exist_ok=True,parents=True)
    cams = bytearray(struct.pack('<Q',10))
    poses = cams.copy()
    rows = []
    for i,(p,name) in enumerate(zip(photos,NAMES)):
        need(p['file']=='images/'+p['name'], 'image path')
        img = inp.parent/p['file']
        need(img.resolve()==img and sha(img)==p['sha256'],'input hash or path '+str(img))
        w,h = p['width'],p['height']
        out = src/'images'/name
        need(not out.is_symlink(),'source link')
        with Image.open(img) as image:
            need(image.size==(w,h) and image.getexif().get(274,1)==1,'image shape or EXIF')
            rgb = image.convert('RGB')
            if not out.exists():
                rgb.save(out,compress_level=1)
            with Image.open(out) as check:
                need(np.array_equal(np.asarray(rgb),np.asarray(check)), 'source pixels changed')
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
    return dict(input=str(inp),input_sha256=sha(inp),scene=scene,cameras=rows,gauge={'scale':1.0},
                input_points=0,input_tracks=0,geometry='original input COLMAP',source={k:sha(src/k) for k in expected})


def upstream(repo,env):
    def git(*argv):
        return subprocess.check_output(['git','-c','safe.directory='+str(repo),*argv],
                                       cwd=repo,env=env,text=True).strip()
    need(git('rev-parse','HEAD')==OFFICIAL and not git('status','--porcelain','--untracked-files=no'),
         'official commit or working tree mismatch')
    files = [MA+'.pth',DA,MA+'_retrieval_trainingfree.pth',MA+'_retrieval_codebook.pkl',
             *['scripts/'+f+'.py' for f in SCRIPTS.values()],
             'configs/mast3r/posed.yaml','configs/charts_alignment/default.yaml',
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
    if stage=='sfm' and not {'--use_all_images','--use_calibrated_poses','--fix_rotation',
        '--fix_translation','--fix_focal','--fix_principal_point','--align_camera_locations'}<=set(argv):
        raise ValueError(cmd)
    if stage=='refine':
        if argv[argv.index('--iterations')+1]!='7000' or argv[argv.index('--densify_until_iter')+1]!='3500' or '--use_mip_filter' not in argv:
            raise ValueError(cmd)
        argv.extend(['--checkpoint_iterations','3500','6000'])
    if stage=='mesh' and (argv[argv.index('--iteration')+1]!='7000' or '--interpolate_cameras' not in argv):
        raise ValueError(cmd)
    print('ACTUAL182',json.dumps(argv),flush=True)
    with open('actual.json','x') as f: json.dump(argv,f)
    subprocess.run(argv,check=True)
    return 0
with patch.object(os,'system',call):
    runpy.run_path(sys.argv[0],run_name='__main__')
"""


def stage_run(d,repo,env,stage,cmd,receipt,event):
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
    if stage=='refine':
        files.extend(f'model/chkpnt{k}.pth' for k in (3500,6000))
    record = dict(command=cmd,log=str(log),seconds=seconds)
    if stage=='sfm':
        pos = json.loads((d/'sfm/cameras.json').read_bytes())
        need([Path(i).name for i in pos['filepaths']]==NAMES,'SfM ten frame names')
        expect = np.linalg.inv(np.array([p['original_w2c'] for p in receipt['cameras']]))
        got = np.array(pos['cams2world'])
        need(got.shape==(10,4,4) and abs(got-expect).max()<1.e-3,'SfM camera pose drift')
        record.update(max_pose_error=float(abs(got-expect).max()),processed_sizes=[])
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
                coordinates='original input COLMAP',sources=10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--repo',type=Path,default=V/'sparse-round2/job-911430/src/MAtCha-official')
    p.add_argument('--resume',type=Path,help='resume at the first unfinished stage')
    p.add_argument('--until',choices=['source',*SCRIPTS],default='mesh')
    a = p.parse_args()
    root = Path(os.environ['R'])
    inp = a.input/'input.json' if a.input.is_dir() else a.input
    need(root==V/'final-31184330' and root.resolve()==root and root in HERE.parents and
         root in inp.parents and inp.resolve()==inp and not any(ch.isspace() for ch in str(root)), 'workspace')
    meta = json.loads(inp.read_bytes())
    scene = meta['scene']
    need(scene in SCENES and inp in (root/'tnt'/scene/'input.json',root/'gof/tnt'/scene/'input.json'),'manifest')
    base = root/'out/R182-MAtCha'/scene
    d = a.resume or base/f'attempt-{time.time_ns()}'
    need(d.parent==base and d.resolve()==d and d.name.startswith('attempt-') and not (d/'complete.json').exists(),
         'new attempt or incomplete attempt required')
    if a.resume:
        need((d/'inputs.json').is_file(),'resume requires sealed inputs')
    else:
        d.mkdir(parents=True)
    print('ATTEMPT182_MATCHA',d,flush=True)
    start = time.monotonic()
    def event(action,detail):
        obj = dict(action=action,utc_ns=time.time_ns(),detail=detail,elapsed=time.monotonic()-start)
        with (d/'events.jsonl').open('a') as f:
            print(json.dumps(obj),file=f,flush=True)
        print('MATCHA182',action,detail,flush=True)
    try:
        receipt = prepare(d,inp,meta)
        report(d/'inputs.json',receipt)
        cfg = dict(scene=scene,dataset='Tanks and Temples',method='MAtCha',sources=10,N=10,
                   driver=sha(HERE),input_sha256=receipt['input_sha256'],posed=True,interpolate_views=True,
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
            f = d/'cache'/k
            f.mkdir(exist_ok=True,parents=True)
            env[k] = str(f)
        env.update(TMP=env['TMPDIR'],TEMP=env['TMPDIR'])
        official = upstream(repo,env)
        report(d/'upstream.json',official)
        sfm,model,mesh = [str(d/k) for k in ('sfm','model','mesh')]
        args = dict(sfm=['--source_path',str(d/'source'),'--output_path',sfm,'--config','posed'],
                    align=['--source_path',sfm,'--mast3r_scene',sfm,'--output_path',sfm],
                    refine=['--mast3r_scene',sfm,'--output_path',model],
                    mesh=['--mast3r_scene',sfm,'--model_path',model,'--output_path',mesh,'--interpolate_views'])
        files = {}
        timing = {}
        for stage,wrapper in SCRIPTS.items():
            cmd = [str(repo/'scripts'/(wrapper+'.py')),*args[stage]]
            entry = stage_run(d,repo,env,stage,cmd,receipt,event)
            files.update(entry['files'])
            timing[stage] = entry['seconds']
            if stage==a.until and stage!='mesh':
                return
        need(sha(inp)==receipt['input_sha256'] and all(sha(Path(p['file']))==p['sha256']
             for p in receipt['cameras']),'original inputs changed')
        world = mesh_stats(d/MESH)
        need(world['sha']==files[MESH],'mesh changed')
        event('verified_world',world)
        for name in ['inputs.json','config.json','upstream.json','events.jsonl',*[s+'.json' for s in SCRIPTS]]:
            files[name]=sha(d/name)
        report(d/'complete.json',dict(config=cfg,world=world,files=files,stage_seconds=timing,
               seconds=sum(timing.values()),timing='sum of four official subprocess stages, excluding adapter checks and I/O',
               last_invocation_seconds=time.monotonic()-start,visible_devices=env.get('CUDA_VISIBLE_DEVICES')))
        print('DONE182_MATCHA',d,sha(d/'complete.json'),timing,flush=True)
    except BaseException:
        with (d/f'failure-{time.time_ns()}.log').open('x') as f:
            traceback.print_exc(file=f)
        event('failure',str(sys.exc_info()[1]))
        raise


if __name__=='__main__':
    main()
