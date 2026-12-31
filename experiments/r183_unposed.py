"""MAtCha official unposed diagnostic on the same ten RGBs. No evaluation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from PIL import Image
import r182_matcha as M
from r182_matcha import V, need, sha, report, NAMES


def prepare(root, d, scene):
    candidates = sorted((root/'out/R182-MAtCha'/scene).glob('attempt-*/complete.json'))
    need(len(candidates)==1, 'expected one sealed posed run')
    done = candidates[0]
    old = done.parent
    need(done.resolve()==done, 'redirected run')
    c = json.loads(done.read_bytes())
    need(c['config']['posed'] and c['config']['scene']==scene and
         sha(old/'inputs.json')==c['files']['inputs.json'], 'source seal')
    prior = json.loads((old/'inputs.json').read_bytes())
    src = d/'source'
    need(src.resolve()==src, 'source path')
    src.mkdir(exist_ok=True)
    photos = []
    for name in NAMES:
        key = 'images/'+name
        p, q = old/'source'/key, src/name
        digest = prior['source'][key]
        need(p.resolve()==p and sha(p)==digest and not q.is_symlink(), 'input changed')
        if not q.exists():
            shutil.copyfile(p,q)
        need(sha(q)==digest, 'copy differs')
        photos.append(dict(name=name,sha256=digest))
    need(sorted(p.name for p in src.iterdir())==NAMES, 'RGB files only')
    return dict(scene=scene,photos=photos,posed_attempt=str(old),posed_complete_sha256=sha(done),
                input_sha256=prior['input_sha256'],input_tracks=0,input_calibration=False)


def sfm(d, repo, env, cmd, event):
    proof = d/'sfm.json'
    if proof.exists():
        rec = json.loads(proof.read_bytes())
        need(rec['command']==cmd and all(sha(d/k)==h for k,h in rec['files'].items()), 'sfm seal')
        return rec
    wd = d/'work'/('sfm-%d'%time.time_ns())
    wd.mkdir(parents=True)
    for k in ('scripts','configs','mast3r','Depth-Anything-V2','matcha','2d-gaussian-splatting'):
        need(V in (repo/k).resolve(strict=True).parents,'dependency')
        (wd/k).symlink_to(repo/k,target_is_directory=True)
    # Official unposed fixes the principal point at image center without a K file.
    guard = """    if stage=='sfm':
        forbidden={'--fix_focal','--fix_rotation','--fix_translation','--use_calibrated_poses',
                   '--align_camera_locations','--randomize_images','--image_idx'}
        if forbidden.intersection(argv) or not {'--use_all_images','--fix_principal_point'}<=set(argv):
            raise ValueError(cmd)
        if argv[argv.index('--n_images')+1]!='-1' or argv[argv.index('--scene_path')+1]!=sys.argv[2]:
            raise ValueError(cmd)
"""
    run = M.RUN[:M.RUN.index("    if stage=='sfm'")]+guard+M.RUN[M.RUN.index("    if stage=='refine'"):]
    log = wd/'stage.log'
    event('start',dict(stage='sfm',command=cmd,log=str(log)))
    start = time.monotonic()
    with log.open('xb') as f:
        subprocess.run([sys.executable,'-Bu','-c',run,'sfm',*cmd],cwd=wd,env=env,
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    seconds = time.monotonic()-start
    pos = json.loads((d/'sfm/cameras.json').read_bytes())
    need([Path(i).name for i in pos['filepaths']]==NAMES,'ten input names')
    cams = np.asarray(pos['cams2world'],dtype=float)
    need(cams.shape==(10,4,4) and np.isfinite(cams).all() and
         (np.linalg.det(cams[:,:3,:3])>0).all() and np.ptp(cams[:,:3,3],axis=0).max()>0,'camera output')
    files = M.OUTPUTS['sfm']+[str(p.relative_to(d)) for p in (log,wd/'actual.json')]
    need(all((d/k).resolve()==d/k and (d/k).stat().st_size>0 for k in files),'SfM files')
    rec = dict(command=cmd,log=str(log),seconds=seconds,files={k:sha(d/k) for k in files})
    report(proof,rec)
    event('completed',dict(stage='sfm',seconds=seconds,receipt=sha(proof)))
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=M.SCENES)
    p.add_argument('--repo',type=Path,default=V/'sparse-round2/job-911430/src/MAtCha-official')
    p.add_argument('--resume',type=Path)
    p.add_argument('--until',choices=['source',*M.SCRIPTS],default='mesh')
    a = p.parse_args()
    root = Path(os.environ['R'])
    need(root==V/'final-31184330' and root.resolve()==root and root in M.HERE.parents,'workspace')
    base = root/'protocol183/unposed'/a.scene
    d = base/(a.resume or ('attempt-%d'%time.time_ns()))
    need(d.resolve()==d and d.parent==base and d.name.startswith('attempt-') and
         not (d/'complete.json').exists(),'attempt path')
    if a.resume:
        need((d/'inputs.json').is_file(),'resume requires inputs')
    else:
        d.mkdir(parents=True)
    print('ATTEMPT183_UNPOSED',d,flush=True)
    def event(action,detail):
        with (d/'events.jsonl').open('a') as f:
            print(json.dumps(dict(utc_ns=time.time_ns(),action=action,detail=detail)),file=f)
        print('UNPOSED183',action,detail,flush=True)
    try:
        rec = prepare(root,d,a.scene)
        report(d/'inputs.json',rec)
        cfg = dict(scene=a.scene,method='MAtCha',N=10,posed=False,centered_principal_point=True,
                   refinement_steps=7000,interpolate_views=True,driver=sha(Path(__file__)),adapter=sha(M.HERE))
        report(d/'config.json',cfg)
        if a.until=='source':
            return
        repo = a.repo.resolve(strict=True)
        need(V in repo.parents,'official repo')
        env = dict(os.environ,GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                   PYTHONHASHSEED='601',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                   GRADIO_ANALYTICS_ENABLED='False',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                   PYTHONPATH=os.pathsep.join([str(repo),str(repo/'2d-gaussian-splatting'),os.getenv('PYTHONPATH','')]))
        for k in ('HOME','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME','HF_HOME','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR'):
            f = root/'utmp'/d.name[-10:] if k=='TMPDIR' else d/'cache'/k
            need(f.resolve()==f and root in f.parents,'cache path')
            f.mkdir(exist_ok=True,parents=True)
            env[k] = str(f)
        env.update(TMP=env['TMPDIR'],TEMP=env['TMPDIR'])
        official = M.upstream(repo,env)
        k = 'configs/mast3r/unposed.yaml'
        official['files'][k] = sha(repo/k)
        report(d/'upstream.json',official)
        scene,model,mesh = [str(d/k) for k in ('sfm','model','mesh')]
        args = dict(sfm=['--source_path',str(d/'source'),'--output_path',scene,'--config','unposed'],
                    align=['--source_path',scene,'--mast3r_scene',scene,'--output_path',scene],
                    refine=['--mast3r_scene',scene,'--output_path',model],
                    mesh=['--mast3r_scene',scene,'--model_path',model,'--output_path',mesh,'--interpolate_views'])
        files,timing = {},{}
        for stage,wrapper in M.SCRIPTS.items():
            cmd = [str(repo/'scripts'/(wrapper+'.py')),*args[stage]]
            entry = (sfm(d,repo,env,cmd,event) if stage=='sfm' else
                     M.stage_run(d,repo,env,stage,cmd,rec,event))
            files.update(entry['files'])
            timing[stage] = entry['seconds']
            if stage==a.until and stage!='mesh':
                return
        need(prepare(root,d,a.scene)==rec,'inputs changed')
        world = M.mesh_stats(d/M.MESH)
        world['coordinates'] = 'unposed MASt3R estimate, arbitrary origin, orientation and scale'
        for k in ['inputs','config','upstream',*M.SCRIPTS]:
            files[k+'.json']=sha(d/(k+'.json'))
        report(d/'complete.json',dict(config=cfg,world=world,files=files,stage_seconds=timing,seconds=sum(timing.values())))
        print('DONE183_UNPOSED',d,sha(d/'complete.json'),flush=True)
    except BaseException:
        with (d/('failure-%d.log'%time.time_ns())).open('x') as f:
            traceback.print_exc(file=f)
        raise


if __name__=='__main__':
    main()
