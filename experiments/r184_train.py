"""DTU three-view FatesGS, 13 new scenes. Rerun the same command to resume.

  python -Bu r184_train.py --wait-depth --min-free-gib 3 --reserve-gib .5
  python -Bu r184_train.py --gpu 0 --scans 37 69 --until mesh
  python -Bu r184_train.py --score-only --scans 37 --score-script /.../r181_fscore.py

With no --gpu, distribute --scans in input order to four fixed queues.
With --gpu, process all selected scenes on that GPU. Scoring is serialized
on CPU while the next scene trains. No automatic cleanup or alternate mesh.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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

HERE = Path(__file__).absolute()
BASE = Path('/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab')
SCANS = (37,55,63,65,69,83,97,105,106,110,114,118,122)
STEPS = (3000,7000,12000)
ADAPTER = '8898e45c0fa8c1a70cf32801f2d24a40aa0f0aceda570073c7bd133a31e182bb'
ADAPTER110 = 'f32035caecd214354291a48170e1b227d2029a751d465b059e7f96913e7ec734'
PREDICT = '195feeb9070372957aace3d4c134a471293ef73bb1cc3e6e0f00f49e7d1d8867'
SCORE = 'ab3ae28d36653c138e5fda623dcbd37d5203a235c3013cd115f68baeb531a752'
UPSTREAM = {
    'train.py':'1110f26dc0238ee8275274ca236bf597927672df',
    'render.py':'2133eea10adf3603d0a84ff4dccf6a2a93855466',
    'utils/mesh_utils.py':'37bf6df27441b673a6dc6d4f046f31d4d74273d1',
    'scene/gaussian_model.py':'ef56e0b6479ad88c5de3f05f18db820c32d5ae97',
    'scene/dataset_readers.py':'d8b95be4ef0fa9b3f3a2eed5e7a55d802f79f470',
    'arguments/__init__.py':'5808ee3f8695899727fefd1410c27a5b64c9bafd',
    'utils/vismvsnet.pt':'56b317914af0a8c7a2b621c0a72cb77ee22dfd37'}
CLOUD = 'point_cloud/iteration_15000/point_cloud.ply'
FIT = [CLOUD,'cfg_args','input.ply','cameras.json','chkpnt7000.pth','chkpnt12000.pth']
MESH = ['train/ours_15000/fuse.ply','train/ours_15000/fuse_post.ply']


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root, p):
    need(root in p.parents and p.resolve()==p and not p.is_symlink(), p)
    return p


def sha(p, git=False):
    need(p.is_file() and p.resolve()==p and p.stat().st_size>0, p)
    h = hashlib.sha1(('blob '+str(p.stat().st_size)+'\0').encode()) if git else hashlib.sha256()
    with p.open('rb') as fp:
        for b in iter(lambda:fp.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    need(p.is_file() and p.resolve()==p,p)
    return json.loads(p.read_bytes())


def seal(path, obj):
    need(path.resolve()==path,path)
    if not path.exists():
        tmp = path.with_name(path.name+'.'+str(time.time_ns())+'.tmp')
        with tmp.open('x') as f:
            json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp,path)
        tmp.unlink()
    need(read(path)==obj,('drift',path))


@contextmanager
def lock(path):
    import fcntl
    need(path.resolve()==path,path)
    with path.open('ab') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield f.fileno()


def event(d, kind, **kw):
    row = dict(ns=time.time_ns(),stage=kind,**kw)
    line = json.dumps(row,sort_keys=True,allow_nan=False)
    with (d/'events.jsonl').open('a') as f:
        f.write(line+'\n')
        f.flush()
        os.fsync(f.fileno())
    print('R184',d.name,line,flush=True)


def adapter(c,n):
    return c.adapter110_sha if n == 110 else c.adapter_sha


def inputs(c,n):
    rec=c.r/f'fates/records/scan{n}.json'
    a=read(rec)
    proof=sha(c.r/'models/marigold-10-f4fc453d7/source-proof.json')
    need(a['script']==adapter(c,n) and a['source_order']==[22,25,28] and a['scan']==n
         and a['audit_sha256']==sha(c.r/f'fates/audit184/scan{n}.json')
         and len(a['sources'])==len(a['inputs'])==8,'input provenance')
    src=c.r/f'fates/scan{n}'
    for base,key in ((src,'inputs'),(c.j/f'data/small_overlap/scan{n}','sources')):
        for k,h in a[key].items():
            need(sha(safe(base,base/k))==h,('changed RGB or geometry',n,k))
    priors=[]
    for i,v in enumerate(a['source_order']):
        root=c.r/f'fates/marigold/scan{n}/view{v}'
        req,done=read(root/'request.json'),read(root/'complete.json')
        depth=sha(src/f'depth_npy/{i:04d}_pred.npy')
        need(req['scene']==n and req['camera']==v and req['script']==c.predict_sha
             and req['photo']==a['inputs'][f'images/{i:04d}.png'] and req['proof']==proof
             and req['adapter']==a['script'] and done['request']==sha(root/'request.json')
             and done['depth']==depth and len(done['draws'])==4,'prior provenance')
        priors.append(sha(root/'complete.json'))
    return dict(scan=n,input=sha(rec),priors=priors,upstream=c.upstream,iterations=15000,
                resolution=2,checkpoints=list(STEPS),adapter=adapter(c,n),predict=c.predict_sha)


def command(c,d,label,argv,gpu,locks):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
             PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             WANDB_MODE='disabled',MPLBACKEND='Agg')
    for k in ('HOME','TMPDIR','XDG_CACHE_HOME','XDG_CONFIG_HOME','CUDA_CACHE_PATH',
              'HF_HOME','TORCH_HOME','MPLCONFIGDIR','TORCH_EXTENSIONS_DIR'):
        p=safe(c.r,c.base/'runtime'/k)
        p.mkdir(parents=True,exist_ok=True)
        env[k]=str(p)
    env['TMP']=env['TEMP']=env['TMPDIR']
    if gpu is None and c.score_pythonpath:
        env['PYTHONPATH']=c.score_pythonpath
    cmd=list(map(str,argv))
    out=d/f'{label}-{time.time_ns()}.log'
    event(d,'start',action=label,gpu=gpu,command=cmd,log=str(out))
    start=time.monotonic()
    with out.open('xb') as stream:
        proc=subprocess.run(cmd,cwd=c.repo if gpu is not None else c.base,env=env,
                            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                            pass_fds=locks)
    event(d,'end',action=label,rc=proc.returncode,log=str(out),sha=sha(out) if out.stat().st_size else None,
          elapsed=time.monotonic()-start)
    proc.check_returncode()
    return out


def checkpoint(model):
    # A restart must leave both required intermediate checkpoints intact.
    last=None
    for step in STEPS:
        p=safe(model,model/f'chkpnt{step}.pth')
        try:
            if not p.is_file():
                if step==3000:
                    continue
                break
            with zipfile.ZipFile(p) as z:
                if not any(k.endswith('/data.pkl') for k in z.namelist()) or z.testzip() is not None:
                    break
            last=p
        except (OSError,EOFError,zipfile.BadZipFile):
            break
    return last


def artifacts(model, keys):
    return {k:sha(safe(model,model/k)) for k in keys}


def free(c):
    avail=shutil.disk_usage(c.r).free
    need(avail>=c.min_free_gib*(1<<30),('low space',avail,c.min_free_gib))
    return avail


def train(c,n,d,gpu,locks):
    model=safe(c.r,c.r/f'full{n}')
    req=d/'request.json'
    if model.exists():
        need(req.is_file(),('unowned model directory',model))
    while not all((c.r/f'fates/marigold/scan{n}/view{v}/complete.json').is_file() for v in (22,25,28)):
        need(c.wait_depth,('incomplete depth',n))
        time.sleep(6)
    signature=inputs(c,n)
    seal(req,signature)
    args=['-s',c.r/f'fates/scan{n}','-m',model,'-r','2']
    fit=d/'training.json'
    mesh=d/'mesh.json'
    if not fit.exists():
        need(not c.score_only and not mesh.exists(),('training required',n))
        event(d,'preflight',free=free(c),gpu=gpu)
        argv=[sys.executable,'-Bu','train.py',*args,'--port',c.port+gpu,
              '--iterations',15000,'--checkpoint_iterations',*STEPS]
        cp=checkpoint(model)
        if cp:
            event(d,'resume',checkpoint=str(cp),sha=sha(cp),
                  note='official optimizer restore restarts the random and camera streams')
            argv+=['--start_checkpoint',cp]
        log=command(c,d,'train',argv,gpu,locks)
        raw=log.read_text(errors='replace')
        need('Training complete.' in raw and '[ITER 15000] Saving Gaussians' in raw and
             not re.search(r'Loss=[+-]?(?:nan|inf)',raw,re.I),'invalid training log')
        seal(fit,dict(files=artifacts(model,FIT),log=str(log),sha=sha(log)))
    else:
        rec=read(fit)
        need(artifacts(model,FIT)==rec['files'] and sha(Path(rec['log']))==rec['sha'],'fit drift')
    if c.until=='train':
        return
    if not mesh.exists():
        need(not c.score_only,('mesh required',n))
        free(c)
        log=command(c,d,'mesh',[sys.executable,'-Bu','render.py',*args,'--iteration',15000,
                               '--skip_train','--skip_test'],gpu,locks)
        need('mesh post processed saved at' in log.read_text(errors='replace'),'mesh export')
        seal(mesh,dict(files=artifacts(model,MESH),log=str(log),sha=sha(log)))
    else:
        rec=read(mesh)
        need(artifacts(model,MESH)==rec['files'] and sha(Path(rec['log']))==rec['sha'],'mesh drift')
    need(inputs(c,n)==signature,'source drift')
    event(d,'mesh_ready',post=read(mesh)['files'][MESH[1]])


def score(c,n,d):
    with lock(d/'writer.lock') as fd:
        log=command(c,d,'score',[c.score_python,'-Bu',c.score_script,'run','--wait','--scans',n,
                '--adapter-sha',adapter(c,n),'--predict-sha',c.predict_sha,'--limit-gib',c.limit_gib,
                '--reserve-gib',c.reserve_gib],None,(fd,))
        rows=[s for s in log.read_text(errors='replace').splitlines()
              if s.startswith('FATES_SCORE_VERIFIED '+str(n)+' ')]
        need(len(rows)==1,'missing score')
        cp=c.r/f'out/R181/FatesGS/scan{n}/complete.json'
        event(d,'verified',receipt=str(cp),sha=sha(cp),result=rows[0])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scans',nargs='+',type=int,choices=SCANS,default=list(SCANS))
    p.add_argument('--gpu',type=int,choices=range(4))
    p.add_argument('--port',type=int,default=6180)
    p.add_argument('--min-free-gib',type=float,default=3.)
    p.add_argument('--reserve-gib',type=float,default=.5)
    p.add_argument('--limit-gib',type=float,default=16.)
    p.add_argument('--wait-depth',action='store_true')
    p.add_argument('--until',choices=('train','mesh','score'),default='score')
    p.add_argument('--score-only',action='store_true')
    p.add_argument('--score-script',type=Path,default=HERE.with_name('r181_fscore.py'))
    p.add_argument('--score-python',default=sys.executable)
    p.add_argument('--score-pythonpath',default=os.getenv('R184_SCORE_PYTHONPATH'))
    p.add_argument('--adapter-sha',default=ADAPTER)
    p.add_argument('--adapter110-sha',default=ADAPTER110)
    p.add_argument('--predict-sha',default=PREDICT)
    c=p.parse_args()
    need(len(c.scans)==len(set(c.scans)) and c.min_free_gib>0 and 0<c.reserve_gib<=1024
         and 0<c.limit_gib<=64 and 1024<=c.port<=65532 and (not c.score_only or c.until=='score'),
         'arguments')
    c.j,c.r=(Path(os.environ[k]) for k in ('J','R'))
    need(os.environ['V']==str(BASE) and c.j==BASE/'r173-2915348' and c.r==BASE/'final-31184735'
         and (c.j in HERE.parents or c.r in HERE.parents) and safe(BASE,HERE).is_file(),'workspace')
    c.repo=safe(c.r,c.r/'FatesGS')
    c.upstream={k:sha(c.repo/k,True) for k in UPSTREAM}
    need(c.upstream==UPSTREAM,'upstream drift')
    c.upstream['utils/general_utils.py']=sha(c.repo/'utils/general_utils.py',True)
    if c.until=='score':
        need(sha(safe(BASE,c.score_script))==SCORE,'scorer SHA')
    c.base=safe(c.r,c.r/'r184')
    c.base.mkdir(exist_ok=True)
    queues={i:c.scans[i::4] for i in range(4)} if c.gpu is None else {c.gpu:c.scans}
    print('R184_QUEUES',queues,'driver',sha(HERE),'available',shutil.disk_usage(c.r).free,flush=True)
    failures=[]
    def runstage(fn,n,d,*extra):
        try:
            fn(c,n,d,*extra)
            return True
        except Exception:
            failures.append((fn.__name__,n))
            event(d,'failure',job=fn.__name__,error=traceback.format_exc())
            return False
    def worker(g,scans,pool):
        if not scans:
            return
        with lock(c.base/(('verify' if c.score_only else 'gpu')+str(g)+'.lock')) as dev:
            for n in scans:
                d=safe(c.base,c.base/f'scan{n}')
                d.mkdir(exist_ok=True)
                with lock(d/'writer.lock') as fd:
                    ok=runstage(train,n,d,g,(dev,fd))
                if ok and c.until=='score':
                    pool.submit(runstage,score,n,d)
    with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(4) as cards:
        jobs=[cards.submit(worker,g,q,pool) for g,q in queues.items()]
        for job in jobs:
            job.result()
    need(not failures,failures)
    print('R184_COMPLETE',c.until,c.scans,flush=True)


if __name__=='__main__':
    main()
