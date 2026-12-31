"""Resume the frozen R181 DTU five-source protocol on the eleven non-development scenes.
From the launch helper: launch 0 "$R/r181_next.py"; launch 1 "$R/r181_next.py"
The two processes take different scans via non-blocking per-scan locks. No GPU is reserved by this script.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).absolute()
V = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
SCANS = (55,63,65,69,83,97,105,110,114,118,122)
SOURCE = [22,25,28,4,38]
TEST = [1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47]
PINS = {
    'inputs3.py':'a309538aafa1cac0e71e05301a67034603371325787a9c97b15370f5ca720a5c',
    'joint39.py':'64583dd9302454f620e1a17c346977e20abb29a103d86e01c75c77c3e10a2d08',
    'scorefix.py':'c2df9b4e496c843216222efb10ca45e34b7f1806fd1a365b5a3bd4d6b900d5b4',
    'r177_sh.py':'34907fb985864b1f1e6e5c41b0bb96c6426f2a0ccdd50c81bf831dbe87709058',
    'r181_schedule.json':'efbcb85b1bd87ab778f5302412da4f775fcccd54d1be5f32495c76c6c7726f78',
    'out/views177/sealed.json':'bf60dd7f826d0695f5b20e6ea01f88076e26631a8e712c488480a98198ad2389',
}
JOINT = PINS['joint39.py']
SCORE = PINS['scorefix.py']


def need(x,msg):
    if not x:
        raise ValueError(str(msg))


def inside(root,p):
    need(root in p.parents and p.resolve()==p and '..' not in p.parts, p)
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check(root,p,pin):
    need(sha(inside(root,p))==pin,('checksum mismatch',p))


def contract(r):
    for name,h in PINS.items():
        check(r,r/name,h)
    import joint39 as joint
    for name,h in joint.PINS.items():
        check(r,r/(name+'.py'),h)
    bank = json.loads(read(r/'r181_schedule.json')['catalog'])
    seal = read(r/'out/views177/sealed.json')
    check(r,r/'out/views177/views.json',seal['views'])
    need(bank['excluded']==TEST and not set(TEST).intersection(SOURCE),'held-out list')
    return bank['scans'],seal


def inputs(r,n,bank,seal):
    ready = inside(r,r/'logs'/f'ready-5-scan{n}.json')
    row = bank[str(n)]
    pins = [row['images'][str(i)]['sha256'] for i in SOURCE]
    info = read(ready)
    need(info['scan']==n and info['cameras']==SOURCE and info['images']==pins and
         info['graph']==PINS['out/views177/sealed.json'] and info['calibration']==row['camera_sha256'],
         ('source manifest',n))
    check(r,r/f'data/small_overlap/scan{n}/cameras.npz',row['camera_sha256'])
    for i,pin in zip(SOURCE,pins):
        check(r,r/f'pile/native/scan{n}/image/{i:06d}.png',pin)
    key = f'scan{n}-n5.json'
    path = r/'out/views177'/key
    check(r,path,seal['graphs'][key])
    layout = read(path)
    plan = layout['nearest']
    need(not layout['invalid'] and not layout['requires_source_evidence'] and
         layout['cameras']==sorted(SOURCE) and len(plan['components'])==1 and not plan['missing'] and
         [plan['counts'][k] for k in ('directed','closed','basic')]==[10,14,22],('layout',n))
    return dict(layout=sha(path),neighbors=[[SOURCE.index(j) for j in plan['chosen'][str(i)]] for i in SOURCE],
                rgb=pins,ready=sha(ready))


def completed(r,n,ref):
    home = inside(r,r/f'out/R177/scan{n}-n5/nearest')
    seals = sorted(home.glob('attempt-*/complete.json'))
    if not seals:
        return None
    # A completed scan is never silently replaced or selected by its score.
    need(len(seals)==1,('ambiguous completed scans',seals))
    q = inside(r,seals[0])
    d = q.parent
    a = read(q)
    expected = dict(scan=n,N=5,sources=5,steps=300,variant='nearest',strategy='nearest',optics='Pile',
                    branch='sparse',third=False,fresh=True,size=[504,672],windows=[7,5],fraction=.70,
                    fit=[48,24],seed=601)
    need(a['config']==expected and a['release']['driver']==JOINT and a['points']==5*504*672,
         ('changed training protocol',d))
    files = a['files']
    for name in ('graph.json','motion.json','observations.json','optics.json','Pile/geometry.npz',
                 'Pile/angles.bin','Pile/field.json','Pile/median.npz','Pile/surface_all.ply'):
        need(name in files,('missing entry',name))
    for key,h in files.items():
        check(d,d/key,h)
    g = read(d/'graph.json')
    need(g['source']==SOURCE and g['layout']==ref['layout'] and g['input']['rgb']==ref['rgb'] and
         g['neighbors']==ref['neighbors'] and g['seal']==PINS['out/views177/sealed.json'],'source or layout drift')
    motion = read(d/'motion.json')
    evidence = read(d/'observations.json')
    optics = read(d/'optics.json')
    proof = a['proof']
    src = proof['mesh']['sources']
    need(motion['source']==evidence['source']==optics['source']==proof['fit']['cameras']==SOURCE and
         motion['steps']==300 and motion['parameters']==5040 and evidence['branch']=='sparse' and
         optics['points']==5*504*672 and proof['fit']['steps']==24 and
         proof['field_sha']==proof['mesh']['field']==files['Pile/field.json'] and
         proof['mesh']['all']['sha']==files['Pile/surface_all.ply'] and
         [entry['camera'] for entry in src]==SOURCE and
         all(min(a[k] for a in src)>0 and proof['mesh']['all'][k]==sum(a[k] for a in src)
             for k in ('faces','vertices')),('incomplete reconstruction',n))
    return dict(directory=str(d),seal=sha(q),mesh=files['Pile/surface_all.ply'],field=files['Pile/field.json'],
                seconds=a['seconds'],points=a['points'],allocated=a['peaks']['allocated'],
                bytes=sum((d/k).stat().st_size for k in files))


def score_dir(r,n,model):
    return inside(r,r/'scores'/SCORE[:12]/f'scan{n}-n5'/model['seal'][:12])


def scored(r,n,model):
    d = score_dir(r,n,model)
    done = d/'both-done.json'
    if not done.exists():
        return None
    hashes = read(inside(d,done))
    check(d,d/'plan.json',hashes['plan'])
    check(d,d/'both-score.csv',hashes['csv'])
    plan = read(d/'plan.json')
    need(plan['code']==SCORE and plan['source_pin']==model['seal'] and plan['scan']==n and
         plan['test']==TEST and plan['seed']==23 and plan['cameras']==SOURCE and plan['mesh_sources']==5 and
         plan['mesh']==str(Path(model['directory'])/'Pile/surface_all.ply'),'scoring protocol')
    with (d/'both-score.csv').open() as f:
        row, = csv.DictReader(f)
    need(row['mesh']==model['mesh'] and row['model']==model['field'] and int(row['scan'])==n and
         int(row['views'])==int(row['sources'])==5 and int(row['seed'])==23,'score target')
    view = d/f'views/scan{n}'
    check(d,view/'verified.json',row['held_sha'])
    v = read(view/'verified.json')
    need(v['request']['test']==TEST and v['request']['seal']==model['seal'],'held-out identity')
    for k,h in v['files'].items():
        check(view,view/k,h)
    geo = d/f'fixed23/scan{n}/K5'
    check(d,geo/'proof.json',row['proof_sha'])
    p = read(geo/'proof.json')
    check(d,geo/'verified.json',p['verified'])
    check(d,geo/'request.json',p['request'])
    for k in ('metrics.json','dtueval-trace.json'):
        check(d,geo/'output'/k,p['out'][k])
    fields = ('keep','d2s_keep','s2d_keep','F1','F5','cap20','fg_psnr','whole_psnr','fg_ssim',
              'whole_ssim','whole_hit1','whole_hit5','whole_L20','whole_miss_rate')
    summary = {k:float(row[k]) for k in fields}
    need(all(math.isfinite(x) for x in summary.values()),'non-finite metric')
    return dict(directory=str(d),digest=hashes['csv'],**summary)


def job(r,run,n,mode,attempt,event):
    log = run/f'scan{n}-{mode}.log'
    build = mode=='build'
    script = 'joint39.py' if build else 'scorefix.py'
    check(r,r/script,PINS[script])
    argv = [sys.executable,'-Bu',str(r/script),str(n),'5']
    env = os.environ.copy()
    if build:
        argv.extend(['--strategy','nearest'])
    else:
        argv.extend(['--mode',mode,'--attempt',attempt])
        env['TRIVIEW_DATA'] = str(r/'data/small_overlap')
    event('start',n,argv=argv,log=str(log),free_gib=round(shutil.disk_usage(r).free/2**30,1))
    with log.open('xb') as f:
        status = subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    if status:
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-2048))
            event('error',n,mode=mode,status=status,tail=f.read().decode(errors='replace'))
        raise RuntimeError((mode,status,str(log)))


def main():
    import fcntl
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--action',choices=['audit','build','score','both'],default='both')
    cli.add_argument('--scans',type=int,nargs='+',choices=SCANS,default=list(SCANS))
    cli.add_argument('--wait-seconds',type=int,default=0,help='optional wait for concurrent inputs3.py')
    a = cli.parse_args()
    r = Path(os.environ['R'])
    gpu = os.getenv('CUDA_VISIBLE_DEVICES','')
    need(len(a.scans)==len(set(a.scans)) and 0<=a.wait_seconds<=180,'arguments')
    need(__debug__ and Path(os.environ['V'])==V and r==V/'final-31184330' and r.resolve()==r and
         HERE.parent==r and Path(os.environ['J'])==V/'sparse-round48/job-26122025','workspace')
    need(a.action=='audit' or gpu in ('0','1'),'A100 worker slot')
    bank,seal = contract(r)
    folder = inside(r,r/'logs/next181')
    run = folder/f'worker-{time.time_ns()}-{os.getpid()}'
    run.mkdir(parents=True)
    def event(label,n,**extra):
        msg = dict(action=label,scan=n,gpu=gpu,time_ns=time.time_ns(),**extra)
        with (run/'events.jsonl').open('a') as f:
            print(json.dumps(msg,allow_nan=False),file=f,flush=True)
        print('NEXT181',json.dumps(msg,allow_nan=False),flush=True)
    event('queue',None,worker=str(run),task=a.action,scans=a.scans,code=sha(HERE),pins=PINS)
    pending = list(a.scans)
    passed,failed,locked = [],[],[]
    idle = time.monotonic()
    while pending:
        for n in pending[:]:
            if not (r/f'logs/ready-5-scan{n}.json').exists():
                continue
            pending.remove(n)
            with inside(r,folder/f'scan{n}.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    locked.append(n)
                    event('assigned_elsewhere',n)
                    continue
                try:
                    ref = inputs(r,n,bank,seal)
                    model = completed(r,n,ref)
                    if a.action=='audit':
                        event('audit',n,input=ref,model=model,score=scored(r,n,model) if model else None)
                    else:
                        if not model and a.action in ('build','both'):
                            job(r,run,n,'build',None,event)
                            model = completed(r,n,ref)
                        need(model,('no sealed reconstruction',n))
                        event('sealed',n,model=model)
                        if a.action in ('score','both'):
                            score = scored(r,n,model)
                            if not score:
                                job(r,run,n,'both',model['directory'],event)
                                score = scored(r,n,model)
                            need(score,'missing both-done.json')
                            event('result',n,score=score)
                    passed.append(n)
                except Exception:
                    failed.append(n)
                    event('failed',n,reason=traceback.format_exc())
                idle = time.monotonic()
        if not pending or time.monotonic()-idle>=a.wait_seconds:
            break
        time.sleep(2)
    event('summary',None,verified=passed,failed=failed,assigned_elsewhere=locked,missing_inputs=pending)
    if failed or pending:
        sys.exit(1)


if __name__=='__main__':
    main()
