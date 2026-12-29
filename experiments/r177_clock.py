"""Supplementary isolated R177 timing, 2026-12-29 22:14 registration.

plan   --batch isolated1
run    --batch isolated1 --node-exclusive --v100-io unknown
verify --batch isolated1

Export CLOCK177_SHA, RUN177, RUN177_SHA, REG177, BENCH176 and the original
Pile environment. No evaluator, reuse of predictions or quality selection.
"""
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).absolute()
RUN = '470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537'
BENCH = '04a358ff3d604de0cf9099b92d0db935fc11a6c9dfb0f80c386cf161469ca957'
REG = 'dbe0ae3a634f9e024fedea45e878fb92ee4d9f482d16babee149fed9cb17a7f7'
# The Linux graph seal includes platform-dependent optical-axis calculations.
# Both inventories and all 45 discrete graph schedules matched independently.
VIEWS = ('b126903bf5f826d0bb873d3ca97cfb57aa3f283af45ae617cf400f28d7f08760'
         if os.name=='nt' else '2c0e275aa9b93e7746ff917d36dce54e5f25be8e4da0443f9df0765f60ea5272')
LOCKS = ('r173.lock','dtu-score.lock')
DEV = (24,37,40,106)
FIRST = dict(zip(DEV,(32.3830,30.9367,31.2717,32.5212)))
STAGES = ('setup','weights','input','front','motion','measure_and_solve','compatibility',
          'checkpoint','graph','extinction','geometry_checks','optics','appearance_mesh','verified','finish')


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(root,name):
    q = json.loads(safe(root,root/name).read_bytes())
    json.dumps(q,allow_nan=False)
    return q


def module(j,name,pin):
    p = safe(j,Path(os.environ[name]))
    b = p.read_bytes()
    need(hashlib.sha256(b).hexdigest()==pin,name)
    m = ModuleType(p.stem)
    m.__file__ = str(p)
    exec(compile(b,str(p),'exec'),vars(m))
    return m


def context(batch,worker=False):
    v,j = Path(os.environ['V']),Path(os.environ['J'])
    need(__debug__ and j.parent==v and v.name=='VRLab' and v.resolve()==v and safe(v,j).is_dir()
         and (v.drive.upper()=='D:' if os.name=='nt' else Path('/XYAIFS00/HOME') in v.parents),'job')
    need(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,39}',batch),'batch name')
    for key in ('HOME','TMPDIR','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR','XDG_CACHE_HOME'):
        safe(j,Path(os.environ[key]))
    identity = sha(safe(j,HERE))
    need(identity==os.environ['CLOCK177_SHA'] and os.environ['RUN177_SHA']==RUN,'controller or driver')
    b = module(j,'RUN177',RUN)
    need(b.DEV==DEV and Path(os.environ.get('R177_ROOT',b.ROOT))==b.ROOT,'driver root')
    W,P,tag = b.release(j)
    dst = safe(j,j/'out/R177clock'/batch)
    c = SimpleNamespace(j=j,b=b,W=W,P=P,tag=tag,base=dst,identity=identity)
    if not worker:
        c.t = module(j,'BENCH176',BENCH)
        # Regression sets CPU threading on import. Keep the original child environment.
        from unittest.mock import patch
        with patch.dict(os.environ):
            c.r = module(j,'REG177',REG)
        need(c.r.PINS==tag['modules'] and c.r.WORKER==tag['worker'] and c.r.PORT==tag['port'],
             'regression release')
    return c


def scene(c,n):
    need(n in DEV,'development trio only')
    return safe(c.base,c.base/f'scan{n}-n3')


@contextmanager
def route(c,n):
    """Only redirect attempt root construction and its matching containment check."""
    original = c.b.child
    old = c.j/'out/R177'
    new = scene(c,n)/'primary'
    def child(root,p):
        if root==c.j and old in p.parents:
            need(p==old/f'scan{n}-n3/primary','unexpected primary path')
            return original(c.base,new)
        if root==old:
            need(p.parent==new,'foreign attempt')
            return original(new,p)
        return original(root,p)
    c.b.child = child
    try:
        yield
    finally:
        c.b.child = original


def args_for(row):
    return SimpleNamespace(operation='run',scan=row['scan'],views=3,arm='primary',
                           cold=Path(row['cold']),parent=None,trio=None,attempt=None,
                           device_gib=row['device_gib'],host_gib=row['host_gib'])


def one_attempt(root):
    ds = [p.parent for p in root.glob('attempt-*/complete.json')]
    need(len(ds)==1 and re.fullmatch('attempt-[0-9]+',ds[0].name),('expected one sealed attempt',root))
    return safe(root,ds[0])


def phase_times(d,inner):
    raw = safe(d,d/'events.jsonl').read_bytes().splitlines()
    events = list(map(json.loads,raw))
    need(tuple(x['stage'] for x in events)==STAGES,'unexpected stages')
    t0,rows = 0.,[]
    for e in events:
        t = e['elapsed']
        need(t0<=t<=inner and e['allocated']>=0,'stage clock')
        rows.append(dict(stage=e['stage'],elapsed=t,seconds=t-t0,allocated=e['allocated'],utc_ns=e['utc_ns']))
        t0 = t
    return dict(events=rows,after_finish_inside_seconds=inner-t0)


def audit(c,n,d,row):
    """Outside the wall clock. Reopen the complete product, including the SH3 audit."""
    b = c.b
    q = b.match(c.j,c.W,d,b.policy(n,3,'primary'),row['engine'],c.tag)
    m = read(d,'manifest.json')
    need(m['config']==q['config'] and m['root']==str(d) and m['release']==c.tag and
         m['args']=={k:str(v) for k,v in vars(args_for(row)).items()},'first-run arguments')
    reg = read(d,'regression.json')
    need(reg['cold']==row['cold'] and reg['cold_receipt']==row['receipt_sha'] and
         set(reg['same_input'])=={'d','valid','measured','direct','mass','mean','propagated'} and
         set(reg['identical_targets'])=={'mask','z','target'} and
         all(v is True for key in ('same_input','identical_targets') for v in reg[key].values()),
         'frozen-input regression')
    proof = q['proof']
    g = read(d,'graph.json')
    need(g['source']==[22,25,28] and g['scan']==n and g['views']==VIEWS and
         sha(d/'graph.json')==row['graph'] and q['parents']=={} and q['motion']['steps']==180 and
         q['points']==1016064 and proof['fit']['steps']==24,'source or optimization')
    f = read(d,'Pile/field.json')
    directory = d/'Pile'
    need(read(d,'Pile/verification.json')==proof and f['format']=='R177-SH3-v2' and f['degree']==3 and
         f['count']==q['points'] and f['camera_ids']==g['source'] and f['request']==read(d,'request.json')
         and set(f['files'])=={'geometry.npz','angles.bin'} and all(sha(directory/k)==h for k,h in f['files'].items())
         and proof['angular']['bound']<=1.e-5 and proof['field_sha']==sha(directory/'field.json')==proof['mesh']['field']
         and proof['model_bytes']==sum((directory/k).stat().st_size for k in (*f['files'],'field.json')),
         'field identity')
    mesh = sha(directory/'surface.ply')
    for k in ('three','all'):
        x = proof['mesh'][k]
        need(x['sha']==mesh and min(x['vertices'],x['faces'])>0,'mesh identity')
    sh = proof['explicit_regression']
    need([x['view'] for x in sh['views']]==['source-0','source-1','source-2','translated']
         and sh['threshold']==1.e-5 and max(sh['max_color'],sh['max_rgb'])<=1.e-5
         and all(x['points']==q['points'] and x['pairs']>0 and
                 all(x[k] is True for k in ('contributors_equal','depth_equal','alpha_equal')) for x in sh['views']),
         'explicit SH3')
    return dict(attempt=str(d),complete_sha=sha(d/'complete.json'),inner_seconds=q['seconds'],
                field_sha=proof['field_sha'],mesh_sha=mesh,median_sha=sha(directory/'median.npz'),
                bytes=c.t.size(d),model_bytes=proof['model_bytes'],peaks=q['peaks'],device=q['device'],
                stages=phase_times(d,q['seconds']),appearance=proof['times'],max_rgb=sh['max_rgb'])


def reference(c,n,cohort):
    base = safe(c.j,c.j/'out/R176'/cohort/'Pile/cold')
    rec = read(base,f'records/scan{n}-r1.json')
    cold = safe(base,Path(rec['receipt'])).parent
    r,f,_,seal,_ = c.r.cold(c.j,cold,n)
    source = c.r.source(c.j,n,f,seal)
    d = one_attempt(safe(c.j,c.j/f'out/R177/scan{n}-n3/primary'))
    args = read(d,'manifest.json')['args']
    row = dict(scan=n,cold=str(cold),receipt_sha=rec['receipt_sha'],inputs=source,
               device_gib=float(args['device_gib']),host_gib=float(args['host_gib']),
               graph=sha(safe(d,d/'graph.json')),engine=read(d,'complete.json')['engine'])
    need(0<=row['device_gib']<=32 and 0<=row['host_gib']<=60 and r['scan']==n,'original settings')
    row['original'] = audit(c,n,d,row)
    need(abs(row['original']['inner_seconds']-FIRST[n])<.00011,'different first observation')
    return row


def plan(c,cohort):
    need(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,39}',cohort),'cohort name')
    need(sha(safe(c.j,c.j/'out/views177/views.json'))==VIEWS,'registered view inventory')
    rows = [reference(c,n,cohort) for n in DEV]
    return dict(schema='R177-clock-supplement-v1',controller=c.identity,release=c.tag,bench=BENCH,regression=REG,
                cohort=cohort,batch=c.base.name,rows=rows,views=VIEWS,python=sys.version,executable=sys.executable,
                run_env=sha(safe(c.j,c.j/'run.env')),host=os.uname().nodename if os.name!='nt' else 'CPU fixture',
                environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS',
                             'MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},locks=list(LOCKS),
                rule='Supplement registered 2026-12-29 22:14 CST. One fresh process per scene. '
                     'Max of four full Popen-to-exit times. Original inner seconds are nonexclusive. '
                     'No quality replacement. No independent scoring in timed interval.')


def lock_ids(j,fds):
    import fcntl
    need(len(fds)==2 and fds[0]!=fds[1],'lock descriptors')
    ids = {}
    for name,fd in zip(LOCKS,fds):
        path = safe(j,j/'logs'/name)
        stat = os.fstat(fd)
        need(os.path.samestat(stat,path.stat()),'lock file mismatch')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ids[name] = [stat.st_dev,stat.st_ino]
    return ids


def execute(c,row):
    args = args_for(row)
    with route(c,args.scan):
        c.b.attempt(c.j,c.W,c.P,c.tag,c.b.policy(args.scan,3,'primary'),args)


def worker(batch,n,fd1,fd2):
    c = context(batch,True)
    folder = scene(c,int(n))
    fds = (int(fd1),int(fd2))
    launch = read(folder,'launch.json')
    job = read(c.base,'request.json')
    row = job['plan']['rows'][DEV.index(int(n))]
    need(launch['locks']==lock_ids(c.j,fds) and launch['parent']==os.getppid() and
         launch['request']==sha(c.base/'request.json') and job['plan']['controller']==c.identity
         and row['scan']==int(n) and not (folder/'primary').exists(),'worker launch')
    execute(c,row)


def monitor(c,folder,gpu,stop,errors):
    with (folder/'samples.jsonl').open('x',encoding='utf8') as log:
        while not stop.is_set():
            try:
                data = c.t.sample(c.j,folder,Path(os.environ['TMPDIR']),gpu['uuid'])
                print(c.t.encode(data),file=log,flush=True)
            except Exception as exc:
                errors.append(repr(exc))
                print(c.t.encode(dict(error=repr(exc))),file=log,flush=True)
            stop.wait(c.t.INTERVAL)


def launch(c,n,fds,gpu):
    folder = scene(c,n)
    need(not folder.exists() and shutil.disk_usage(c.j).free>12*(1<<30),'existing run or low space')
    before = c.t.sample(c.j,c.base,Path(os.environ['TMPDIR']),gpu['uuid'])
    need(not before['pid_mib'],'GPU not idle')
    ids = lock_ids(c.j,fds)
    folder.mkdir()
    cmd = [sys.executable,'-Bu',str(HERE),'_worker',c.base.name,str(n),*map(str,fds)]
    item = dict(parent=os.getpid(),locks=ids,request=sha(c.base/'request.json'),
                command=cmd,baseline=before,scan=n,utc_ns=time.time_ns())
    c.t.save(folder/'launch.json',item)
    errors,stop = [],threading.Event()
    thread = threading.Thread(target=monitor,args=(c,folder,gpu,stop,errors),daemon=True)
    print('LAUNCH177CLOCK',n,folder,flush=True)
    with (folder/'stdout.log').open('xb') as out,(folder/'stderr.log').open('xb') as err:
        start = time.monotonic_ns()
        proc = subprocess.Popen(cmd,stdout=out,stderr=err,stdin=subprocess.DEVNULL,cwd=c.j,pass_fds=fds)
        thread.start()
        try:
            rc = proc.wait()
            end = time.monotonic_ns()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            raise
        finally:
            stop.set()
            thread.join()
    need(ids==lock_ids(c.j,fds),'lock changed')
    c.t.save(folder/'status.json',dict(start_ns=start,exit_ns=end,pid=proc.pid,rc=rc,errors=errors,
        files={f:sha(folder/f) for f in ('launch.json','stdout.log','stderr.log','samples.jsonl')}))
    need(rc==0,('failed run retained',folder,rc))


def record(c,ref):
    n = ref['scan']
    folder = scene(c,n)
    status = read(folder,'status.json')
    launch = read(folder,'launch.json')
    start,end,pid = (status[k] for k in ('start_ns','exit_ns','pid'))
    need(status['rc']==0 and end>start and launch['scan']==n and launch['request']==sha(c.base/'request.json')
         and not launch['baseline']['pid_mib'] and set(launch['locks'])==set(LOCKS)
         and set(status['files'])=={'launch.json','stdout.log','stderr.log','samples.jsonl'}
         and all(sha(safe(folder,folder/k))==h for k,h in status['files'].items()),'worker status')
    d = one_attempt(safe(folder,folder/'primary'))
    with route(c,n):
        q = audit(c,n,d,ref)
    wall = (end-start)/1e9
    need(0<q['inner_seconds']<=wall,'wall clock')
    rows = list(map(json.loads,(folder/'samples.jsonl').read_bytes().splitlines()))
    use = [s for s in rows if 'error' not in s and start<=s['gpu_ns']<=end]
    stats = c.t.sample_stats(use,pid,launch['baseline']['free'])
    issues = list(status['errors'])
    if not stats['same_pid'] or any('error' in s for s in rows):
        issues.append('GPU sampling did not establish a single worker PID')
    return dict(scan=n,wall_seconds=wall,outside_inner_seconds=wall-q['inner_seconds'],result=q,
                original_nonexclusive_inner_seconds=ref['original']['inner_seconds'],gpu_samples=stats,
                pid=pid,status=sha(folder/'status.json'),locks=launch['locks'],issues=issues)


def run(c,a,fds):
    config = plan(c,a.cohort)
    print('ORIGINAL_NONEXCLUSIVE',[(x['scan'],x['original']['inner_seconds']) for x in config['rows']],flush=True)
    if a.action=='plan':
        print('PLAN177CLOCK',c.base,c.identity,RUN,flush=True)
        return
    write = a.action=='run'
    if write:
        gpu = c.t.device()
        need('A800' in gpu['model'],'A800 required')
        if not c.base.exists():
            prior = sorted(p.parent.name for p in c.base.parent.glob('*/request.json'))
            c.base.mkdir(parents=True)
            c.t.save(c.base/'request.json',dict(plan=config,gpu=gpu,opened_ns=time.time_ns(),prior_batches=prior,
                node_exclusive=a.node_exclusive,v100_io=a.v100_io,
                caveat='Node exclusivity is operator attested. Cooperative locks and GPU sampling cannot '
                       'exclude unscheduled CPU workloads or remote V100/shared filesystem activity.'))
    job = read(c.base,'request.json')
    need(job['plan']==config and (not write or (job['gpu']==gpu and job['node_exclusive']==a.node_exclusive
         and job['v100_io']==a.v100_io)),'changed batch or environment')
    rows = []
    count = 0
    for ref in config['rows']:
        n = ref['scan']
        folder = scene(c,n)
        if not folder.exists():
            need(write,'incomplete batch')
            if a.limit and count>=a.limit:
                print('PAUSED177CLOCK',len(rows),flush=True)
                return
            need(not any(scene(c,k).exists() for k in DEV[len(rows)+1:]),'non-prefix batch')
            launch(c,n,fds,gpu)
            count += 1
        item = record(c,ref)
        receipt = safe(folder,folder/'timing.json')
        if write and not receipt.exists():
            c.t.save(receipt,item)
        need(read(folder,'timing.json')==item,'timing record changed')
        rows.append(item)
        print('TIMED177',n,item['wall_seconds'],item['result']['inner_seconds'],item['issues'],flush=True)
    eligible = job['node_exclusive'] and not job['prior_batches'] and not any(q['issues'] for q in rows)
    maximum = max(q['wall_seconds'] for q in rows)
    result = dict(request=sha(c.base/'request.json'),supplemental=True,rows=rows,
                  original_nonexclusive_max_seconds=max(q['original_nonexclusive_inner_seconds'] for q in rows),
                  observed_max_seconds=maximum,eligible=eligible,budget_seconds=maximum if eligible else None,
                  v100_io=job['v100_io'],prior_batches=job['prior_batches'],caveat=job['caveat'])
    summary = safe(c.base,c.base/'summary.json')
    if write and not summary.exists():
        c.t.save(summary,result)
    need(read(c.base,'summary.json')==result,'summary changed')
    print('VERIFIED177CLOCK',summary,sha(summary),'BUDGET',result['budget_seconds'],flush=True)
    return result


def main():
    if sys.argv[1:2]==['_worker']:
        return worker(*sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('action',choices=('plan','run','verify'))
    p.add_argument('--batch',required=True)
    p.add_argument('--cohort',default='main')
    p.add_argument('--limit',type=int,choices=range(1,5))
    p.add_argument('--node-exclusive',action='store_true',help='attest no concurrent training, video, or scoring on this node')
    p.add_argument('--v100-io',choices=('active','idle','unknown'),default='unknown')
    a = p.parse_args()
    c = context(a.batch)
    if a.action=='run':
        need(a.node_exclusive,'confirm node isolation for the supplementary timing')
        with c.t.locks(c.j) as fds:
            run(c,a,fds)
    else:
        need(a.limit is None,'run only')
        run(c,a,())


if __name__=='__main__':
    main()
