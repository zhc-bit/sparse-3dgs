"""Run a finite 42E card batch with stage-local receipts. No score readers."""
import argparse,csv,json,hashlib,os,sys,time,subprocess,contextlib,fcntl
from pathlib import Path
from . import r42_sixfit as F,r42_sixinputs as S
from .r42_sixinputs import E,io,save,verified,SIX
LOCK='72a5e75b320f5014f6551f833380bc41bcf1da78e08445077091c69d65da64bd'
def registration():
    F.configure()
    q=io.read(verified(E/'fit-protocol.json',LOCK))
    assert q['protocol']==F.metadata() and q['commit'].startswith('bbb5d58bf')
    assert len(q['copies'])==len(SIX)
    S.git_preflight()
    for n in SIX:
        t,p,s=F.plan(n,False)
        verified(p/'shared-check.json',q['copies'][str(n)])
        assert s['sfm']==t['sfm']
    print('CHECK42E',S.revision(),LOCK,len(SIX),flush=True)

def query(kind,fields):
    dev=os.environ['CUDA_VISIBLE_DEVICES']
    assert dev in F.PLACEMENT
    return subprocess.check_output(['nvidia-smi','-i',dev,'--query-'+kind+'='+fields,
        '--format=csv,noheader,nounits'],timeout=10,text=True).strip()
def check_idle():
    for i in range(30):
        if not query('compute-apps','pid'):return
        time.sleep(2)
    raise RuntimeError('Device remains occupied')

def receipts(n,action,arm):
    p=S.path(n)
    if action=='native':files=[S.native(n)/'complete.json']
    elif action=='prior':files=[p/arm/'alignment.json']+([p/'historical.json'] if arm=='M0' else [])
    elif action=='compare':files=[p/'audit/source-mesh.json']
    elif action=='train':
        if arm=='M0' and F.use_old(n):
            files=[p/'historical.json',S.historical_m(n)/'models/native/point_cloud/iteration_7000/point_cloud.ply']
        else:files=[p/root/arm/'r42-done.json' for root in ('models','final_meshes')]
    else:
        assert action=='grid'
        keys=['M0','M1']+([] if F.use_old(n) else ['Historical'])
        files=[F.grid_path(n,k)/'mesh.json' for k in keys]
    return {str(x):io.sha(x) for x in files}

def stage(n,action,arm=None):
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert n in F.PLACEMENT[gpu]
    cmd=[sys.executable,'-B','-u','-m','experiments.r42_sixfit',action,'--scan',str(n)]
    if arm:cmd+=['--arm',arm]
    name=action+('-'+arm if arm else '')
    root=E/'logs'/f'scan{n}'/name
    assert root==root.resolve() and E in root.parents
    root.mkdir(exist_ok=True,parents=True)
    ident=dict(scene=n,cmd=cmd,device=gpu,fit=io.sha(Path(F.__file__)),lock=LOCK,
               hardware=query('gpu','name,uuid,driver_version,memory.total'))
    complete=root/'verified.json'
    if complete.exists():
        done=io.read(complete)
        assert done['request']==ident and done['files']==receipts(n,action,arm)
        verified(root/done['attempt']/'result.json',done['result'])
        print('REUSED42E',n,name,flush=True);return True
    check_idle()
    d=root/str(time.time_ns());d.mkdir()
    print('BEGIN42E',n,name,d.name,time.strftime('%FT%T%z'),flush=True)
    save(d/'launch.json',dict(request=ident,revision=S.revision(),controller=io.sha(Path(__file__))))
    stats=[];errors=0;start=time.monotonic()
    with (d/'stage.log').open('xb') as log,(d/'gpu.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['mono','memory_MiB','util_pct','power_W','pids'])
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            try:
                m,u,p=query('gpu','memory.used,utilization.gpu,power.draw').split(',')
                procs=' '.join(query('compute-apps','pid').split())
                rec=(time.monotonic(),int(m),int(u),p.strip(),procs)
                w.writerow(rec);f.flush();stats.append(rec)
            except (subprocess.SubprocessError,ValueError) as exc:
                errors+=1;print('TRACE42E',n,name,repr(exc),flush=True)
            try:proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:pass
    total=time.monotonic()-start
    result=save(d/'result.json',dict(status=proc.returncode,elapsed=total,errors=errors,samples=len(stats),
      device_peak_MiB=max((r[1] for r in stats),default=None),logs={k:io.sha(d/k) for k in ('launch.json','stage.log','gpu.csv')}))
    with (d/'stage.log').open('rb') as f:
        f.seek(max(0,(d/'stage.log').stat().st_size-16000))
        lines=f.read().decode('utf8',errors='replace').splitlines()
    for line in lines:
        if line.startswith(('NATIVE42E','PRIOR42E','TRAIN42E','ALIAS42E','PAIR_OK42E','GRID42E','RERUN42E')):
            print(line,flush=True)
    print('END42E',n,name,proc.returncode,round(total,3),result[:12],flush=True)
    if proc.returncode:
        print('\n'.join(lines[-10:]),flush=True);return False
    save(complete,dict(request=ident,attempt=d.name,result=result,files=receipts(n,action,arm)))
    return True

def produce(gpu):
    scans=F.PLACEMENT[gpu];errors=[]
    def part(n,step,arm=None):
        ok=stage(n,step,arm)
        if not ok:errors.append((n,step,arm))
        return ok
    for n in scans:part(n,'native')
    ready=[]
    for n in scans:
        if part(n,'prior','M0') and part(n,'prior','M1') and part(n,'compare'):ready.append(n)
    for n in ready:
        a=part(n,'train','M1');b=part(n,'train','M0')
        if a and b:part(n,'grid')
    if errors:raise RuntimeError(errors)
    print('ALL42E',gpu,scans,'no heldout read',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','run'])
    a=p.parse_args();registration()
    if a.action=='run':
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        assert gpu in F.PLACEMENT
        (E/'logs').mkdir(exist_ok=True)
        with (E/'logs'/('card'+gpu+'.lock')).open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);produce(gpu)
if __name__=='__main__':main()
