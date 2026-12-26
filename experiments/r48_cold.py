"""48A dispatch only. Execute the immutable 47K worker in its original tree."""
import os, sys, time, json, subprocess, argparse
from pathlib import Path
from unittest.mock import patch
from experiments import r46_fifteen as K
from experiments.r46_fifteen import W, sha, read
J = Path(os.environ['J'])
assert J.resolve() == J and K.ROOT in J.parents
PIN = '2bad1d48120f1b34c25db70c72872a632a5e3f8f81fbc96bde9522669c3e1b39'
assert sha(K.PLAN) == PIN
plan = read(K.PLAN)
assert plan['files'] == W.code() and sha(K.HERE) == plan['launch']
assert (K.CODE/'source-commit.txt').read_text().strip() == plan['commit']
order = ((40,106,24,37), (37,24,106,40), (106,37,40,24))
F = Path(__file__).resolve()
assert J in F.parents and K.GPU == '0'
def select(rep):
    K.PART = {'0':order[rep]}
    K.BASE = J
    K.OUT = J / 'results' / ('48A-'+str(rep+1))
    K.OUT.mkdir(parents=True, exist_ok=True)
def worker():
    _,_,rep,n,tag,start = sys.argv
    select(int(rep))
    K.worker(argparse.Namespace(scan=int(n),tag=tag,warm=0,start=float(start)))
def launch():
    p=J/'reports/protocol48A.json'
    req=dict(pin=PIN,source=plan['commit'],launcher=sha(F),order=[list(a) for a in order],
        gpus=[0],quality=1,score_seed=23,seed=601,timestamp='20261226',delta='max(0.005,2*median(range))',
        budget_hours=dict(initial=5.9,motion=4.72,geometry=3.54,replication=3.54,appearance=1.18,completion_cap=3.54,paper=1.18),
        analysis_hours=23.6,quota_bytes=1024000000000,job=J.name)
    select(0)
    K.put(p,req)
    assert read(p)==req
    for rep,seq in enumerate(order):
        select(rep)
        for n in seq:
            K.setup(n)
            r=read(K.SRC/f'scan{n}.json')
            assert r['units']=='m' and len(r['photos'])==3
            for v,item in zip(K.VIEWS,r['photos']):
                f=Path(item['file'])
                assert f.resolve()==f and K.ROOT in f.parents and f.name==f'{v:06d}.png' and sha(f)==item['sha256']
            pop=subprocess.Popen
            def sub(cmd,*a,**kw):
                if isinstance(cmd,list) and 'experiments.r46_kclock' in cmd:
                    assert cmd[4]=='experiments.r46_kclock' and cmd[7:10]==['--warm','0','--start']
                    cmd=cmd[:3]+[str(F),'worker',str(rep),str(n),cmd[6],cmd[-1]]
                return pop(cmd,*a,**kw)
            with patch.object(W,'BASE',K.OUT),patch.object(W,'PART',K.PART),patch.object(subprocess,'Popen',sub):
                W.run(K.TAG,n,1)
            result=K.inspect(n)
            K.put(K.OUT/f'seal-{n}.json',result)
            print('SEAL',rep+1,n,result['mesh'],result['seconds'],flush=True)
        K.put(K.OUT/'sealed.json',{str(n):K.inspect(n) for n in seq})
        print('COMPLETE48A',rep+1,sha(K.OUT/'sealed.json'),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:worker()
    else:launch()
