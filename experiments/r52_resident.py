"""Single-process K5 throughput. Weight-resident, no input or prediction caching.
Three warm repeats after one unscored warm-up. Fixed method. For time only.
"""
import sys,os,argparse,subprocess
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import r52_lock as A
import r52_factor as F
from r52_lock import W,K,J,sha,read
from r52_policy import R,SIX,Q
HERE=Path(__file__).resolve()
OUT=J/'results/52/cost/resident'
def worker(n,tag,start):
    from experiments import r46_kclock as Z
    assert n in SIX and tag==f'resident-{n}-c3' and Z.D.identity()==Q['model']['k5']
    K.setup(n)
    assert Z.GPU==K.GPU and Z.torch.cuda.get_device_name().startswith('NVIDIA A100')
    original=Z.C.folder
    def mapped(key,*a,**kw):return K.IN if key=='R41' else original(key,*a,**kw)
    Z.BASE=OUT;Z.LOG=K.safe(OUT/tag)
    assert Z.LOG.is_dir() and not (Z.LOG/'cold').exists()
    with ExitStack() as ctx:
        for module in (Z.C,Z.cal,Z.native):ctx.enter_context(patch.object(module,'DEV',K.ALL))
        for module in (Z.C,Z.cal):ctx.enter_context(patch.object(module,'folder',mapped))
        for attr,what in (('LAB',OUT),('SCRIPT',Z.HERE),('ktime',Z.measured),('stamp',Z.record)):
            ctx.enter_context(patch.object(Z.C,attr,what))
        Z.C.run(argparse.Namespace(scan=n,arm='Native',front=False,tag=tag,warm=3,start=start))
    Z.rec.put(Z.LOG/'identity.json',Z.verify())
def run(n):
    K.setup(n);pop=subprocess.Popen
    def sub(cmd,*a,**kw):
        if isinstance(cmd,list) and 'experiments.r46_kclock' in cmd:
            assert cmd[4]=='experiments.r46_kclock' and cmd[7:10]==['--warm','3','--start']
            cmd=cmd[:3]+[str(HERE),'worker',str(n),cmd[6],cmd[-1]]
        return pop(cmd,*a,**kw)
    with patch.object(W,'BASE',OUT),patch.object(W,'PART',K.PART),patch.object(subprocess,'Popen',sub):
        W.run('resident',n,3)
        d=W.folder('resident',n,3)
        m=W.recheck(d)
    rows=[]
    for j in range(4):
        p=d/('warm'+str(j) if j else 'cold')
        q=read(p/'verified.json');r=q['request']
        assert r['input']==Q['manifest'][str(n)] and r['seed']==601 and r['config']==Q['model']['k5'] and r['weights']==Q['model']['weights']
        assert r['repeat']==j and r['source']==Q['model']['commit']
        rows.append(dict(scan=n,repeat=j,seconds=q['elapsed'],model=q['result']['model'],mesh=q['result']['mesh'],
             field=q['events']['field']['elapsed'],peak_b=q['result']['peak_b'],model_bytes=q['result']['model_bytes'],
             monitor=sha(d/'monitor.json'),receipt=sha(p/'verified.json'),**{'t_'+k:b['elapsed'] for k,b in q['events'].items()}))
    print('RESIDENT',n,*[round(z['seconds'],4) for z in rows],flush=True)
    return rows
def main():
    A.confirm()
    req=dict(supplement=F.verify(),script=sha(HERE),scans=list(SIX),device=W.query('gpu','name,uuid,driver_version,memory.total'),
             purpose='Timing only, no model selection. j0 independent cold warm-up excluded. j1-j3 share models, rebuild each scene from RGB. Model and mesh digests retained, no extra score editions.')
    R.put(OUT/'plan.json',req)
    rows=[]
    for n in SIX:rows+=run(n)
    R.table(OUT/'all.csv',rows)
    R.put(OUT/'values.json',rows)
    R.seal(OUT,req,[OUT/f for f in ('plan.json','all.csv','values.json')])
    R.verify(OUT)
    print('RESIDENT_DONE',len(rows),sum(r['seconds'] for r in rows if r['repeat'])/18,sha(OUT/'verified.json'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3],float(sys.argv[4]))
    else:
        assert sys.argv[1]=='time'
        main()
