"""Post-seal full physical replay and official DTU with exact untruncated cross-checks."""
import time,subprocess,os,sys,shlex,argparse,csv
from pathlib import Path
import numpy as np
from .r7_mesh import NS,folder,scoped
from . import real_anchor_surface as io
from .r6_weak_fast import table
from .r7_audit import risk
from .r6_dtu_nvrtc import Engine
from .r17_export import ARMS
from .r17_direct import cleanref,evidence,score_groups,rays,cast,tri
def direct(root,n,stage,arms,bank,source='R17'):
    d=root/stage/f'scan{n}'/'actual';d.mkdir(parents=True,exist_ok=True)
    if (d/'verified.json').exists():
        v=io.read(d/'verified.json')
        assert v['bank']==io.sha(root/('6F'+stage)/'frozen.json')
        for k,h in v['files'].items():io.verified(d/k,h)
        return
    ref,h=cleanref(n,bank['x_pair_mix'])
    R,y,weak,_,held=rays(n);Y=y.astype(float);Z=ref['x_pair_mix'];err=abs(Z-Y)
    base=np.minimum(err,200);N=len(Y)
    tag=folder('R17')/'17B1'/f'scan{n}'/'sealed.json'
    train,inputz=evidence(n,io.sha(tag))
    groups,checks=score_groups(n,R,Y,weak,Z)
    rows=[];parts=[];records={}
    for k in arms:
        m,S=tri(bank[k]);z=cast(S,R)[0];a=cast(S,train)[0]
        del m,S
        z=np.where(np.isfinite(z),z,np.inf);e=abs(z-Y)
        loss=np.minimum(e,200);gain=base-loss;before=np.isfinite(inputz)
        early=before&((a+5)<inputz)
        flags=(err<=20)&(e>20)
        r=dict(scan=n,arm=k,total=N,L=float(loss.mean()),gain=float(gain.mean()),H=float(flags.mean()),hurt=int(flags.sum()),
               rescue=int(((err>20)&(e<=20)).sum()),weak=float(gain[weak].mean()),train5=int(early.sum()),train20=int((before&(a+20<inputz)).sum()),
               added=int((~before&np.isfinite(a)).sum()),lost=int((before&~np.isfinite(a)).sum()),miss=int((~np.isfinite(z)).sum()),
               rawH=float(((abs(ref['x_raw_one']-Y)<=20)&(e>20)).mean()))
        for cap in (5,20,50,100):r[f'L{cap}']=float(np.minimum(e,cap).mean())
        rows.append(r);records[k]=z
        for name,p in groups.items():
            parts.append(dict(scan=n,arm=k,part=name,total=N,count=int(p.sum()),gain=float(gain[p].sum()/N),mass=float(loss[p].sum()/N),
                  corrected=int((p&(err>20)&(e<=20)).sum()),hurt=int(flags[p].sum())))
        table(d/'report.csv',rows);table(d/'parts.csv',parts)
        print('REPLAY',n,k,round(r['L'],7),r['hurt'],r['train20'],flush=True)
    io.npz_atomic(d/'hits.npz',**records)
    io.put(d/'verified.json',dict(scan=n,bank=io.sha(root/('6F'+stage)/'frozen.json'),gt=held,reference=h,checks=checks,
        files={f:io.sha(d/f) for f in ['report.csv','parts.csv','hits.npz']},code=io.sha(Path(__file__))))
def evaluate(root,stage,n,k,bank,seed):
    target=root/(stage if seed==23 else stage+'-seed'+str(seed))
    a=target/'dtu'/k/f'scan{n}';d=target/'uncut'/k/f'scan{n}'
    a.mkdir(exist_ok=True,parents=True);d.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    m=io.verified(scoped(bank[k]['path']),bank[k]['sha'])
    if (d/'verified.json').exists():
        row=io.read(d/'verified.json')['row']
        assert row['mesh']==bank[k]['sha'] and row['trace_sha']==io.sha(a/'output/dtueval-trace.json')
        return
    if not (a/'score.rc').exists():
        cmd=[sys.executable,'-B','-u','-m','experiments.r10_eval','--validated-by',str(folder('R10')/'evalcheck/25da7d0/scan24'),
          '--mesh',str(m),'--dataset',str(folder('R3')/'data/dtu_mesh_eval'),'--eval-script',str(folder('R2')/'src/dtu-eval/eval.py'),
          '--scan',str(n),'--out',str(a/'output'),'--seed',str(seed),'--workers','2']
        io.put(a/'trace.json',dict(command=cmd,mesh=bank[k],seed=seed))
        with open(a/'score.log','ab') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        (a/'score.rc').write_text(str(result.returncode)+'\n')
    if int((a/'score.rc').read_text())!=0:
        print((a/'score.log').read_text()[-1650:],flush=True);raise RuntimeError(a)
    data=risk(n,k,a/'output',d,Engine('cuda',d))
    assert data['mesh']==bank[k]['sha']
    print('DTU',n,k,seed,*[round(data[v],6) for v in ('keep','cap20','F1','F5','F10')],round(time.monotonic()-t,2),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='17D3');p.add_argument('--seed',type=int,default=23)
    p.add_argument('--arms',nargs='+');p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--env',default='R17');p.add_argument('--jobs',choices=['replay','score','both'],default='both')
    a=p.parse_args();root=folder(a.env);bank=io.read(root/('6F'+a.stage)/'frozen.json')
    keys=a.arms or list(ARMS)
    if a.jobs in ['replay','both']:
        for n in a.scan:direct(root,n,a.stage,keys,bank[f'scan{n}'])
    if a.jobs in ['score','both']:
        for k in keys:
            for n in a.scan:evaluate(root,a.stage,n,k,bank[f'scan{n}'],a.seed)
    print('DONE',a.stage,a.scan,len(keys),a.seed,flush=True)
if __name__=='__main__':main()
