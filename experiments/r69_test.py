"""69A. Score source-only cross-validation against independent depth labels,
after both partitions are complete. Each block gets unit weight."""
from pathlib import Path
import gc,numpy as np,torch
from scipy.stats import spearmanr
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent
P=sha(Path(__file__).resolve());task=J/'results/R69A'
def one(n):
    path=task/f'scan{n}';v=read(task/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);q=R.verify(path)
    a=load(path/'probes.npz');assert B.sig(a)==q['hashes']
    trip,w,h=B.inputs(n);src,u,c,_=parent(n,w,h)
    z=T(u['z']);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    err=lambda t:(1000.*(z+.001*T(a[t])).double()-y).abs().clamp_max(20.)
    delta=err('full')-err('local');last=err('rest')-err('wide')
    ix=torch.arange(z.numel(),device=z.device).view_as(z)
    ids=ix//(504*672)*336+((ix//672)%504)*16//504*21+(ix%672)*21//672
    rows=S.A.table(path/'cells.csv');res=[];out=[]
    for part,mask in [('all',y>0.),('missing',(y>0.)&~T(a['old']).bool())]:
        idx=ids[mask];count=torch.bincount(idx,minlength=1008)
        group=lambda x:(torch.bincount(idx,x[mask],minlength=1008)/count.clamp_min(1)).cpu().numpy()
        first=group(delta);second=group(last);count=count.cpu().numpy()
        samples=[]
        for r in rows:
            j=int(r['cell'])
            if not count[j]:continue
            cell=dict(scan=n,part=part,cell=j,obs=int(r['old']),extra=int(r['new']),gap=float(r['gap']),cv=float(r['cv']),
                   change=float(r['change']),count=int(count[j]),first=float(first[j]),second=float(second[j]),gain=float(.5*(first[j]+second[j])))
            samples.append(cell);out.append(cell)
        paired=[t for t in samples if t['obs']>0]
        a0=lambda key:np.array([t[key] for t in paired])
        target=a0('gain');cv=a0('cv');chosen=cv>0.
        corr=lambda key:float(spearmanr(a0(key),target).statistic)
        res.append(dict(scan=n,part=part,active=len(rows),valid=len(samples),paired=len(paired),rho=corr('cv'),
             added=corr('extra'),gap=corr('gap'),change=corr('change'),agree=float(spearmanr(a0('first'),a0('second')).statistic),
             positive=int(chosen.sum()),delta_yes=float(target[chosen].mean()),delta_no=float(target[~chosen].mean()),
             better=float((target[chosen]>0.).mean()),other=float((target[~chosen]>0.).mean())))
        print('CHECK',res[-1],flush=True)
    return res,out,dict(source=v,reference=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((task/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2)
    rows=[];detail=[];lock={}
    for n in S.DEV:
        r,b,p=one(n);rows+=r;detail+=b;lock[str(n)]=p;gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(rows,['part'],list(rows[0])[2:])
    payload=dict(avg=avg,scenes=rows,blocks=detail)
    dest=J/'reports/69Tests'/P[:12]/'summary'
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
