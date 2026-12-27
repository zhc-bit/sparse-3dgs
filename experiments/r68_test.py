"""68A. Test matched-coordinate solutions after all ablations have sealed."""
import sys,gc,numpy as np,torch
from pathlib import Path
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent,PIN
P=sha(Path(__file__).resolve())
OUT=J/'reports/68Tests'/P[:12]
LOCK=['30ed20ca4967c8c032d3d35245ef492c92c64a775bec5722051177cb30835eee','040035d5659e0d7de2eae4867fba095b46cb28b818a5c6307c3b6a75ad2bbe2e']
def one(n):
    idx=list(A.DEV).index(n)%2;name=['even.json','odd.json'][idx]
    path=J/'results/R68A';folder=path/f'scan{n}';pin=read(path/name,LOCK[idx])[str(n)]
    R.match(folder/'verified.json',pin);R.verify(folder)
    base=J/f'results/R65A/scan{n}';v=read(base.parent/name)[str(n)]
    R.match(base/'verified.json',v);f=R.verify(base);a=load(base/'block.npz');assert B.sig(a)==f['hashes']
    tags=read(folder/'tags.json');values={'Fine':dict(full=a['nominal'],held=a['counter'])};audits=[]
    for t,s in tags.items():
        d=folder/t;R.match(d/'verified.json',s);q=R.verify(d);vals=load(d/'result.npz')
        assert B.sig(vals)==q['hashes'];values[t]=vals
        hist=S.A.table(d/'steps.csv')
        audits.append(dict(scan=n,tag=t,scale=q['avg'],baseline_mm=q['control_error'],
            max_residual=max(float(x['residual']) for x in hist),full_steps=hist[0]['steps'],runs=len(hist)))
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    z=T(u['z']);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    lab=Y.labels(n,w);m=T(a['valid']).bool()
    parts=dict(all=y>0,observed=m,absent=~m,weak=lab['weak'],reliable=lab['reliable'],edge=lab['edge'])
    score=lambda x:(1000.*(z+.001*T(x)).double()-y).abs().clamp_max(20.)
    rows=[]
    for stage in ['full','held']:
        ref=score(values['Fine'][stage])
        for t,b in values.items():
            err=score(b[stage])
            for part,mask in parts.items():
                valid=(y>0)&mask
                avg=lambda x:float(x[valid].double().mean())
                rows.append(dict(scan=n,tag=t,part=part,stage=stage,err=avg(err),gain=avg(ref-err),h1=100*avg(err<=1.),
                    dh=100*(avg(err<=1.)-avg(ref<=1.)),improve=100*avg(err<ref),worse=100*avg(err>ref)))
    return rows,audits,dict(input=pin,ref=pins)
@torch.no_grad()
def main():
    assert __debug__;eng.setup();k.precise();torch.set_num_threads(2)
    q=[];audit=[];lock={}
    for n in S.DEV:
        r,a,p=one(n);q+=r;audit+=a;lock[str(n)]=p;gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(q,['tag','part','stage'],['err','gain','h1','dh','improve','worse'])
    payload=dict(avg=avg,audit=audit,detail=q);dest=OUT/'summary'
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
