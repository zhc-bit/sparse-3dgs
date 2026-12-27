"""Post-seal only. Locate transfer errors of a mesh readout before triangulating.
The original source references are evaluation labels and never flow into fitting.
"""
from pathlib import Path
import sys,gc,torch
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
P=sha(Path(__file__).resolve())
FINE='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
AA='eeebf03dacc65ebd917a39bc4cb8db2b39857d90489ea557c12ee1f5f6b7884d'
def scan(n,d,req,task):
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    lab=Y.labels(n,w);base=J/'results/R54C';r=base/f'scan{n}'
    root=read(r/'sealed.json',read(base/'dev-sealed.json',FINE)[str(n)])
    R.match(r/'Fine/verified.json',root['cells']['Fine']);vf=R.verify(r/'Fine')
    data=load(R.match(r/'Fine-state.npz',root['tables']['Fine-state.npz']))
    assert B.sig(data)==vf['request']['data'] and root['request']['front']==h
    low=T(load(r/'Fine/median.npz')['z']).double()*1000.
    support=low>10.;mask=T(data['mask']).bool();t=T(data['target']).double()
    baseline=T(data['z']).double()*1000.
    pack=dict(Fine=low,Centers=baseline)
    for phase,lock,names in [('R61A',AA,['Far','Switch','Near']),(task,req['task'],req['names'])]:
        p=J/'results'/phase;cell=p/f'scan{n}'
        doc=read(cell/'sealed.json',read(p/'dev-sealed.json',lock)[str(n)])
        for name in names:
            f=cell/name
            R.match(f/'verified.json',doc['cells'][name]);info=R.verify(f)
            assert all(info['files'][key]==vf['files'][key] for key in ['median.npz','geometry.npz','angles.bin'])
            z=load(f/'extraction.npz')['z']
            assert k.rawsha(z)==info['request']['extraction']
            pred=T(z).double()*1000.
            assert torch.equal(pred>10.,support)
            pack[name]=pred
    rows=[];audit=[]
    for tag,z in pack.items():
        valid=(y>0.)&support;obs=mask&valid;missing=~mask&valid
        x=low-y;v=z-y;u=low-t;f=z-t;delta=z-low
        central=(delta.abs()<=2.5)
        current=mask&support
        cut=lambda a,b,c:(a.abs().clamp_max(c)-b.abs().clamp_max(c))
        motion=cut(x,v,200.);loss=cut(x,v,5.);p=cut(u,f,5.)
        audit.append(dict(scan=n,tag=tag,support=int(support.sum()),T=int(current.sum()),
           T0=float(u[current].abs().clamp_max(5.).mean()),T1=float(f[current].abs().clamp_max(5.).mean()),
           Tgain=float(p[current].mean()),count=int(obs.sum()),reference=int(valid.sum()),
           movemean=float(delta[support].mean()),absmean=float(delta[support].abs().mean())))
        parts=dict(all=valid,observed=obs,unobserved=missing,reliable=valid&lab['reliable'],
             weak=valid&lab['weak'],other=valid&lab['other'],edge=valid&lab['edge'],smooth=valid&lab['smooth'],
             Tgood=obs&((t-y).abs()<=2.5),Tbad=obs&((t-y).abs()>2.5))
        for name,m in parts.items():
            count=int(m.sum());assert count>0
            a=m&mask
            pct=lambda v:100.*float(v[m].double().mean())
            avg=lambda v:float(v[m].mean())
            score=lambda v:float((motion*v)[m].mean())
            z0=score(delta< -2.5);z1=score(central);z2=score(delta>2.5)
            assert abs(z0+z1+z2-avg(motion))<1.e-7
            rows.append(dict(scan=n,tag=tag,part=name,n=count,Tgain=float(p[a].mean()) if a.any() else None,
                L5=avg(loss),L200=avg(motion),near=z0,small=z1,far=z2,
                short=pct(delta< -2.5),long=pct(delta>2.5),q1=pct(v.abs()<=1)-pct(x.abs()<=1),
                q5=pct(v.abs()<=5)-pct(x.abs()<=5),harm=pct((x.abs()<=1)&(v.abs()>1)),
                help=pct((x.abs()>1)&(v.abs()<=1)),walk=avg(delta),end=avg(v.abs().clamp_max(5.)),
                bias=avg(v.clamp(-5.,5.)),median=float(delta[m].median())))
        print('SOURCE',n,tag,rows[-len(parts)]['L200'],rows[-len(parts)]['q1'],flush=True)
    R.table(d/'detail.csv',rows);R.table(d/'evidence.csv',audit);R.put(d/'reference.json',pins)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main(task):
    assert __debug__ and task.isalnum() and task.startswith('R')
    eng.setup();k.precise();torch.set_num_threads(2)
    folder=J/'results'/task;pin=sha(folder/'dev-sealed.json')
    names=read(folder/'dev.json')['tags']
    out=J/'reports/61Bias'/P[:12]/task
    rows=[];audit=[];locks={}
    for n in S.DEV:
        d=out/f'scan{n}';scan(n,d,dict(code=P,scan=n,task=pin,names=names,base=FINE,split=AA),task)
        rows+=S.A.table(d/'detail.csv');audit+=S.A.table(d/'evidence.csv');locks[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(rows,['tag','part'],[a for a in rows[0] if a not in ('tag','part','scan')])
    check=S.summaries(audit,['tag'],[a for a in audit[0] if a not in ('tag','scan')])
    dest=out/'summary'
    S.compact(dest/'short','score','tag part n Tgain L5 L200 near small far short long q1 q5 harm help'.split(),avg,7)
    S.compact(dest/'short','audit',list(check[0]),check,7)
    S.record(dest,dict(pin=pin,code=P,locks=locks,metric='Gains over Fine in mm or percentage points. Paired source depths, not mesh geometry.'),dict(avg=avg,check=check,rows=rows,audit=audit))
if __name__=='__main__':main(sys.argv[1])
