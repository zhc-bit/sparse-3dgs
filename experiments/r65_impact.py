"""65A/B post-seal: test observed, unmeasured and weak source rays.
Never provide references to a builder. Spatial accumulation is not a GT metric."""
import sys,gc,numpy as np,torch
from pathlib import Path
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent,PIN
P=sha(Path(__file__).resolve())
OUT=J/'reports/65Impact'/P[:12]
def bank(n,phase):
    name=['even','odd'][list(A.DEV).index(n)%2]
    path=J/f'results/R65{phase}';f=path/f'scan{n}'
    v=read(path/(name+'.json'))[str(n)];R.match(f/'verified.json',v)
    q=R.verify(f);data=load(f/'block.npz')
    assert B.sig(data)==q['hashes']
    return data,S.A.table(f/'cells.csv'),v
def readout(n,phase,d):
    a,summary,pin=bank(n,'A');req=dict(code=P,n=n,base=pin,phase=phase)
    if phase=='B':b,tests,req['pairs']=bank(n,'B')
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req);trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    z=T(u['z']);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    lab=Y.labels(n,w);obs=T(a['obs']);m=T(a['valid']).bool()
    original=T(a['nominal']);counter=T(a['counter'])
    score=lambda x:(1000.*(z+.001*x).double()-y).abs()
    ref=score(original)
    cell=torch.arange(z.numel(),device=z.device).reshape(z.shape)
    cell=cell//(504*672)*336+((cell//672)%504)*16//504*21+(cell%672)*21//672
    assert len(summary)==1008 and [int(t['cell']) for t in summary]==list(range(len(summary)))
    support=T([float(t['support'] or 0.) for t in summary])
    gap=T([float(t['discrepancy'] or 0.) for t in summary])
    available=T([float(t['read']) for t in summary])>0.
    assert torch.equal(available,torch.bincount(cell[m],minlength=1008)>0)
    parts=dict(all=y>0,observed=m,absent=~m,nearby=~m&available[cell],weak=lab['weak'],reliable=lab['reliable'],edge=lab['edge'])
    for name,data in [('support',support),('gap',gap)]:
        sel=torch.where(available)[0];order=sel[torch.argsort(data[sel],stable=True)]
        for i,idx in enumerate(torch.tensor_split(order,4)):
            keep=torch.zeros_like(available);keep[idx]=True
            for key,reg in [('obs',m),('new',~m)]:
                parts[name+str(i+1)+key]=keep[cell]&reg
    rows=[];sizes=[]
    tags={'Removed':counter,'Zero':torch.zeros_like(counter)} if phase=='A' else {t:T(a0) for t,a0 in b.items()}
    for t,control in tags.items():
        raw=score(control)
        for part,mask in parts.items():
            valid=(y>0)&mask
            if not valid.any():continue
            avg=lambda x:float(x[valid].double().mean())
            e=raw.clamp_max(20.)-ref.clamp_max(20.)
            rows.append(dict(scan=n,tag=t,part=part,n=int(valid.sum()),kept=avg(ref.clamp_max(20.)),removed=avg(raw.clamp_max(20.)),
                gain=avg(e),h1=100.*(avg(ref<=1.)-avg(raw<=1.)),help=100.*avg(e>0.),harm=100.*avg(e<0.),
                change=avg(abs(control-original)),p=avg(support[cell]),gap=avg(gap[cell])))
        print('BLOCK',n,t,rows[-len(parts)] if len(rows)>=len(parts) else rows[0],flush=True)
    if phase=='A':
        cells=[x for x in summary if int(x['read'])];tot=lambda k:sum(float(x[k]) for x in cells)
        a1,a2,a3,a4=[tot(x) for x in ['measured','absent','outside','other']]
        sizes.append(dict(scan=n,tag='Full',cells=len(cells),removed=tot('read'),direct=a1,absent=a2,outside=a3,unrelated=a4,
               outer=100.*a3/(a1+a2+a3),max_other=max(float(x['max_other']) for x in cells)))
    else:
        for t in ['Unstable','Stable','Within','Dispersed']:
            cells=[x for x in tests if x['tag']==t];tot=lambda k:sum(float(x[k]) for x in cells)
            count=tot('num')
            sizes.append(dict(scan=n,tag=t,cells=len(cells),removed=count,direct=tot('direct')/count,absent=tot('absent')/count,
                other=tot('other')/count,full=tot('total')/count,unrelated=tot('distant')/count,rate=sum(float(x['rate'])*int(x['num']) for x in cells)/count))
        assert len(set(a['removed'] for a in sizes))==1
    R.table(d/'effect.csv',rows);R.table(d/'totals.csv',sizes);R.put(d/'references.json',pins)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main(stage):
    assert stage in ['A','B'] and __debug__
    eng.setup();k.precise();torch.set_num_threads(2)
    q=[];t=[];lock={};out=OUT/stage
    for n in S.DEV:
        d=out/f'scan{n}';readout(n,stage,d);q+=S.A.table(d/'effect.csv');t+=S.A.table(d/'totals.csv')
        lock[str(n)]=sha(d/'verified.json');gc.collect();torch.cuda.empty_cache()
    summary=lambda a,g:S.summaries(a,g,[t for t in a[0] if t not in ['scan']+g])
    payload=dict(avg=summary(q,['tag','part']),size=summary(t,['tag']),totals=t,detail=q)
    dest=out/'summary'
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,stage=stage,pins=lock),payload)
if __name__=='__main__':main(sys.argv[1])
