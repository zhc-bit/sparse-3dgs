"""64A/B. Paired post-seal checks, with exact weight and same support controls."""
from pathlib import Path
import sys,gc,numpy as np,torch
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent,PIN
from r53_diffuse import solve
from r58_exchange import FINE,baseline
P=sha(Path(__file__).resolve())
OUT=J/'reports/64Tests'/P[:12]
LOCK=['fcf9dd3fb6ef1bbfc27632c9d95b7192b643cd9610943efe8ec77dbc1d7816de','ce49f35dbf3e16b8503017e68a4ea68dc6e45adca6a51e2533b3b24297d96c62']
def get(n,stage):
    group=int(list(A.DEV).index(n)%2);path=J/('results/R64'+stage)
    folder=path/f'scan{n}'
    seal=read(path/(['even.json','odd.json'][group]),LOCK[group] if stage=='A' else None)[str(n)]
    R.match(folder/'verified.json',seal);sig=R.verify(folder)
    vals=load(folder/('moments.npz' if stage=='A' else 'estimates.npz'));assert sig['hashes']==B.sig(vals)
    return vals,seal
def scan(n,stage,d):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h);bank,pin=get(n,'A');b=load(src/'stereo-U70/measurement.npz')
    extra=None
    if stage=='B':extra,other=get(n,'B')
    req=dict(code=P,source=h,stage=stage,n=n,fine=FINE,a=pin,b=other if extra else None)
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    z=T(u['z']);im=T(np.stack(trip[2]))/255.;K=T(trip[0])
    base=baseline(n,w,K,im,u,z,b)['Fine']
    old=base['cycle'];ref=base['cycle_valid'];mask=ref.float()
    p=T(bank['count'])/729.;shift=T(bank['mean']);prob=mask*p
    same=torch.zeros_like(prob);shuffled=same.clone()
    gen=torch.Generator(device=z.device).manual_seed(640100+n)
    for i,m in enumerate(ref):
        vec=prob[i,m];same[i,m]=vec.double().mean().float()
        shuffled[i,m]=vec[torch.randperm(len(vec),generator=gen,device=z.device)]
    assert torch.equal(prob>0.,ref) and torch.equal(shuffled>0.,ref)
    assert torch.allclose(same.double().sum((1,2)),prob.double().sum((1,2)),rtol=1.e-6,atol=1.e-6)
    labels={};trace={}
    if stage=='A':
        conditions=dict(Fine=(old,mask),Marginal=(shift,prob),Location=(shift,mask),Rate=(old,prob),
            Uniform=(shift,same),Shuffle=(shift,shuffled),U70=(T(b['d']),T(b['valid']).float()))
    else:conditions=dict(Fine=(old,mask),Marginal=(shift,prob),OpenMean=(shift,p))
    for tag,(obs,r) in conditions.items():
        labels[tag],trace[tag]=solve(w,u,obs,r)
    finepath=J/f'results/R54C/scan{n}';lock=read(finepath/'sealed.json',read(finepath.parent/'dev-sealed.json',FINE)[str(n)])
    assert torch.equal(z+.001*labels['Fine'],T(load(R.match(finepath/'Fine-state.npz',lock['tables']['Fine-state.npz']))['z']))
    if extra:
        for tag in ['All','Nominal']:labels[tag]=labels['Fine']+T(extra[tag+'move'])
    R.put(d/'solves.json',dict(histories=trace,outputs={t:k.rawsha(k.arr(a)) for t,a in labels.items()}))
    y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64);lab=Y.labels(n,w)
    error={t:((z+.001*a).double()*1000.-y).abs() for t,a in labels.items()}
    groups=dict(all=y>0,reliable=lab['reliable'],weak=lab['weak'],edge=lab['edge'],absent=~ref,never=p==0.,always=p==1.,variable=(p>0.)&(p<1.))
    rows=[];pieces=[]
    for part,reg in groups.items():
        m=reg&(y>0)
        if not m.any():continue
        def avg(x):return float(x[m].double().mean())
        f=error['Fine'];l=labels['Fine']
        for tag,a in error.items():
            vs=f.clamp_max(20.)-a.clamp_max(20.)
            rows.append(dict(scan=n,tag=tag,part=part,n=int(m.sum()),L20=avg(a.clamp_max(20.)),gain=avg(vs),delta1=100.*(avg(a<=1.)-avg(f<=1.)),
                 hit1=100.*avg(a<=1.),mae=avg(abs(labels[tag]-l)),d5=100.*(avg(a<=5.)-avg(f<=5.))))
        if extra:
            for tag,against in [('All','OpenMean'),('Nominal','Marginal')]:
                var,own,other,inter=[T(extra[tag+x]) for x in ['var','same','other','interaction']]
                assert (own+other+inter-var).abs().max()<1.e-4
                pieces.append(dict(scan=n,tag=tag,part=part,p=avg(p),std=avg(var.sqrt()),var=avg(var),own=avg(own),other=avg(other),
                    interaction=avg(inter),mismatch=avg(abs(labels[tag]-labels[against])),gain=avg(error[against].clamp_max(20.)-error[tag].clamp_max(20.))))
    print('RESULT',n,[(t['tag'],round(t['gain'],7)) for t in rows if t['part']=='all'],flush=True)
    R.table(d/'scores.csv',rows)
    if extra:R.table(d/'decomp.csv',pieces)
    R.put(d/'reference.json',pins);R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main(stage):
    assert __debug__ and stage in ['A','B']
    eng.setup();k.precise();k.reset39();torch.set_num_threads(2)
    root=OUT/stage;lock={};q=[];sub=[]
    for n in S.DEV:
        d=root/f'scan{n}';scan(n,stage,d);q+=S.A.table(d/'scores.csv');lock[str(n)]=sha(d/'verified.json')
        if stage=='B':sub+=S.A.table(d/'decomp.csv')
        gc.collect();torch.cuda.empty_cache()
    desc=lambda x:S.summaries(x,['tag','part'],[a for a in x[0] if a not in ['scan','part','tag']])
    res=dict(avg=desc(q),detail=q)
    if sub:res.update(variance=desc(sub),parts=sub)
    dest=root/'summary'
    for t,x in res.items():S.compact(dest/'short',t,list(x[0]),x,7)
    S.record(dest,dict(code=P,stage=stage,lock=lock),res)
if __name__=='__main__':main(sys.argv[1])
