"""66A. Frozen outputs, identical measurement support where explicitly indicated."""
from pathlib import Path
import sys,gc,numpy as np,torch
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent,PIN
from r53_diffuse import solve
from r58_exchange import FINE,baseline
P=sha(Path(__file__).resolve())
OUT=J/'reports/66Tests'/P[:12]
LOCK=['c57a0c98aa07b193a001b01fd34379dcc0c668d0c8186c4208dc2d123f6c4d86','980ac4e067681a8e5d5fd8d74d8c932ffd9f0532e771de9def0c69fc4445d57b']
def source(n):
    group=int(list(A.DEV).index(n)%2);path=J/'results/R66A';folder=path/f'scan{n}'
    seal=read(path/(['even.json','odd.json'][group]),LOCK[group])[str(n)]
    R.match(folder/'verified.json',seal);sig=R.verify(folder);a=load(folder/'readout.npz')
    assert B.sig(a)==sig['hashes']
    return {t:T(x) for t,x in a.items()},seal
def apply(w,u,old,ref,bank):
    result={};traces={}
    for tag,(step,m) in bank.items():
        updated=ref|m
        val=torch.where(ref,old,torch.where(m,step,0.))
        assert torch.equal(val[ref],old[ref]) and torch.equal(val[~updated],torch.zeros_like(val[~updated])) and val.abs().max()<=12.00001
        trace=[];pos,t,mask,counts=k.refine39(0,w,u,dict(cycle=val,cycle_valid=updated),trace)
        state={f:k.rawsha(k.arr(x)) for f,x in dict(z=pos,T=t,mask=mask).items()}
        traces[tag]=dict(steps=trace,counts=counts,hashes=state)
        result[tag]=(val,updated,pos,counts['disagree'])
    return result,traces
def metrics(n,w,z,ref,result,d):
    R.put(d/'hashes.json',{t:k.rawsha(k.arr(x[2])) for t,x in result.items()})
    y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64);lab=Y.labels(n,w)
    rows=[];groups=dict(all=y>0,absent=~ref,observed=ref,weak=lab['weak'],reliable=lab['reliable'],edge=lab['edge'],smooth=lab['smooth'])
    for tag,(step,mask,position,conflict) in result.items():
        r=(z.double()*1000.+step.double()-y).abs();s=(position.double()*1000.-y).abs()
        if tag=='Fine':before=r;origin=s;oldpos=position
        for part,region in groups.items():
            sel=region&(y>0)
            avg=lambda a:float(a[sel].double().mean())
            gain=lambda u,v:avg(u.clamp_max(20.)-v.clamp_max(20.))
            rows.append(dict(scan=n,tag=tag,part=part,n=int(sel.sum()),add=int((mask&~ref&sel).sum()),total=int((mask&~ref).sum()),direct=gain(before,r),
                       L20=avg(s.clamp_max(20.)),gain=gain(origin,s),d1=100.*(avg(s<=1.)-avg(origin<=1.)),d5=100.*(avg(s<=5.)-avg(origin<=5.)),
                       changed=avg((position.double()-oldpos.double()).abs()*1000.),conflict=conflict))
        print('RESULT',n,tag,rows[-len(groups)],flush=True)
    R.table(d/'scores.csv',rows);R.put(d/'reference.json',pins)
def scan(n,d):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h);bank,pin=source(n);b=load(src/'stereo-U70/measurement.npz')
    req=dict(code=P,source=h,n=n,fine=FINE,pin=pin)
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    z=T(u['z']);im=T(np.stack(trip[2]))/255.;K=T(trip[0])
    base=baseline(n,w,K,im,u,z,b)['Fine'];old=base['cycle'];ref=base['cycle_valid']
    m=bank['pairs']>0;sh=bank['shuffled']>0
    choices={'Fine':(old,ref)}
    for tag in ('Symmetric','Plus','Minus','Singles'):choices[tag]=(bank[tag],m)
    choices.update(Wide=(bank['Singles'],bank['singles']>0),NoLayer=(bank['NoLayer'],bank['raw']>0),
                   Scramble=(bank['Scramble'],sh),PairedBoth=(bank['Symmetric'],sh&m),ShuffledBoth=(bank['Scramble'],sh&m))
    results,records=apply(w,u,old,ref,choices);R.put(d/'trace.json',records)
    path=J/'results/R54C';f=path/f'scan{n}';sig=read(f/'sealed.json',read(path/'dev-sealed.json',FINE)[str(n)])
    assert torch.equal(results['Fine'][2],T(load(R.match(f/'Fine-state.npz',sig['tables']['Fine-state.npz']))['z']))
    metrics(n,w,z,ref,results,d);R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main():
    assert __debug__
    eng.setup();k.precise();k.reset39();torch.set_num_threads(2)
    lock={};q=[]
    for n in S.DEV:
        d=OUT/f'scan{n}';scan(n,d);q+=S.A.table(d/'scores.csv');lock[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(q,['tag','part'],[t for t in q[0] if t not in ['scan','tag','part']])
    scene=S.summaries([t for t in q if t['part']=='all'],['tag','scan'],['gain','direct','d1','d5'])
    dest=OUT/'summary'
    for t,x in [('avg',avg),('scene',scene)]:S.compact(dest/'short',t,list(x[0]),x,7)
    S.record(dest,dict(code=P,lock=lock),dict(avg=avg,detail=q,scene=scene))
if __name__=='__main__':main()
