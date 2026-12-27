"""118A. Equal-weight comparison across scenes with six order replicates."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R118A'
def scene(n,jumps):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);v0=v;r=R.verify(path)
    assert r['request']['program']=='b7cdeec14e59a286a7fee1dff1d806a4bb775fc19dfd7a6e79839a5f867135b1'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]

    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    rows=[]
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash']
        z=T(a['hit']).double().view(2,10,-1);assert z.shape==(2,10,len(y))
        for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel)]:
            for val,g in zip(z,['Base','Fine']):
                v=val[:,mask];e=(v-y[mask]).abs()
                score=torch.stack([-e.clamp_max(20.).mean(-1),100.*(e<=1.).double().mean(-1),-e.clamp_max(200.).mean(-1),100.*(v>0.).double().mean(-1)],-1)
                def diff(i,j):return score[i]-score[j]
                train=.5*(diff(2,0)+diff(3,1));readout=.5*(diff(1,0)+diff(3,2))
                assert float((train+readout-diff(3,0)).abs().max())<1.e-8
                pieces=dict(Train=train,Read=readout,Total=diff(3,0),OnlyFit=diff(2,0),OnlyRead=diff(1,0),
                     Low=diff(5,4),High=diff(7,6),Mid=diff(9,8))
                active=(v[0]>0)&(v[3]>0);dz=v[3]-v[0]
                pct=lambda m:float(m.double().mean()*100.)
                jumps.append(dict(scan=n,amp=tag[0],setting=g,order=tag[1:],part=part,
                    new_miss=pct((v[0]>0)&(v[3]<=0)),new_hit=pct((v[3]>0)&(v[0]<=0)),
                    move_front=pct(active&(dz<0)),move_back=pct(active&(dz>0)),
                    jump_front=pct(active&(dz< -2.5)),jump_back=pct(active&(dz>2.5))))
                for name,d in pieces.items():
                    x,y0,q,c=d.tolist()
                    rows.append(dict(scan=n,amp=tag[0],setting=g,order=tag[1:],part=part,test=name,g20=x,h1=y0,g200=q,cover=c))
    return rows,dict(path=v0,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={};jumps=[]
    for n in S.DEV:
        a,v=scene(n,jumps);raw+=a;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    keys=['amp','setting','part','test'];mt=['g20','h1','g200','cover']
    detail=S.summaries(raw,['scan']+keys,mt);avg=S.summaries(detail,keys,mt)
    assert len(raw)==2304 and len(detail)==384 and len(avg)==96
    for row in avg:
        m=[q['g20'] for q in detail if all(row[k]==q[k] for k in keys)];assert len(m)==4
        row.update(wins=sum(int(x>0.) for x in m),loo=(sum(m)-max(m))/3.)
    jp=['amp','setting','part'];mm=['new_miss','new_hit','move_front','move_back','jump_front','jump_back']
    jump=S.summaries(jumps,jp,mm)
    assert len(jumps)==288 and len(jump)==12
    dest=J/'reports/118Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,jump=jump,jumps=jumps)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
