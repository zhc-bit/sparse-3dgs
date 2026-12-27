"""Score paired optical refits after sealing; record per-scene variation
and measure unused ray spillover. No fitting, no parameters are updated."""
from pathlib import Path
import gc,numpy as np,torch
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent
P=sha(Path(__file__).resolve());ROOT=J/'results/R71A'
def one(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    a=load(path/'baseline.npz');z=T(a['z']);pool=T(a['pool']).bool();seen=y>0.
    e0=(z.double()-y).abs().clamp_max(20.);rows=[]
    steps=S.A.table(path/'detail.csv');assert len(steps)==131
    for draw in range(-1,32):
        data=load(path/f'grid{draw}.npz')
        take=lambda name:T(np.unpackbits(data[name]).reshape(z.shape)).bool()
        sel=take('sel');rnd=take('rnd')
        assert not (sel&~pool).any() and sel.sum()==rnd.sum()
        if draw<0:assert torch.equal(sel,pool)
        for item in [t for t in steps if int(t['draw'])==draw]:
            label=item['tag']
            value=a['z'].copy()
            value.flat[data[label+'Id']]=data[label+'Val']
            assert k.rawsha(value)==item['hash']
            depth=T(value);e1=(depth.double()-y).abs().clamp_max(20.)
            for part,mask in [('all',seen),('selected',sel),('held',pool&~sel),('remainder',~pool)]:
                if draw<0 and part=='held':continue
                m=mask&seen;avg=lambda x:float(torch.where(m,x.double(),0.).sum()/m.sum())
                rows.append(dict(scan=n,tag=label,part=part,run='full' if draw<0 else 'half',draw=draw,
                    base=avg(e0),gain=avg(e0-e1),h1=100*(avg(e1<=1.)-avg(e0<=1.)),
                    help=100*avg(e1<e0),harm=100*avg(e1>e0),changed=100*avg(depth!=z),
                    miss=100*(avg(depth<=0.)-avg(z<=0.))))
    print('EVALUATED',n,len(rows),r['mismatch'],flush=True)
    return rows,dict(verified=v,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];lock={}
    for n in S.DEV:
        r,p=one(n);raw+=r;lock[str(n)]=p;gc.collect();torch.cuda.empty_cache()
    keys=['tag','part','run'];fields=['base','gain','h1','help','harm','changed','miss']
    detail=S.summaries(raw,['scan']+keys,fields)
    avg=S.summaries(detail,keys,fields)
    pairs=[]
    for n in S.DEV:
        for part in ['all','selected','held','remainder']:
            u=[v for v in raw if v['scan']==n and v['part']==part and v['run']=='half']
            get=lambda t:np.array([x['gain'] for x in u if x['tag']==t])
            for tag in ['Same','Shuffled','Random']:
                delta=get('Real')-get(tag);assert len(delta)==32
                pairs.append(dict(scan=n,part=part,other=tag,diff=delta.mean().item(),std=delta.std(ddof=1).item(),
                    wins=int((delta>0.).sum()),lo=delta.min().item(),hi=delta.max().item()))
    dest=J/'reports/71Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,pairs=pairs,raw=raw)
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
