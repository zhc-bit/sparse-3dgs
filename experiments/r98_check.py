"""Source scoring after sealed optical-support controls."""
from pathlib import Path
import gc,numpy as np,torch
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent
P=sha(Path(__file__).resolve());ROOT=J/'results/R98A'
def one(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path);assert r['request']['program']=='b94ea2586c2981da8d38b502edb50e5829d01e1052332b6106bf31310d47db56'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    a=load(path/'baseline.npz');z=T(a['z']);pool=T(a['free']).bool();seen=y>0.
    e0=(z.double()-y).abs().clamp_max(20.);rows=[]
    steps=S.A.table(path/'detail.csv');assert len(steps)==52
    l0=(z.double()-y).abs().clamp_max(200.)
    for draw in range(25):
        data=load(path/f'grid{draw}.npz')
        take=pool
        for item in [t for t in steps if int(t['draw'])==draw]:
            label=item['tag'];value=a['z'].copy()
            value.flat[np.cumsum(data[label+'Id'])]=data[label+'Val']
            assert k.rawsha(value)==item['hash']
            depth=T(value);e1=(depth.double()-y).abs().clamp_max(20.)
            l1=(depth.double()-y).abs().clamp_max(200.)
            regions=[('all',seen),('selected',take),('remainder',~pool)]

            for part,mask in regions:
                m=mask&seen;avg=lambda x:float(torch.where(m,x.double(),0.).sum()/m.sum())
                rows.append(dict(scan=n,arm="permuted" if draw else "full",tag=label,part=part,draw=draw,events=int(item['num']),base=avg(e0),
                      delta=avg(l0-l1),gain=avg(e0-e1),h1=100*(avg(e1<=1.)-avg(e0<=1.)),help=100*avg(e1<e0),
                      harm=100*avg(e1>e0),changed=100*avg(depth!=z),miss=100*(avg(depth<=0.)-avg(z<=0.))))
    print('EVALUATED',n,len(rows),r['mismatch'],flush=True)
    return rows,dict(verified=v,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];lock={}
    for n in S.DEV:
        r,p=one(n);raw+=r;lock[str(n)]=p;gc.collect();torch.cuda.empty_cache()
    keys=['arm','tag','part'];fields=['delta','events','base','gain','h1','help','harm','changed','miss']
    detail=S.summaries(raw,['scan']+keys,fields)
    avg=S.summaries(detail,keys,fields)
    dest=J/'reports/98Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw)
    compare=[]
    def scores(tag):
        b=[t for t in detail if t['tag']==tag and t['part']=='all']
        assert sorted(t['scan'] for t in b)==sorted(S.DEV)
        return np.array([[t[k] for k in ['gain','delta','h1']] for t in sorted(b,key=lambda x:x['scan'])])
    for tag in ['Repeat','Direct','Reverse','Perm','PermDirect']:
        v=scores('Graph')-scores(tag)
        x,y,z=v.mean(0)
        wins=int((v[:,0]>0).sum());loo=(v[:,0].sum()-v[:,0].max())/3.
        compare.append(dict(other=tag,L20=float(x),wins=wins,loo=float(loo),L200=float(y),h1=float(z),
            passed=int(x>=.005 and wins>=3 and loo>0 and y>=0 and z>=0)))
    payload['compare']=compare
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
