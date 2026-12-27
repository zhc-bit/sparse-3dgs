"""101A. Separate scored first-hit outcomes from sealed reconstructions."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R101A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='10f630b929851f95497e9f04e0edd8fe0897f07a5d565a93686a743f29555414'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==127008 and int(idx.unique().numel())==127008
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];metric=['g20','h1','h5','g200']
    trace=S.A.table(path/'detail.csv');assert len(trace)==35
    def get(key,t):
        data=load(path/(key+str(t)+'.npz'))['z']
        assert k.rawsha(data)==next(q['hash'] for q in trace if q['tag']==key and int(q['draw'])==t)
        return T(data).double()
    base=get('Origin',0)
    for t in range(17):
        if t:
            names=['ShuffleBoth','ShuffleS','ShuffleT']
            z=torch.cat([get('Null',t),get('Cross',t)])
        else:
            names=['Fine','Mean','Photo','Graph','GMean','Shared','Follow','Double','Direct']
            z=torch.cat([base,get('Solved',t),get('Direct',t)])
        assert z.shape==(len(names),len(y))
        for key,mask in [('all',seen),('weak',weak&seen),('reliable',rel&seen)]:
            e=(torch.cat([base[:1],z])-y).abs()[:,mask]
            c=torch.stack([-e.clamp_max(20.).mean(1),100.*(e<=1.).double().mean(1),100.*(e<=5.).double().mean(1),-e.clamp_max(200.).mean(1)],1).cpu().numpy()
            assert np.isfinite(c).all()
            for name,val in zip(names,c[1:]-c[:1]):
                rows.append(dict(scan=n,draw=t,part=key,tag=name,**dict(zip(metric,val.tolist()))))
    return rows,dict(path=v,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={}
    for n in S.DEV:
        rows,v=scene(n);raw+=rows;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    keys=['part','tag'];metrics=['g20','h1','h5','g200']
    detail=S.summaries(raw,['scan']+keys,metrics)
    avg=S.summaries(detail,keys,metrics)
    assert len(detail)==144 and len(raw)==684
    compare=[]
    def scores(t,part):
        v=[r for r in detail if r['tag']==t and r['part']==part]
        assert sorted(r['scan'] for r in v)==sorted(S.DEV)
        return np.array([[r[k] for k in metrics] for r in sorted(v,key=lambda r:r['scan'])])
    for part in ['all','weak','reliable']:
        for tag in ['Fine','Mean','Photo','Graph','GMean','Follow','Double','Direct','ShuffleBoth','ShuffleS','ShuffleT']:
            d=scores('Shared',part)-scores(tag,part);x,h,k5,y=d.mean(0)
            wins=int((d[:,0]>0).sum());loo=float((d[:,0].sum()-d[:,0].max())/3.)
            compare.append(dict(part=part,other=tag,g20=float(x),wins=wins,loo=loo,h1=float(h),h5=float(k5),g200=float(y),
                full=int(x>=.005 and wins>=3 and loo>0. and h>=0 and y>=0)))
    dest=J/'reports/101Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,compare=compare)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
