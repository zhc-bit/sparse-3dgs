"""133A. Equal-weight comparison across scenes with six order replicates."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R133A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/'all.json')[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='99bfaddc9d72060ed21cfca4a85d70f52c25b8a524875aaae0e9ced7149af407'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];metric=['g20','h1','h5','g200', 'cover']
    d=J/f'results/R129A1/scan{n}';R.match(d/'verified.json',read(d.parent/'all.json')[str(n)]);R.verify(d)
    assert np.array_equal(load(path/'index.npz')['id'],load(d/'index.npz')['id'])
    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash'] and k.rawsha(a['replay'])==row['replay']
        diff=(load(d/(tag+'.npz'))['hit']!=a['replay']).mean(-1)
        assert abs(float(row['rate'])-diff.max())<1.e-8
        print('REPLAY',n,tag,float(diff.max()),flush=True)
        assert diff.max()<=.005
        assert 0.<=float(row['reach'])<=1. and int(row['measured'])>0
        z=T(a['hit']).double();assert z.shape==(len(NAMES),len(y))
        for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel)]:
            e=(z-y).abs()[:,mask]
            c=torch.stack([-e.clamp_max(20.).mean(-1),100.*(e<=1.).double().mean(-1),100.*(e<=5.).double().mean(-1),-e.clamp_max(200.).mean(-1)],-1).cpu().numpy()
            c=np.column_stack((c,100.*(z[:,mask]>0).double().mean(-1).cpu().numpy()))
            assert np.isfinite(c).all()
            for name,val in zip(NAMES,c-c[:1]):
                rows.append(dict(scan=n,amp=tag[0],order=tag[1:],part=part,tag=name,**dict(zip(metric,val.tolist()))))
    return rows,dict(path=v,ref=pins)
NAMES=['NativeOnly','Pile','MeanPile','PermPile','OptDepth','UniformLow','Linear']
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['all.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={}
    for n in S.DEV:
        rows,v=scene(n);raw+=rows;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    keys=['amp','part','tag'];metrics=['g20','h1','h5','g200', 'cover']
    detail=S.summaries(raw,['scan']+keys,metrics)
    avg=S.summaries(detail,keys,metrics)
    assert len(detail)==168 and len(raw)==1008
    compare=[]
    def scores(t,amp,part):
        v=[r for r in detail if r['tag']==t and r['amp']==amp and r['part']==part]
        assert sorted(r['scan'] for r in v)==sorted(S.DEV)
        return np.array([[r[k] for k in metrics] for r in sorted(v,key=lambda r:r['scan'])])
    for amp in 'UC':
        for part in ['all','weak','reliable']:
            for tag in NAMES:
                if tag=='Pile':continue
                d=scores('Pile',amp,part)-scores(tag,amp,part);x,h,k5,y=d.mean(0)[:4]
                wins=int((d[:,0]>0).sum());loo=float((d[:,0].sum()-d[:,0].max())/3.)
                compare.append(dict(amp=amp,part=part,other=tag,g20=float(x),wins=wins,loo=loo,h1=float(h),h5=float(k5),g200=float(y),
                    full=int(x>=.005 and wins>=3 and loo>0. and h>=0 and y>=0)))
    dest=J/'reports/133Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,compare=compare)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
