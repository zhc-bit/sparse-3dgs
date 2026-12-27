"""116A. Equal-weight comparison across scenes with six order replicates."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R116A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='adcd9b43068d2c839534e2efa7088fb43425b547b278d49477bfe804c14dd749'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];metric=['g20','h1','h5','g200','pos20','pos1','mm']
    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash']
        assert float(row['doseError'])<.001 and float(row['fall'])>0. and float(row['worst'])>-.002
        xx=T(a['solver']).double();assert xx.shape==(len(NAMES),len(y))
        assert 0<int(row['cross'])<=int(row['moved'])<=int(row['heard'])
        assert 0<int(row['distinct'])<=int(row['heard']) and float(row['Fine'])==0.
        z=T(a['hit']).double();assert z.shape==(len(NAMES),len(y))
        for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel)]:
            e=(z-y).abs()[:,mask]
            c=torch.stack([-e.clamp_max(20.).mean(-1),100.*(e<=1.).double().mean(-1),100.*(e<=5.).double().mean(-1),-e.clamp_max(200.).mean(-1)],-1).cpu().numpy()
            e=(xx-y).abs()[:,mask]
            c=np.column_stack((c,-e.clamp_max(20.).mean(-1).cpu().numpy(),100.*(e<=1.).double().mean(-1).cpu().numpy(),[float(row[t]) for t in NAMES]))
            assert np.isfinite(c).all()
            for name,val in zip(NAMES,c-c[:1]):
                rows.append(dict(scan=n,amp=tag[0],order=tag[1:],part=part,tag=name,**dict(zip(metric,val.tolist()))))
    return rows,dict(path=v,ref=pins)
NAMES=['Fine','Marginal','Direct','Robust','Expect','Dose','Shuffle']
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={}
    for n in S.DEV:
        rows,v=scene(n);raw+=rows;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    keys=['amp','part','tag'];metrics=['g20','h1','h5','g200','pos20','pos1','mm']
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
                if tag=='Marginal':continue
                d=scores('Marginal',amp,part)-scores(tag,amp,part);x,h,k5,y=d.mean(0)[:4]
                wins=int((d[:,0]>0).sum());loo=float((d[:,0].sum()-d[:,0].max())/3.)
                compare.append(dict(amp=amp,part=part,other=tag,g20=float(x),wins=wins,loo=loo,h1=float(h),h5=float(k5),g200=float(y),
                    full=int(x>=.005 and wins>=3 and loo>0. and h>=0 and y>=0)))
    dest=J/'reports/116Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,compare=compare)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
