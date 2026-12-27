"""136A. Equal-weight comparison across scenes with six order replicates."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
from itertools import permutations
P=sha(Path(__file__).resolve());ROOT=J/'results/R136A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/'all.json')[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='fd41324b8f76df0c3145e01940a0dd15d0c3067d62103a88924980a959f115e7'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];metric=['g20','h1','h5','g200', 'cover']
    d=J/f'results/R130A/scan{n}';R.match(d/'verified.json',read(d.parent/'all.json')[str(n)])
    assert R.verify(d)['request']['program']=='533b2f0ddcec1be98edb39c46df09d43ffe1cc6894645a75a5f2d581f2628680'
    assert np.array_equal(load(path/'index.npz')['id'],load(d/'index.npz')['id'])
    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash']
        diff=(load(d/(tag+'.npz'))['hit'][[1,4,3,2]]!=a['hit'][[0,1,6,7]]).mean(-1)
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
NAMES=['Original','Mapping','Start','MapStart','Center','MapCenter','StartCenter','All']
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['all.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={}
    for n in S.DEV:
        rows,v=scene(n);raw+=rows;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    keys=['amp','part','tag'];metrics=['g20','h1','h5','g200', 'cover']
    detail=S.summaries(raw,['scan']+keys,metrics)
    avg=S.summaries(detail,keys,metrics)
    assert len(detail)==192 and len(raw)==1152
    compare=[]
    def scores(t,amp,part):
        v=[r for r in detail if r['tag']==t and r['amp']==amp and r['part']==part]
        assert sorted(r['scan'] for r in v)==sorted(S.DEV)
        return np.array([[r[k] for k in metrics] for r in sorted(v,key=lambda r:r['scan'])])
    for amp in 'UC':
        for part in ['all','weak','reliable']:
            z=np.stack([scores(t,amp,part) for t in NAMES]);s=np.zeros_like(z[:3])
            for order in permutations(range(3)):
                i=0
                for v in order:
                    j=i|(1<<v);s[v]+=(z[j]-z[i])/6.;i=j
            assert np.abs(s.sum(0)-z[7]+z[0]).max()<1.e-9
            def push(k,x):
                compare.append(dict(amp=amp,part=part,component=k,**dict(zip(metrics,x.mean(0).tolist())),
                    wins=int((x[:,0]>0).sum()),loo=float((x[:,0].sum()-x[:,0].max())/3.)))
            for name,x in zip(['Mapping','Start','Center','All'],[*s,z[7]-z[0]]):push(name,x)
            for i,cond in [(0,'Old'),(1,'New')]:
                push(cond+'Start',.5*(z[i+2]-z[i]+z[i+6]-z[i+4]))
                push(cond+'Center',.5*(z[i+4]-z[i]+z[i+6]-z[i+2]))
                push(cond+'Interact',z[i+6]+z[i]-z[i+4]-z[i+2])
    dest=J/'reports/136Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,compare=compare)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
