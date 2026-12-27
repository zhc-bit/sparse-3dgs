"""145A. Equal-weight comparison across scenes with six order replicates."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R145A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/'all.json')[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='a37c799dac1a26720aef633f3e76b69dfe80058ae4106f00be65ae2ed46eec27'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];metric=['g20','h1','h5','g200', 'cover']

    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    earlier=J/f'results/R133A/scan{n}'
    R.match(earlier/'verified.json',read(earlier.parent/'all.json')[str(n)]);R.verify(earlier)
    assert np.array_equal(load(earlier/'index.npz')['id'],k.arr(idx))
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))['hit']
        assert k.rawsha(a)==row['hash'] and a.shape==(7,4,len(y))
        prev=load(earlier/(tag+'.npz'))
        gap=max(float((a[:,j]!=prev[r]).mean(-1).max()) for j,r in [(0,'replay'),(3,'hit')])
        assert gap<=.005 and abs(gap-float(row['rate']))<1.e-9
        z=T(a).double()
        for ii,name in enumerate(NAMES):
            base=z[ii,0];rest=z[ii,1:]
            ok=(base>10)&(rest>10)&((rest-base).abs()<=6.*512/504)
            result=torch.cat((base[None],torch.where(ok,.5*(base+rest),base)),0)
            for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel),('common',seen&ok.all(0))]:
                assert mask.any()
                err=(result-y).abs()[:,mask]
                c=torch.stack([-err.clamp_max(20.).mean(-1),100.*(err<=1.).double().mean(-1),100.*(err<=5.).double().mean(-1),-err.clamp_max(200.).mean(-1),100.*(result[:,mask]>0).double().mean(-1)],-1).cpu().numpy()
                val=c-c[:1];ev=.5*(val[1]+val[3]-val[2]);op=val[3]-ev
                assert abs(ev+op-val[3]).max()<1.e-10
                assert np.isfinite(val).all()
                for key,vec in zip(['Foot','Opacity','Mid','FootShare','OpacityShare','Joint'],[val[1],val[2],val[3],ev,op,val[3]-val[1]-val[2]]):
                    rows.append(dict(scan=n,amp=tag[0],order=tag[1:],part=part,tag=name,arm=key,**dict(zip(metric,vec.tolist())),max_gap=gap,nvalid=int(mask.sum())))
    return rows,dict(path=v,ref=pins)
NAMES=['NativeOnly','Pile','MeanPile','PermPile','OptDepth','UniformLow','Linear']
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['all.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={}
    for n in S.DEV:
        rows,v=scene(n);raw+=rows;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()

    keys=['amp','part','tag','arm'];metrics=['g20','h1','h5','g200','cover','nvalid']
    detail=S.summaries(raw,['scan']+keys,metrics)
    avg=S.summaries(detail,keys,metrics)
    assert len(detail)==4*2*4*7*6 and len(raw)==48*4*7*6
    dest=J/'reports/145Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw)
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
