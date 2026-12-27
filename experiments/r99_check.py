"""R99A. Exact marginal shares of the 32 intervened source-only fields on a shared sample."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R99A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='a6507abd2164a039e4665f3a7bdd239d08707def0313de2e0a57d4257adc0521'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==63504 and int(idx.unique().numel())==63504
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];ends=[]
    metric=['g20','h1','h5','g200']
    for tag in ['Joint','Equal','Shifted','Diagonal']:
        obj=load(path/(tag+'.npz'))
        for stage,z in [('solver',T(obj['solver']).double()*1000.),('hit',T(obj['z']).double())]:
            assert z.shape==(32,len(y))
            err=(z-y).abs()
            for key,mask in [('all',seen),('weak',weak&seen),('reliable',rel&seen)]:
                e=err[:,mask]
                c=torch.stack([-e.clamp_max(20.).mean(1),100.*(e<=1.).double().mean(1),100.*(e<=5.).double().mean(1),-e.clamp_max(200.).mean(1)],1).cpu().numpy()
                assert np.isfinite(c).all()
                diff=c-c[:1]
                reg0=dict(scan=n,tag=tag,stage=stage,part=key)
                for i in range(32):
                    ends.append(dict(reg0,arm=i,n=int(mask.sum()),**dict(zip(metric,diff[i].tolist()))))
                tot=0.
                for j,name in enumerate(['start','support','depth','graph','target']):
                    val=sum((diff[i|(1<<j)]-diff[i])/(5*math.comb(4,bin(i).count('1'))) for i in range(32) if not (i&(1<<j)))
                    if name=='target' and stage=='solver':assert np.abs(val).max()<1.e-8
                    rows.append(dict(reg0,factor=name,**dict(zip(metric,val.tolist()))))
                    tot=tot+val
                assert np.abs(tot-diff[31]).max()<1.e-8
                rows.append(dict(reg0,factor='all',**dict(zip(metric,tot.tolist()))))
    print('OK',n,len(rows),len(ends),flush=True);return rows,ends,dict(path=v,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];arms=[];proof={}
    for n in S.DEV:
        rows,ends,v=scene(n);raw+=rows;arms+=ends;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(raw,['tag','stage','part','factor'],['g20','h1','h5','g200'])
    dest=J/'reports/99Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=raw,states=arms)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
