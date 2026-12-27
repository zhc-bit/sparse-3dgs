"""135A. Equal-weight comparison across scenes with six order replicates."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R135A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/'all.json')[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='f0e28e198e54ca71ec13bdcbdf42b4cbeba4fab07867d4abb4f0252d3333cee7'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    top=idx[(idx%672<671)&((idx//672)%504<503)][::7];corners=top[:,None]+top.new_tensor([0,1,672,673])
    ref=y.flatten()[corners];patches=[]
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];metric=['g20','h1','h5','g200', 'cover']
    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash']
        h=T(a['corners']).double()
        assert h.shape==(7,len(top),4) and (h[:,:,0]==T(a['hit'])[:,(idx%672<671)&((idx//672)%504<503)][:,::7]).all()
        dist=lambda q:torch.where((q>0.).all(-1),(q[...,0]-q[...,1]).abs(),torch.inf)
        diag=dist(h[:,:,[0,3]])<=dist(h[:,:,[1,2]])
        stat=torch.zeros(7,5,device=h.device,dtype=torch.float64)
        for k0,tri in enumerate(([0,2,3],[0,3,1],[0,2,1],[1,2,3])):
            xyz=h[:,:,tri];truth=ref[:,tri]
            selected=(diag if k0<2 else ~diag)&(truth>0).all(1)[None,:]
            lo=xyz.min(-1).values;hi=xyz.max(-1).values
            ok=selected&(lo>0)&((hi-lo)<=6.*512/504)
            err=(xyz-truth).abs().max(-1).values
            for j,cond in enumerate((selected,ok,ok&(err<=1.),ok&(err<=5.),ok&(err>20.))):
                stat[:,j]+=cond.sum(1)
        for name,f,v in zip(NAMES,a['faces'],stat.tolist()):
            num,accepted,h1,h5,bad=v;assert num>0 and accepted>0
            patches.append(dict(scan=n,amp=tag[0],tag=name,order=tag[1:],total=int(f),sample=int(num),keep=100*accepted/num,
                           h1=100*h1/num,h5=100*h5/num,bad=100*bad/num,wrongrate=100*bad/accepted))
        assert 0.<=float(row['reach'])<=1. and int(row['measured'])>0
        z=T(a['hit']).double();assert z.shape==(len(NAMES),len(y))
        for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel)]:
            e=(z-y).abs()[:,mask]
            c=torch.stack([-e.clamp_max(20.).mean(-1),100.*(e<=1.).double().mean(-1),100.*(e<=5.).double().mean(-1),-e.clamp_max(200.).mean(-1)],-1).cpu().numpy()
            c=np.column_stack((c,100.*(z[:,mask]>0).double().mean(-1).cpu().numpy()))
            assert np.isfinite(c).all()
            for name,val in zip(NAMES,c-c[:1]):
                rows.append(dict(scan=n,amp=tag[0],order=tag[1:],part=part,tag=name,**dict(zip(metric,val.tolist()))))
    return rows,dict(path=read(ROOT/"all.json")[str(n)],ref=pins),patches
NAMES=['Pile','Facet','Mass','Edges','Open','Reflect','Cover']
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['all.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={};faces=[]
    for n in S.DEV:
        rows,v,pt=scene(n);raw+=rows;faces+=pt;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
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
                if tag=='Facet':continue
                d=scores('Facet',amp,part)-scores(tag,amp,part);x,h,k5,y=d.mean(0)[:4]
                wins=int((d[:,0]>0).sum());loo=float((d[:,0].sum()-d[:,0].max())/3.)
                compare.append(dict(amp=amp,part=part,other=tag,g20=float(x),wins=wins,loo=loo,h1=float(h),h5=float(k5),g200=float(y),
                    full=int(x>=.005 and wins>=3 and loo>0. and h>=0 and y>=0)))
    dest=J/'reports/135Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,compare=compare)
    fd=S.summaries(faces,['amp','tag','scan'],['total','keep','h1','h5','bad','wrongrate'])
    payload.update(faces=faces,quality=S.summaries(fd,['amp','tag'],['total','keep','h1','h5','bad','wrongrate']))
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
