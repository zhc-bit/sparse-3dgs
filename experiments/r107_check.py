"""107A. Equal-weight comparison across scenes with six order replicates."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R107A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='44abfa59d07335fe1bf1de981dae8eb991167335ca33a5e35597cd947f13555c'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    truth=y.flatten();y=truth[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    rows=[];local=[];metric=['g20','h1','h5','g200']
    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash']
        pts=T(a['pts'],torch.int64);z0=T(a['near']).double();u=truth[pts];exist=u>0.
        assert z0.shape==(7,len(u)) and len(u)==int(row['Bridge']) and len(pts)==len(pts.unique())
        assert torch.all((z0[0]-z0[2]).abs()>=11.999)
        for j,t in enumerate(['Init','OldS','Measure','NewS','Fine','Bridge','Direct']):
            e=(z0[j]-u).abs()[exist]
            ref=(z0[0]-u).abs()[exist]
            local.append(dict(scan=n,amp=tag[0],order=tag[1:],kind=t,added=len(u),valid=len(e),far=int((ref>12.).sum()),
                err20=float(e.clamp_max(20.).sum()),err200=float(e.clamp_max(200.).sum()),good=int((e<=1.).sum()),within=int((e<=5.).sum()),
                fixed=int(((ref>12.)&(e<=5.)).sum()),damaged=int(((ref<=5.)&(e>12.)).sum())))
        z=T(a['hit']).double();assert z.shape==(len(NAMES),len(y))
        for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel)]:
            e=(z-y).abs()[:,mask]
            c=torch.stack([-e.clamp_max(20.).mean(-1),100.*(e<=1.).double().mean(-1),100.*(e<=5.).double().mean(-1),-e.clamp_max(200.).mean(-1)],-1).cpu().numpy()
            assert np.isfinite(c).all()
            for name,val in zip(NAMES,c-c[:1]):
                rows.append(dict(scan=n,amp=tag[0],order=tag[1:],part=part,tag=name,**dict(zip(metric,val.tolist()))))
    return rows,local,dict(path=v,ref=pins)
NAMES=['Fine','Bridge','Wide','One','Direct','Clip','OnlyS','OnlyT','Shuffle']
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={};near=[]
    for n in S.DEV:
        rows,q,v=scene(n);raw+=rows;near+=q;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    keys=['amp','part','tag'];metrics=['g20','h1','h5','g200']
    detail=S.summaries(raw,['scan']+keys,metrics)
    avg=S.summaries(detail,keys,metrics)
    assert len(detail)==216 and len(raw)==1296 and len(near)==336
    compare=[]
    def scores(t,amp,part):
        v=[r for r in detail if r['tag']==t and r['amp']==amp and r['part']==part]
        assert sorted(r['scan'] for r in v)==sorted(S.DEV)
        return np.array([[r[k] for k in metrics] for r in sorted(v,key=lambda r:r['scan'])])
    for amp in 'UC':
        for part in ['all','weak','reliable']:
            for tag in NAMES:
                if tag=='Bridge':continue
                d=scores('Bridge',amp,part)-scores(tag,amp,part);x,h,k5,y=d.mean(0)
                wins=int((d[:,0]>0).sum());loo=float((d[:,0].sum()-d[:,0].max())/3.)
                compare.append(dict(amp=amp,part=part,other=tag,g20=float(x),wins=wins,loo=loo,h1=float(h),h5=float(k5),g200=float(y),
                    full=int(x>=.005 and wins>=3 and loo>0. and h>=0 and y>=0)))
    local=[]
    for amp in 'UC':
        for kind in ['Init','OldS','Measure','NewS','Fine','Bridge','Direct']:
            a=[x for x in near if x['amp']==amp and x['kind']==kind]
            assert len(a)==24
            def total(k):return sum(q[k] for q in a)
            count=max(1,total('valid'))
            local.append(dict(amp=amp,kind=kind,added=total('added')/24,seen=total('valid'),far=total('far'),
                L20=total('err20')/count,L200=total('err200')/count,h1=100*total('good')/count,h5=100*total('within')/count,
                fixed=total('fixed'),damaged=total('damaged')))
    dest=J/'reports/107Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,compare=compare,near=near,local=local)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
