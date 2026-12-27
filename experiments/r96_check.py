"""Post-seal source scoring for the derivative of shared motion."""
from pathlib import Path
import gc,numpy as np,torch
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent
P=sha(Path(__file__).resolve());ROOT=J/'results/R96A'
def one(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    seen=y>0.;rows=[];tags=['Fine','Full','Joint','Diagonal','Post','Equal','Shifted']
    assert r['request']['program']=='89e8595929a247fac36b35bd5154c847daa53865d6014d69a450b86447ba99a0' and r['request']['arms']==tags
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    weak=T(reg['weak']).bool();reliable=T(reg['reliable']).bool()
    old={}
    for tag in tags:
        obj=load(path/(tag+'.npz'))
        for stage,z in [('motion',T(w['center'])*1000.+T(obj['step'])),('solver',T(obj['solver'])*1000.),('hit',T(obj['hit']))]:
            assert z.shape==y.shape==weak.shape
            if tag=='Fine':old[stage]=z
            before=(old[stage].double()-y).abs();after=(z.double()-y).abs()
            e0=before.clamp_max(20.);e1=after.clamp_max(20.)
            for part,pool in [('all',seen),('weak',weak),('reliable',reliable)]:
                m=seen&pool
                avg=lambda x:float(x.double()[m].mean())
                rows.append(dict(scan=n,tag=tag,stage=stage,part=part,loss=avg(e1),gain=avg(e0-e1),
                    L200=avg(before.clamp_max(200.)-after.clamp_max(200.)),h1=100.*(avg(after<=1.)-avg(before<=1.)),
                    h5=100.*(avg(after<=5.)-avg(before<=5.)),harm=100.*avg((before<=5.)&(after>5.)),
                    help=100.*avg((before>5.)&(after<=5.)),miss=100.*avg(z<=0.)))
    return rows,dict(lock=v,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];lock={}
    for n in S.DEV:
        r,p=one(n);raw+=r;lock[str(n)]=p;gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(raw,['tag','stage','part'],['loss','gain','L200','h1','h5','harm','help','miss'])
    comp=[]
    def readout(t):
        def d(s,p,k):
            z=[x[k] for x in raw if x['tag']==t and x['stage']==s and x['part']==p];assert len(z)==4;return z
        return np.array([d('hit','all','gain'),d('hit','all','h1'),d('solver','weak','gain')])
    for tag in ['Fine','Full','Diagonal','Post','Equal','Shifted']:
        a=readout('Joint')-readout(tag);x,y,z=a.mean(1)
        l=(a[0].sum()-a[0].max())/3.;wins=int((a[0]>0).sum())
        comp.append(dict(parent=tag,gain=float(x),wins=wins,loo=float(l),h1=float(y),weak=float(z),passed=int(x>=.005 and l>0 and wins>=3 and y>=0 and z>=0)))
    dest=J/'reports/96Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=raw,compare=comp)
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
