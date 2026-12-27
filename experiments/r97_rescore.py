"""Post-seal source scoring for the derivative of shared motion."""
from pathlib import Path
import gc,numpy as np,torch
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent
P=sha(Path(__file__).resolve());ROOT=J/'results/R97A'
def one(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    seen=y>0.;rows=[];tags=['Fine','Full']+[i+q for q in ('012','021','102','120','201','210') for i in ('C','U')]
    assert r['request']['program']=='9f217089db5e2800aab145607387b48e6ea9b636221d04e04043a3d5aee570ae' and r['request']['arms']==tags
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
    summary=[]
    for order in ['012','021','102','120','201','210']:
        for i,n in enumerate(S.DEV):
            full=readout('C'+order)[:,i];fine=readout('U'+order)[:,i]
            comp.append(dict(order='P'+order,scan=n,full=float(full[0]),fine=float(fine[0]),gain=float(fine[0]-full[0]),h1=float(fine[1]-full[1]),weak=float(fine[2]-full[2])))
    for n in list(S.DEV)+[0]:
        vals=[r for r in comp if not n or r['scan']==n];t=np.array([[v[k] for k in ('gain','h1','weak','full','fine')] for v in vals])
        if not n:t=t.reshape(6,4,5).mean(1)
        z=t[:,0]
        summary.append(dict(scan=int(n),avg=float(z.mean()),lo=float(z.min()),hi=float(z.max()),wins=int((z>0).sum()),h1=float(t[:,1].mean()),weak=float(t[:,2].mean()),rangeC=float(np.ptp(t[:,3])),rangeU=float(np.ptp(t[:,4]))))
    dest=J/'reports/97Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=raw,compare=comp,stability=summary)
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
