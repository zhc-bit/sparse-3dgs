"""45C6. Treat reciprocal stereo as a second range measurement. Never load reference depth."""
from . import r45_support as S, r45_decision as D
from .r45_support import W,H,B,P,R,rec,meta,np,argparse,SOURCES,time,Path,home
from .r45_decision import A
def read(t,h):
    d=home(t,'support');rec.match(d/'verified.json',h);q=rec.verify(d)
    req=q['request']
    assert req['stereo']==S.S.STEREO and req['old']==W.G.LOCK and req['new']==W.NEW
    for key,digest in req['code'].items():rec.match(Path(__file__).parent/key,digest)
    return H.records(d,q,'positions.csv')
def eligible(l,flag,count,loss):
    take=np.zeros_like(flag)
    for lab in np.unique(l):
        ix=l==lab;idx=np.flatnonzero(ix&flag);m=int((ix&count).sum())
        assert len(idx)>=m
        take[idx[np.argsort(loss[idx],kind='stable')[:m]]]=True
    assert np.array_equal(np.bincount(l[count],minlength=4),np.bincount(l[take],minlength=4))
    return take
def proposals(l,z,y,sd,axis,g):
    assert (g['valid']==((g['Lok']+g['Rok']>0)&(g['clash']==0))).all()
    obs=g['valid']>0
    real=np.where(obs,g['stereo']-z,0.)
    model=y['MarLocal']-z
    def clip(d):return np.clip(.25*d,-.006,.006)
    def agree(d):return obs&(d*real>0.)&(abs(d-real)<=.005)
    def mask(m,d):return np.where(m,d,0.)
    def fuse(d):return mask(agree(d),np.sign(d)*np.minimum(abs(clip(d)),abs(clip(real))))
    keep=agree(model)
    sigma=sd/axis
    low=np.zeros(len(z),bool)
    for c in np.unique(l):
        group=l==c;low[group]=sigma[group]<=np.median(sigma[group])
    out=dict(K=np.zeros(len(z)),Stereo=clip(real),Double=mask(g['dual']>0,clip(real)),
         LowDec=mask(low,clip(model)),Joint=fuse(model),SourceSame=mask(keep,clip(real)),
         DecSame=mask(keep,clip(model)),MeanSame=mask(keep,clip(.5*(real+model))),
         ByMAD=mask(eligible(l,real!=0.,keep,g['mad']),clip(real)),
         ByNoise=mask(eligible(l,model!=0.,keep,sigma),clip(model)),
         StereoByNoise=mask(eligible(l,real!=0.,keep,sigma),clip(real)),
         Shift=fuse(y['MisalignLocal']-z),Plane=fuse(y['Plane']-z),
         Full=real,Left=mask(g['Lok']>0,clip(g['Lz']-z)),Right=mask(g['Rok']>0,clip(g['Rz']-z)))
    for label,shift in out.items():
        assert np.isfinite(shift).all() and (label=='Full' or abs(shift).max()<=.006)
    for name in ('SourceSame','DecSame','MeanSame'):assert np.array_equal(out[name]!=0,keep)
    for name in ('ByMAD','ByNoise','StereoByNoise'):assert np.count_nonzero(out[name])==int(keep.sum())
    assert ((out['Joint']*real>=0)&(out['Joint']*model>=0)).all()
    assert (abs(out['Joint'])<=abs(out['Stereo'])).all()
    assert not np.any(keep&(g['clash']>0))
    return out,dict(K=z,factual=y['MarLocal'],decQ=clip(model),mis=y['MisalignLocal'],plane=y['Plane'],
           spread=sigma,accepted=keep,observed=obs,real=real,axis=axis)
def run(t,h,c):
    start=time.monotonic();p=W.book('withdraw1');rec.match(p/'verified.json',c)
    lock=rec.verify(p)['request'];assert lock['fresh']==W.NEW and lock['original']==W.G.LOCK and lock['n']==3981
    positions=read(t,h);d=home(t,'bridge')
    req=dict(observed=h,masks=c,tag=t,**meta(__file__,S.__file__,D.__file__,W.__file__,H.__file__,A.__file__))
    rec.put(d/'request.json',req)
    pred=[];debug=[];summary=[]
    for n in rec.DEV:
        for name in W.SAMPLES:
            data=[r for r in positions if int(r['scan'])==n and r['model']==name]
            col=lambda key:H.vector(data,key)
            a,masks,ys,ray,logs=D.reconstruct(n,name,'withdraw1',lock)
            l=a['label'].astype(int);z=a['z']
            assert np.array_equal(col('task'),np.arange(len(l))) and np.array_equal(col('cls'),l)
            np.testing.assert_allclose(col('K'),z,atol=3.e-6,rtol=0.)
            geom={key:col(key) for key in list(data[0])[4:]}
            y,_,sd=A.estimates(n,a,ys['Base'],'Base')
            out,detail=proposals(l,z,y,sd,ray,geom)
            for i,label in enumerate(l):
                base=dict(scan=n,model=name,task=i,cls=int(label))
                pred.append(dict(**base,**{key:float(v[i]) for key,v in out.items()}))
                debug.append(dict(**base,**{key:float(v[i]) for key,v in detail.items()}))
            summary.append(dict(scan=n,model=name,**{key:int(np.count_nonzero(v[l<2])) for key,v in out.items()}))
    assert len(pred)==len(debug)==3981 and len(summary)==8
    for name in W.SAMPLES:
        print('BRIDGE',name,*(sum(x[col] for x in summary if x['model']==name) for col in ('Stereo','Double','Joint','Shift','Plane')))
    files=[d/'request.json']
    for label,rows in [('proposals',pred),('details',debug),('summary',summary)]:
        f=d/(label+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(d,req,files,n=len(pred),columns=list(out),seconds=time.monotonic()-start)
    rec.verify(d,req);print('BRIDGE_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    p.add_argument('--support',required=True);p.add_argument('--mask',required=True)
    a=p.parse_args();run(a.tag,a.support,a.mask)
