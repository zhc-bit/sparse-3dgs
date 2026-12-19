"""R45C3. Gate three-view estimates without reading any referee.
The central and side estimates are converted to distance on the same centre ray.
"""
import argparse,time,csv
import numpy as np
from . import r45_guide as J
from .r45_guide import A,B,G,rec,SOURCES,P,meta,R
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45C-joint'/t)
def records(d,v,key):
    f=rec.match(d/key,v['files'][key])
    with f.open() as h:return list(csv.DictReader(h))
def vector(a,key):
    x=np.asarray([float(r[key]) for r in a])
    assert np.isfinite(x).all() and len(x)
    return x
def read(n,pin):
    base=J.root('guide3');rec.match(base/'verified.json',pin);j=rec.verify(base)['request']
    assert j['source']==G.LOCK and j['prior']==A.LOCK
    d=J.where(n,'guide3');rec.match(d/'verified.json',j['book'][str(n)]);note=rec.verify(d)
    assert note['request']['views']==[1,0,2] and note['request']['models']==['Replay','Full','Dec']
    for name,digest in note['request']['code'].items():rec.match(J.Path(__file__).parent/name,digest)
    time0=records(d,note,'summary.csv')
    assert len(time0)==12
    for cam in (0,1,2):
        group=[r for r in time0 if int(r['b'])==cam]
        assert len({r['noise'] for r in group})==1 and float(group[0]['repeat'])<1.e-5
    r=G.get(n);names=['K','Local','Plane','MarGlobal','MarLocal','MisalignGlobal','MisalignLocal','noise','near']
    sets={}
    for model in J.MODES:
        a=[records(d,note,f'{model}-{b}.csv') for b in (0,1,2)]
        assert all(len(x)==len(r['x']) for x in a)
        for x in a:
            assert (vector(x,'task')==np.arange(len(x))).all() and (vector(x,'cls')==r['label']).all()
            assert (vector(x,'scan')==n).all()
        sets[model]={key:np.stack([vector(x,key) for x in a],axis=1) for key in names}
        for k in ('K','Local','Plane','near'):
            assert np.array_equal(sets[model][k],sets['Replay'][k])
    return r,sets
def order(mask,score,count):
    ids=np.flatnonzero(mask);n=int(count)
    assert n<=len(ids)
    take=ids[np.argsort(-score[ids],kind='stable')[:n]]
    ok=np.zeros_like(mask);ok[take]=True
    return ok
def paired(L,eligible,score,mask):
    z=np.zeros_like(mask)
    for key in np.unique(L):
        group=L==key
        z|=order(group&eligible,score,int((group&mask).sum()))
    assert np.array_equal(np.bincount(L[mask],minlength=4),np.bincount(L[z],minlength=4))
    return z
def interpolate(F,step):
    # Step in metres along the original ray. Grid spacing .5mm.
    x=48.+step/.0005
    assert x.min()>=0 and x.max()<96.
    j=np.floor(x).astype(int);u=x-j;i=np.arange(len(F))
    return F[i,:,j]*(1.-u[:,None])+F[i,:,j+1]*u[:,None]
def proposals(n,L,xyz,rays,cols,scores,model,E):
    N=len(L);assert scores.shape==(N,2,3,97)
    axis=np.stack([rays@v[:3,:3][2] for v in E],1)
    assert axis.min()>.35 and axis.max()<=1.0001
    mid=np.stack([(xyz@v[:3,:3][2]+v[2,3]) for v in E],1)
    Z=cols['K']
    np.testing.assert_allclose(mid,Z,atol=3.e-6,rtol=0.)
    dep=Z[:,1];ray=axis[:,1]
    offset=lambda k:cols[k][:,1]-dep
    clip=lambda d:np.clip(.25*d,-.006,.006)
    out={'K':np.zeros(N)}
    for k in ('Local','Plane','MarGlobal','MarLocal','MisalignGlobal','MisalignLocal'):
        out[k]=offset(k);out[k+'Q']=clip(out[k])
    delta=(cols['MarLocal']-Z)/axis
    sigma=cols['noise'][:,1]/ray
    centre=delta[:,1]
    side=delta[:,[0,2]]
    gap=abs(side-centre[:,None]);agree=(gap<=.005)&(centre[:,None]*side>0)
    step=out['MarLocalQ']/ray
    # At the proposed motion both supporting textures must occur on the same side.
    v=scores[:,0,:2].astype('f8')*.6+scores[:,1,:2].astype('f8')*.4
    photo=interpolate(v,step);gain=photo-v[:,:,48]
    positive=(photo>=.5)&(gain>=0.)
    low=np.zeros(N,bool)
    for k in np.unique(L):
        g=L==k
        low[g]=sigma[g]<=np.median(sigma[g])
    ok=(abs(centre)>=.001)
    basic=low&ok&agree.any(1);strict=low&ok&(agree&positive).any(1)
    assert not np.any(strict&~basic)
    counts=[];iu=np.arange(N)
    for name,sel in [('Low',low),('Joint',basic),('Photo',strict)]:
        masks={'Self':sel,'ByNoise':paired(L,abs(step)>1.e-12,-sigma,sel),
            'ByGain':paired(L,abs(step)>1.e-12,gain.max(1),sel)}
        # Keep the locations fixed for geometry and misalignment controls unless a zero displacement needs a replacement.
        for k in ['PlaneQ','MisalignLocalQ','LocalQ']:
            candidate=out[k];chosen=sel
            if np.any(sel&(abs(candidate)<=1.e-12)):
                chosen=paired(L,abs(candidate)>1.e-12,sel.astype('f8'),sel)
            masks[k]=chosen
        for control,mask in masks.items():
            d=out[control] if control in ('PlaneQ','MisalignLocalQ','LocalQ') else out['MarLocalQ']
            out[name+control]=np.where(mask,d,0.)
            assert int(mask.sum())==int(sel.sum())==np.count_nonzero(out[name+control])
        for k in np.unique(L):
            g=(L==k);mask=g&sel
            counts.append(dict(scan=n,model=model,group=int(k),gate=name,total=int(g.sum()),
             median_mm=float(np.median(sigma[g])*1000.),low=int((g&low).sum()),long=int((g&ok).sum()),
             joint=int((g&basic).sum()),strict=int((g&strict).sum()),allowed=int(mask.sum()),
             movement_mm=float(abs(out[name+'Self'][g]).sum()*1000.)))
    info=dict(K=dep,spread=sigma,near=cols['near'][:,1],axis=ray,sideL=side[:,0],sideR=side[:,1],
        photoL=photo[:,0],photoR=photo[:,1],gainL=gain[:,0],gainR=gain[:,1])
    assert all(np.isfinite(x).all() for x in [*info.values(),*out.values()])
    return info,out,counts
def run(t,pin):
    d=root(t);st=time.monotonic();summary=[];pred=[];details=[]
    req=dict(tag=t,lock=pin,source=G.LOCK,models=J.MODES,**meta(__file__,J.__file__,G.__file__,A.__file__))
    rec.put(d/'request.json',req)
    for n in rec.DEV:
        r,sets=read(n,pin);_,E=R.src.camera(n,SOURCES)
        for model,z in sets.items():
            info,out,counts=proposals(n,r['label'],r['x'],r['ray'],z,r['rgb'],model,E)
            summary+=counts
            for i,cls in enumerate(r['label']):
                base=dict(scan=n,model=model,task=i,cls=int(cls))
                details.append(dict(**base,**{k:float(x[i]) for k,x in info.items()}))
                pred.append(dict(**base,**{k:float(x[i]) for k,x in out.items()}))
            print('TRIAD',n,model,len(r['x']),*[int(np.count_nonzero(out[k][r['label']<2])) for k in ['LowSelf','JointSelf','PhotoSelf']],flush=True)
    assert len(pred)==len(details)==2323*3
    for key,rows in [('proposals',pred),('summary',summary),('details',details)]:rec.table(d/(key+'.csv'),rows)
    rec.seal(d,req,[d/x for x in ('request.json','proposals.csv','summary.csv','details.csv')],seconds=time.monotonic()-st)
    rec.verify(d,req);print('TRIAD_LOCK',rec.sha(d/'verified.json'),len(pred),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--lock',required=True)
    a=p.parse_args();run(a.tag,a.lock)
