"""45C7: choose measured RGB correlation peaks before any reference access."""
from . import r45_lattice as I
from .r45_lattice import W,G,A,J,C,H,B,F,P,R,rec,meta,np,argparse,time,SOURCES,Path,cKDTree,POOL
FOOT='c3b00250fd3b349212c55cfe4dcce700ed90374d32c45a06176a12dd459b6b62'
CTRL=('RGB','Center','Frozen','Reproject','Full','Replay','Shift','Plane')
def footprints():
    path=I.home('proj1');rec.match(path/'verified.json',FOOT)
    v=rec.verify(path)
    assert v['request']['points']==[G.LOCK,W.NEW]
    for key,h in v['request']['code'].items():rec.match(Path(__file__).parent/key,h)
    return path,v
def data(scores):
    assert scores.shape[1:]==(2,3,97) and np.isfinite(scores).all()
    return .60*scores[:,0,:2].astype('f8')+.40*scores[:,1,:2].astype('f8')
def peaks(r):
    assert G.W.PAIRS==[(1,0),(1,2),(0,2)]
    corr=data(r['rgb']);texture=data(r['texture'])
    allowed=(corr>=.50)&(texture>=.02)&(abs(POOL)[None,None,:]>=.001)
    candidates=np.zeros_like(allowed)
    candidates[:,:,1:-1]=(corr[:,:,1:-1]>corr[:,:,:-2])&(corr[:,:,1:-1]>=corr[:,:,2:])
    i,s,j=np.where(allowed&candidates);assert len(i)>0
    assert (j>0).all() and (j<96).all() and (np.abs(j-48)>=2).all()
    return i,s,j,corr[i,s,j],corr[i,s,48],texture[i,s,j]
def depth(n,name,path,v,r,asset,i,s,j):
    # Recalibrate once for each image, model and draw with the exact C4 anchors.
    N=len(r['x']);D={};X=r['x'][i]+r['ray'][i]*POOL[j,None];axis=None
    assert np.array_equal(r['x'],asset['x']) and np.array_equal(r['ray'],asset['ray'])
    for b in range(3):
        def get(k):return asset[f'b{b}_'+k]
        pts,az,z0,q0,E=get('pts'),get('az'),get('z'),get('uv'),get('E')
        a=np.flatnonzero(np.ones(len(i),bool) if b==1 else s*2==b)
        q,z=P.project(X[a],get('K'),E)
        shift=np.linalg.norm(q-q0[i[a]],axis=1)
        if b==1:
            assert np.max(shift)<1.e-3
            q=q0[i[a]].copy()
            axis=r['ray']@E[2,:3]
            assert np.all(axis>.5) and np.all(axis<=1.00001)
            np.testing.assert_allclose(z-z0[i[a]],axis[i[a]]*POOL[j[a]],rtol=0,atol=2.e-6)
        uv=np.vstack([q0,q]);target=np.r_[z0,z]
        assert np.all(uv>=0.) and np.all(uv<[671.,503.]) and target.min()>.1
        ds,idx=cKDTree(pts).query(uv,k=32)
        aux=dict(b=b,pts=pts,az=az,uv=uv,z=target,ds=ds,I=idx,pre=len(pts))
        assert ds[:N].min()>6
        dist=ds[N:,0];pack={}
        for method in ('Dec','Full','Replay'):
            key=f'{method}-{b}.npz';item=rec.match(path/key,v['files'][key])
            with np.load(item,allow_pickle=False) as stored:y=stored['y']
            assert y.shape==(4,504,672)
            out,_,sd=A.estimates(n,aux,y,method)
            def mismatch(mu,std):
                u=np.abs(target-mu)/np.maximum(.005,2.*std)
                ok=np.minimum(u,2.)
                assert np.isfinite(ok).all()
                return ok[:N][i[a]]-ok[N:]
            pack[method]=mismatch(out['MarLocal'],sd)
            if method=='Dec':
                estimate=out['MarLocal']
                np.testing.assert_allclose(estimate[:N],get('check'),rtol=0,atol=1.e-9)
                np.testing.assert_allclose(sd[:N],get('sigma'),rtol=0,atol=1.e-9)
                # The misregistration control rolls all four samples before the fit.
                alt,_,noise=A.estimates(n,aux,np.roll(y,168,axis=2),'Shift')
                np.testing.assert_allclose(alt['MarLocal'],out['MisalignLocal'],rtol=0,atol=1.e-9)
                pack['Shift']=mismatch(alt['MarLocal'],noise)
                pack['Plane']=mismatch(out['Plane'],np.zeros_like(sd))
                ind=np.r_[np.arange(N),i[a]]
                pack['Frozen']=mismatch(estimate[ind],sd[ind])
                if b==1:
                    np.testing.assert_allclose(pack['Dec'],pack['Frozen'],rtol=0,atol=1.e-10)
                pack.update(near=dist,motion=shift,diff=estimate[N:]-estimate[i[a]],spread=sd[N:])
        for col,arr in pack.items():
            label=('C_' if b==1 else 'S_')+col
            if label not in D:D[label]=np.full(len(i),np.nan)
            assert np.isnan(D[label][a]).all()
            D[label][a]=arr
    assert all(np.isfinite(x).all() for x in D.values())
    return D,axis,asset['b1_z']
def best(i,s,j,value,N):
    order=np.lexsort((j,s,np.abs(j-48),-value,i))
    first=order[np.r_[True,np.diff(i[order])!=0]]
    idx=np.full(N,-1,dtype=int);idx[i[first]]=first
    return idx
def choose(i,s,j,cor,base,texture,D,axis,labels):
    N=len(axis);raw=cor-base
    scores=dict(RGB=raw,Center=raw+.04*D['C_Dec'],Frozen=raw+.04*(D['C_Dec']+D['S_Frozen']))
    for key in ('Dec','Full','Replay','Shift','Plane'):
        scores['Reproject' if key=='Dec' else key]=raw+.04*(D['C_'+key]+D['S_'+key])
    assert tuple(scores)==CTRL
    step=np.clip(.25*axis[i]*POOL[j],-.006,.006)
    assert (abs(step)>0).all()
    out={'K':np.zeros(N)};trace=dict(task=i,side=s,grid=j,delta=step,corr=cor,old=base,texture=texture,**D,**scores)
    debug={'peaks':np.bincount(i,minlength=N)}
    for key,score in scores.items():
        idx=best(i,s,j,score,N);yes=idx>=0
        accept=yes&(score[idx]>=.04)
        out[key]=np.where(accept,step[idx],0.)
        debug.update({key+'_max':np.where(yes,score[idx],0.),key+'_grid':np.where(accept,j[idx],48),
                      key+'_side':np.where(accept,s[idx],-1),key+'_row':np.where(accept,idx,-1)})
        if key=='RGB':photo=idx.copy()
    allowed=out['Reproject']!=0
    take=np.zeros(N,bool)
    for lab in np.unique(labels):
        group=labels==lab;can=np.flatnonzero(group&(photo>=0));m=int(np.sum(group&allowed))
        assert len(can)>=m
        take[can[np.argsort(-raw[photo[can]],kind='stable')[:m]]]=True
    out['ByCount']=np.where(take,step[photo],0.)
    out['SameSites']=np.where(allowed,step[photo],0.)
    assert np.array_equal(np.bincount(labels[allowed],minlength=4),np.bincount(labels[take],minlength=4))
    assert np.array_equal(out['SameSites']!=0,allowed)
    for y in out.values():assert np.isfinite(y).all() and abs(y).max()<=.006
    return out,debug,trace
def run(t):
    start=time.monotonic();f,v=footprints();d=I.home(t,'peaks')
    req=dict(tag=t,foot=FOOT,texture=.02,corr=.5,margin=.04,penalty=.04,
        **meta(__file__,I.__file__,W.__file__,A.__file__,H.__file__,G.W.__file__))
    rec.put(d/'request.json',req);files=[d/'request.json'];rows=[];extra=[];overview=[]
    for n in rec.DEV:
        for name in W.SAMPLES:
            path,b,labels,r,loc=I.group(n,name)
            cls=r['label'].astype(int);N=len(cls);key=f'{n}-{name}.npz'
            with np.load(rec.match(f/key,v['files'][key]),allow_pickle=False) as z:asset=dict(z)
            assert np.array_equal(cls,asset['label'])
            i,s,j,cor,base,tex=peaks(r)
            D,axis,z=depth(n,name,path,b,r,asset,i,s,j)
            out,debug,trace=choose(i,s,j,cor,base,tex,D,axis,cls)
            trace.update(cls=cls[i],axis=axis[i])
            with rec.produce(d/key) as stream:np.savez_compressed(stream,**trace)
            files.append(d/key)
            for m,c in enumerate(cls):
                info=dict(scan=n,model=name,task=m,cls=int(c))
                rows.append(dict(**info,**{k:float(x[m]) for k,x in out.items()}))
                extra.append(dict(**info,K=float(z[m]),**{k:float(x[m]) for k,x in debug.items()}))
            overview.append(dict(scan=n,model=name,tasks=N,peaks=len(i),available=len(np.unique(i)),
                motion50=float(np.median(D['S_motion'])),motion90=float(np.quantile(D['S_motion'],.9)),
                near=float(np.median(D['S_near'])),leak=int((D['S_near']<=6.).sum()),
                diff=float(np.median(abs(D['S_diff']))*1000.),moves=int((out['Reproject']!=0).sum())))
            print('PEAKS',n,name,len(i),overview[-1]['moves'],flush=True)
    assert len(rows)==len(extra)==3981 and len(overview)==8
    for k,data in [('summary',overview),('proposals',rows),('details',extra)]:
        q=d/(k+'.csv');rec.table(q,data);files.append(q)
    rec.seal(d,req,files,n=len(rows),columns=list(out),seconds=time.monotonic()-start)
    rec.verify(d,req);print('PEAKS_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    run(p.parse_args().tag)
