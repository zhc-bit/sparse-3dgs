"""R45D5 / R44F12. Recalibrate two isolated, frozen RGB-only prediction banks.
Anchor selection uses the native 3-view model and the complement of all search regions.
No side depth, assessment geometry or post hoc metrics.
"""
from . import r44_liveprobe as V
from .r44_liveprobe import J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,cKDTree,Path,np,torch,argparse,gc
import cv2
P=R.P
LOCKS={'fit':'f3ac712dfd299040a0aed82e6193352865bf7b3b1d808f61796add46e2eee783',
       'check':'9b2ef8c1dd94264f6ba0c44b559c38d9f1f953ae261b08659a777b7c4a47dbe8'}
MODES=('Native','NoPose','Swapped')
IDS={'fit':(46,42),'check':(47,43)}
KEYS=V.POLICIES
assert V.P.PAIRS==IDS
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-photocheck'/t)
def path(t,n,phase):
    assert n in DEV and phase in LOCKS
    return root(t)/phase/f'scan{n}'
def source(n,phase,X):
    b=rec.base(45)/'results';tag,orig=('mv1','side1') if phase=='fit' else ('mv2','mv2')
    def old(part,version):return b/('45C9-'+part)/version
    p=old('depth',tag)/'frozen'
    rec.match(p/'verified.json',LOCKS[phase]);a=rec.verify(p)['request']
    assert a['tag']==tag and a['balls']==I.T.PIN
    d=old('depth',tag)/f'scan{n}'
    rec.match(d/'verified.json',a['pins'][str(n)])
    q=rec.verify(d)['request'];assert q['scan']==n and q['tag']==tag
    u=old('prior',tag)/f'scan{n}'
    rec.match(u/'verified.json',q['prior']);f=rec.verify(u)
    r=f['request']
    assert r['stage']=='prior' and tuple(r['cameras'])==IDS[phase] and r['scan']==n
    assert r['pivot']=='side' and r['sources']['Native']['source']==X.req['parent']
    assert q['fields']==r['field'] and set(r['controls'])=={'Native','Matched','NoPose','Swapped','Erased'}
    if phase=='check':assert r['separation']==list(IDS['fit'])
    m=old('fields',orig)/f'scan{n}'
    rec.match(m/'verified.json',r['field']);g=rec.verify(m)
    ks,es=V.P.cams(n,IDS[phase]);rgb,hashes=V.P.pictures(n,V.P.target(DEV),IDS[phase])
    assert g['request']['rgb']==hashes and g['request']['cameras']==list(IDS[phase])
    entries=[]
    for b0,cam in enumerate(IDS[phase]):
        key=f'cam{cam}.npz';hist=rk.arr(rec.match(m/key,g['files'][key]))
        assert np.array_equal(hist['rgb'],cv2.resize(rgb[b0],(672,504),interpolation=cv2.INTER_AREA))
        assert np.array_equal(hist['e'],es[b0]) and np.array_equal(P.resize(ks[b0].astype('f8'),.42),hist['k'])
        data=rk.arr(rec.match(u/key,f['files'][key]))
        assert set(data)==set(r['controls']) and all(v.shape==(504,672) and np.isfinite(v).all() for v in data.values())
        entries.append((cam,ks[b0],es[b0],rgb[b0],hist,data))
    return entries,dict(cameras=list(IDS[phase]),rgb=hashes,depthLock=LOCKS[phase],prior=q['prior'],field=r['field'])
def taskmask(c,k,e):
    corner=(np.indices((2,2,2)).reshape(3,-1).T*2.-1.)*.015
    uv,z=P.project((c[:,None]+corner).reshape(-1,3),k,e);assert z.min()>.1
    mask=np.zeros((504,672),'u1')
    for p in uv.reshape(24,8,2):
        lo=np.floor(p.min(0)).astype(int);hi=np.ceil(p.max(0)).astype(int)
        if lo[0]<672 and lo[1]<504 and hi[0]>=0 and hi[1]>=0:
            mask[max(0,lo[1]):hi[1]+1,max(0,lo[0]):hi[0]+1]=1
    return mask.astype(bool)
def weights(p):
    y,x=np.where(p['query']);query=np.column_stack((x,y))
    pix=p['pts'];ds,idx=cKDTree(pix).query(query,k=32,workers=2)
    assert (ds[:,0]>0).all() and ds[p['mask'][y,x]].min()>6.
    w=1./(1.+ds**2);w/=w.sum(1,keepdims=True)
    return query,ds,idx,w
def correct(w,vals,samples,residual):
    diff=(samples-vals[:,None])/.015
    a=w*np.exp(-.5*diff*diff)
    mass=a.sum(1);change=(w*residual).sum(1);l=(a*residual).sum(1)
    assert (mass>=0.).all() and (mass<=1.+1.e-12).all()
    return np.stack((vals,vals+change,vals+l)),mass
def affine(x,z):
    # Fixed Huber threshold at 5 mm. Positive depth slope.
    w=np.ones(len(x));x=x.astype('f8')
    for _ in range(7):
        u=np.dot(w,x)/w.sum();v=np.dot(w,z)/w.sum();a=x-u
        slope=np.clip(np.dot(w*a,z-v)/max(np.dot(w,a*a),1.e-10),.001,8.)
        shift=v-slope*u
        e=slope*x+shift-z;w=.005/np.maximum(.005,abs(e))
    return slope,shift,float(np.mean(abs(e))*1000.)
def footprint(u,z,img,ok):
    assert u.shape==(len(z),2) and np.isfinite(u).all() and np.all(z>.1)
    x,y=np.floor(u).astype('i8').T;a,b=u[:,0]-x,u[:,1]-y
    dx=np.array([0,1,0,1]);dy=np.array([0,0,1,1])
    h,w=img.shape;inside=(x>=0)&(x+1<w)&(y>=0)&(y+1<h)
    i=np.clip(x[:,None]+dx,0,w-1);j=np.clip(y[:,None]+dy,0,h-1)
    m=img[j,i].astype('f8')
    valid=inside&ok[j,i].all(1)&(m.min(1)>0.)&np.isfinite(m).all(1)
    value=m[:,0]*(1.-a)*(1.-b)+m[:,1]*a*(1.-b)+m[:,2]*(1.-a)*b+m[:,3]*a*b
    dist=np.max(abs(m-z[:,None]),1)
    strict=valid&(dist<=.005)
    return dict(inside=inside,valid=valid,yes=strict,center=valid&(abs(value-z)<=.005),
        residual=np.where(valid,(value-z)*1000.,9999.),worst=np.where(valid,dist*1000.,9999.),
        span=np.where(valid,np.ptp(m,axis=1)*1000.,9999.))
def estimate(entry,centres,X,part,phase):
    cam,K,e,rgb,h,bank=entry;k=h['k']
    mask=np.any([taskmask(c,k,e) for c in centres.values()],axis=0)
    v=P.View('extra',k,e,504,672,'explore',cam)
    p=R.cpu(R.render(X.obj,v));good,_,_=P.reliable(p,h['rgb'])
    ext=lambda u:cv2.dilate(mask.astype('u1'),np.ones((2*u+1,2*u+1),'u1'))>0
    query=ext(3);exclude=ext(6)
    y,x=np.where(good&(p['id']>=0)&part['stable2'][np.maximum(p['id'],0)]&~exclude)
    z=p['z'][y,x].astype('f8');pts=np.stack([x,y],1)
    assert (z>.1).all() and np.isfinite(z).all() and not exclude[y,x].any()
    data=dict(k=k,e=e,query=query,mask=mask,pts=pts,az=z)
    summary=[]
    usable=len(z)>1024 and query.any()
    if usable:
        uv,ds,idx,w=weights(data);u,v=uv.T
    for mode in (('Native',) if phase=='fit' else MODES):
        pred=np.zeros((504,672),'f4');s=o=err=0.
        if usable:
            raw=bank[mode].astype('f8')
            s,o,err=affine(raw[y,x],z);globalz=s*raw+o;anchors=globalz[y,x]
            for i in range(0,len(uv),8192):
                j=slice(i,i+8192);a=idx[j]
                cand,weight=correct(w[j],globalz[v[j],u[j]],anchors[a],z[a]-anchors[a])
                pred[v[j],u[j]]=cand[2].astype('f4')
        assert np.isfinite(pred).all() and not pred[~query].any()
        data[mode]=pred
        summary.append(dict(camera=cam,mode=mode,anchors=len(z),pixels=int(query.sum()),active=int(usable),
            slope=float(s),intercept=float(o),error=float(err),raw=L.digest(dict(x=bank[mode])),pred=L.digest(dict(x=pred))))
    return data,summary
def meta(*args):
    return R.meta(__file__,V.__file__,J.__file__,task.__file__,C.__file__,D.__file__,V.P.__file__,*args)
def load(t,n,phase,doc):
    p=path(t,n,phase);rec.match(p/'verified.json',doc['pins'][str(n)]);q=rec.verify(p)
    r=q['request'];assert r['phase']==phase and r['tag']==t and r['scan']==n and r['balls']==V.BALLS
    return p,q
def book(t,phase,h):
    p=root(t)/phase/'sealed';rec.match(p/'verified.json',h);r=rec.verify(p)['request']
    assert r['tag']==t and r['phase']==phase and r['balls']==V.BALLS and r['origin']==LOCKS[phase]
    for f,y in r['code'].items():rec.match(Path(__file__).parent/f,y)
    return r
@torch.no_grad()
def run(n,t,phase,prior):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    X,part,h=D.parent(n)
    bank,sourceInfo=source(n,phase,X);centres={k:V.centres(n,k)[0] for k in KEYS}
    q=dict(tag=t,scan=n,phase=phase,origin=sourceInfo,balls=V.BALLS,prior=prior,
           parent=h,source=X.req,union=L.digest(centres),**meta())
    p=path(t,n,phase)
    if (p/'verified.json').exists():rec.verify(p,q);return
    rec.put(p/'request.json',q);files=[p/'request.json'];cal=[];out={};scores=[]
    maps=[];raw=[]
    for entry in bank:
        a,summary=estimate(entry,centres,X,part,phase)
        key=p/('camera'+str(entry[0])+'.npz');rk.pack(key,**a);assert L.digest(rk.arr(key))==L.digest(a)
        files.append(key);maps.append(a);cal+=summary
    rec.table(p/'anchors.csv',cal);files.append(p/'anchors.csv')
    if phase=='fit':dev=task.O.Device(p/'driver')
    else:
        previous=book(t,'fit',prior);folder,record=load(t,n,'fit',previous)
        assert record['request']['union']==q['union'] and record['request']['source']==X.req
    for key,c in centres.items():
        if phase=='fit':
            views=[]
            for j,(entry,a) in enumerate(zip(bank,maps)):
                cam,k,e,rgb,_,_=entry
                dep=cv2.resize(a['Native'],(1600,1200),interpolation=cv2.INTER_LINEAR)*1000.
                views.append(J.proposal(dep,k.astype('f4'),e.astype('f4'),rgb.astype('f4')/255.,c,j))
            shot,total,screen=V.offers(n,key,views,X,part,dev)
            notes=V.counts(n,key,shot,strict=shot['strict'],safe=shot['legal'],fit=shot['chosen'])
            raw.append(dict(policy=key,unfiltered=total,screen=screen))
        else:
            h0=rk.arr(folder/(key+'.npz'));assert L.digest(h0)==record['identity'][key]
            assert np.array_equal(c,h0['centres'])
            ids=np.flatnonzero(h0['chosen']);x=h0['x'][ids].astype('f8');donor=h0['donor'][ids]
            shot=dict(eligible=ids);tags=dict(fit=h0['chosen'])
            for mode in MODES:
                good=np.zeros(len(ids),bool);seen=np.zeros(len(ids),'i1')
                for j0,a in enumerate(maps):
                    uv,z=P.project(x,a['k'],a['e'])
                    vals=footprint(uv,z,a[mode],a['query']);take=donor==j0
                    good[take]=vals['yes'][take];seen[take]+=1
                    for field,v in vals.items():shot[mode+str(j0)+field]=v
                assert (seen==1).all()
                shot[mode]=ids[good];ok=np.zeros(len(h0['x']),bool);ok[shot[mode]]=True
                tags[mode]=ok
            notes=V.counts(n,key,h0,**tags)
        target=p/(key+'.npz');rk.pack(target,**shot);out[key]=L.digest(shot)
        assert L.digest(rk.arr(target))==out[key];files.append(target);scores+=notes
        print('RGB_TASKS',phase,n,key,sum(r['fit'] for r in notes),sum(r.get('Native',0) for r in notes),flush=True)
    rec.table(p/'tasks.csv',scores);files.append(p/'tasks.csv')
    rec.seal(p,q,files,identity=out,raw=raw,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated());rec.verify(p,q)
def seal(t,phase,prior):
    ids={};rows=[];cal=[]
    for n in DEV:
        p=path(t,n,phase);v=rec.verify(p);r=v['request']
        assert r['phase']==phase and r['prior']==prior and r['origin']['depthLock']==LOCKS[phase]
        ids[str(n)]=rec.sha(p/'verified.json')
        rows+=C.rows(p/'tasks.csv');cal+=[dict(scan=n,**u) for u in C.rows(p/'anchors.csv')]
    assert len(rows)==4*3*24
    d=root(t)/phase/'sealed';q=dict(phase=phase,tag=t,pins=ids,balls=V.BALLS,prior=prior,origin=LOCKS[phase],**meta())
    rec.table(d/'anchors.csv',cal);rec.table(d/'tasks.csv',rows)
    rec.seal(d,q,[d/'anchors.csv',d/'tasks.csv']);rec.verify(d,q)
    print('D5_RGB_LOCK',phase,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=list(LOCKS));p.add_argument('--tag',default='photoA')
    p.add_argument('--prior');z=p.parse_args();assert __debug__;R.setup();R.renderer.check_id()
    if z.phase=='check':book(z.tag,'fit',z.prior)
    for n in DEV:run(n,z.tag,z.phase,z.prior);gc.collect();torch.cuda.empty_cache()
    seal(z.tag,z.phase,z.prior)
