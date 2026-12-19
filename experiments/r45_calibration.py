"""R45A2. Reference camera sensitivity and triangulation from the two other real views.
K surface checks are applied only after geometric fitting. No evaluation data.
"""
from types import SimpleNamespace
import argparse,gc,time,cv2,numpy as np,torch
from scipy.spatial import cKDTree
from . import r45_paths as A
from .r45_paths import P,R,rec,sh,SOURCES
PINS={"24":"0d7627a3d747e7eea4fe7023ba50dd46fd3b2da9bc47d6023b8c95f205df4289","37":"3ed601eeac929b262a8d73bb9e6a33853250281b0db5c1fd54d62648060b480f","40":"db5fdf31826ee5218696a7b0817c0067bc1668f9fe3fa3a0d754645f8519663a","106":"f7e5ae1e12d9551b15aab8d4f878f41ccf290d36ad22b22e92fb36a94622523b"}
def features(image):
    y=cv2.cvtColor(np.ascontiguousarray(image),cv2.COLOR_RGB2GRAY)
    f=cv2.SIFT_create(nfeatures=10000,contrastThreshold=.02)
    a,d=f.detectAndCompute(y,None)
    assert d is not None and len(d)>2
    return np.asarray([p.pt for p in a],'f8'),d
def matches(a,b):
    m=cv2.BFMatcher(cv2.NORM_L2)
    def one(x,y):
        return {p.queryIdx:(p.trainIdx,float(p.distance/max(q.distance,1.e-6))) for p,q in m.knnMatch(x,y,k=2) if p.distance<.78*q.distance}
    f=one(a[1],b[1]);g=one(b[1],a[1])
    ij=np.asarray([(i,j) for i,(j,_) in sorted(f.items()) if j in g and g[j][0]==i],dtype='i4').reshape(-1,2)
    return a[0][ij[:,0]],b[0][ij[:,1]],ij
def triangulate(a,b,u,v,K,E):
    if not len(u):return np.empty((0,3)),np.zeros(0,bool),np.zeros(0),np.zeros(0)
    q=cv2.triangulatePoints(K[a]@E[a,:3],K[b]@E[b,:3],np.ascontiguousarray(u.T),np.ascontiguousarray(v.T)).T
    w=q[:,3];good=(abs(w)>1.e-10)&np.isfinite(q).all(1)
    x=q[:,:3]/np.where(good,w,1.)[:,None]
    directions=[];errors=[]
    for i,y in [(a,u),(b,v)]:
        uv,z=P.project(x,K[i],E[i]);d=np.linalg.norm(uv-y,axis=1);errors.append(d)
        good&=(z>.01)&(d<=1.)
        t=x-P.center(E[i]);directions.append(t/np.maximum(1.e-9,np.linalg.norm(t,axis=1)[:,None]))
    angle=np.degrees(np.arccos(np.clip(np.sum(directions[0]*directions[1],axis=1),-1.,1.)))
    good&=angle>3.
    return x,good,np.max(errors,axis=0),angle
def state(x,q,k,e,stable):
    uv,z=P.project(x,k,e);h,w=q['z'].shape
    u,v=np.rint(uv).astype('i8').T
    keep=(z>.01)&(u>=1)&(u<w-1)&(v>=1)&(v<h-1)
    u=u.clip(1,w-2);v=v.clip(1,h-2)
    zz=q['z'][v,u];index=q['id'][v,u]
    hit=keep&(index>=0)&(zz>.01)
    patch=np.stack([q['z'][v+dy,u+dx] for dx in (-1,0,1) for dy in (-1,0,1)])
    smooth=hit&(patch.min(0)>.01)&(np.ptp(patch,axis=0)<=.006)
    return dict(same=hit&(abs(z-zz)<=.005),behind=hit&(z-zz>=.008),front=smooth&stable[np.maximum(0,index)],
        margin=(z-zz)*1000.,uv=uv)
def spread(x,ok,err):
    ids=np.where(ok)[0]
    if not len(ids):return ids
    tree=cKDTree(x[ids]);seen=np.zeros(len(ids),bool);pick=[]
    for j in np.argsort(err[ids],kind='stable'):
        if seen[j]:continue
        pick.append(ids[j]);seen[tree.query_ball_point(x[ids[j]],.030)]=True
    out=np.asarray(pick,'i8')
    if len(out)>1:assert cKDTree(x[out]).query(x[out],k=2)[0][:,1].min()>.03
    return out
def routes(n,ref,X,view):
    # A.layout always uses the middle camera of the permuted triplet.
    z=[j for j in range(3) if j!=ref];idx=[z[0],ref,z[1]]
    v=P.View('matched-25',view.k,view.e,view.height,view.width,view.role,view.source)
    return A.layout(SimpleNamespace(actual=[v],E=X.E[idx],Z=np.asarray(X.Z)[idx]))
@torch.no_grad()
def run(n,tag):
    start=time.monotonic();R.setup();torch.cuda.reset_peak_memory_stats()
    X,part,h,src=A.source(n)
    old=A.path(n,'routes1')
    rec.match(old/'verified.json',PINS[str(n)]);a=rec.verify(old)
    assert a['request']['source']==X.req and a['request']['task']==src
    with np.load(old/'poses.npz',allow_pickle=False) as f:orig=dict(f)
    d=A.path(n,tag,'45A-triangulation')
    req=dict(scan=n,tag=tag,parent=PINS[str(n)],reference=25,controls=[22,28],cameras=list(SOURCES),
        detector='SIFT',nkey=10000,contrast=.02,ratio=.78,error=1.,min_angle=3.,hidden_mm=8.,stable_mm=6.,
        isolation_mm=30.,generated=0,**A.meta(__file__,R.eq.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    cv2.setRNGSeed(601)
    K,E,ims,_=R.eq.gettrip(n,'K')
    assert E.shape==(3,4,4) and np.array_equal(X.E,E)
    real=[v for v in X.actual if v.key.startswith('matched-')]
    assert tuple(v.source for v in real)==SOURCES
    assert all(np.array_equal(v.k,k) for v,k in zip(real,K))
    raw=[features(y) for y in ims];K=K.astype('f8');E=E.astype('f8')
    vis=[R.cpu(R.render(X.obj,v)) for v in real]
    rows=[];summary=[];points=[];arrays={};centres=orig['probes'][:,0];tree=cKDTree(centres)
    for ref in [1,0,2]:
        a,b=[j for j in range(3) if j!=ref]
        u,v,ij=matches(raw[a],raw[b])
        x,good,err,angle=triangulate(a,b,u,v,K,E)
        st=[state(x,q,K[i],E[i],part['stable2']) for i,q in enumerate(vis)]
        proj=st[ref];hidden=good&proj['behind'];front=hidden&proj['front']
        accepted=front&st[a]['same']&st[b]['same']
        away=tree.query(x)[0]>.030
        picks=spread(x,front&away,err)
        selected=spread(x,accepted&away,err)
        C=selected[::2];T=selected[1::2]
        assert not set(C)&set(T)
        key=SOURCES[ref];label=f'r{key}_'
        record=dict(scan=n,ref=key,a=SOURCES[a],b=SOURCES[b],featuresA=len(raw[a][0]),featuresB=len(raw[b][0]),
            pairs=len(x),good=int(good.sum()),hidden=int(hidden.sum()),stable=int(front.sum()),agreed=int(accepted.sum()),
            spaced=len(picks),isolated=len(selected),C=len(C),T=len(T))
        summary.append(record)
        for i in np.where(front)[0]:
            points.append(dict(scan=n,ref=key,point=int(i),error=float(err[i]),angle=float(angle[i]),
                margin=float(proj['margin'][i]),agreed=int(accepted[i]),away=int(away[i]),C=int(i in C),T=int(i in T)))
        k,cams,paths,tr,test=routes(n,ref,X,real[ref])
        if ref==1:
            np.testing.assert_array_equal(cams,orig['E']);np.testing.assert_array_equal(k,orig['K'])
        probe=np.concatenate([centres,x[selected]])
        exposed=np.zeros((12,16,len(probe)),bool)
        for i,route in enumerate(paths):
            for j,e in enumerate(cams[i]):
                uv,z=P.project(probe,k,e)
                image=R.render(X.obj,P.View('tri',k,e,576,1024,'explore',key))
                live,zz=A.sample(uv,z,dict(z=sh.numpy(image['z'])),128,768,576)
                exposed[i,j]=live&((zz<=.01)|(z-zz<=.005))
            flags=exposed[i];uvis=(flags[1:10].sum(0)>=2)&flags[10:].any(0)
            cal=uvis[24::2]&~flags[0,24::2];testvis=uvis[25::2]&~flags[0,25::2]
            pair=flags[:,24::2][:,cal].any(1)
            both=uvis[:24]&(flags[1:10,:24]&pair[1:10,None]).any(0)&(flags[10:,:24]&pair[10:,None]).any(0)
            rows.append(dict(scan=n,ref=key,route=i,prior=int(ref==1 and i in orig['selected']),
                visible=int(uvis[:24].sum()),calibration=int(cal.sum()),test=int(testvis.sum()),joint=int(both.sum())))
        if ref==1:assert np.array_equal(exposed[:,:,:24],orig['clear'][:,:,:,0])
        arrays.update({label+j:y for j,y in dict(x=x,good=good,err=err,angle=angle,ij=ij,pointsA=raw[a][0][ij[:,0]],
            pointsB=raw[b][0][ij[:,1]],hidden=hidden,front=front,accepted=accepted,selected=selected,exposed=exposed,K=k,E=cams).items()})
        print('BLIND45',*record.values(),max(q['joint'] for q in rows[-12:]),flush=True)
    with rec.produce(d/'calibration.npz') as f:np.savez_compressed(f,**arrays)
    with np.load(d/'calibration.npz',allow_pickle=False) as f:assert all(np.array_equal(f[k],u) for k,u in arrays.items())
    rec.table(d/'summary.csv',summary);rec.table(d/'paths.csv',rows)
    files=[d/f for f in ('request.json','calibration.npz','paths.csv','summary.csv')]
    if points:rec.table(d/'points.csv',points);files.append(d/'points.csv')
    rec.seal(d,req,files,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('SEAL45A2',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--tag',required=True);a=p.parse_args();cv2.setNumThreads(1)
    for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
