"""45C10. Enumerate ray-ball intersections using only K proposals, side poses and the
sealed C9 side maps. This file never reads a target depth map or a probe label.
"""
from . import r45_sidecal as C,r44_discover as D
from .r45_sidecal import S,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc
P=S.P
OLD='side1'
LOCK='975b01f91786755e57f254ec971d4325a54cd52ff60b1e1ebd56b3cef755554e'
RADIUS=D.f.RADIUS-D.RADIUS-1.e-7
MODES=('DecLayer','ReplayLayer','ShiftLayer','DA3Local','DA3Layer')
BASIC=('Closest','Plane','Front','Back')
ARMS=BASIC+tuple(k+m for k in ('Abs','Rel') for m in MODES)
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C10-rays'/t)
def meta():
    return dict(fit=LOCK,balls=S.Z.REACH,radius=RADIUS,arms=list(ARMS),cams=list(CAM),
                **S.meta(__file__,S.__file__,S.Z.__file__,C.__file__,P.__file__,D.__file__))
def sphere(xy,k,e,c):
    o=-e[:3,3]@e[:3,:3]
    d=(np.column_stack((xy,np.ones(len(xy))))@np.linalg.inv(k).T)@e[:3,:3]
    norm=np.einsum('ij,ij->i',d,d)
    mid=(d@(c-o))/norm
    rem=RADIUS**2-np.sum((o+mid[:,None]*d-c)**2,axis=-1)
    ix=rem>=0.
    z=mid[ix];t=np.sqrt(rem[ix]/norm[ix])
    return ix,z,z-t,z+t
def patch(c,k,e):
    corners=(np.indices((2,2,2)).reshape(3,-1).T*2.-1.)*D.f.RADIUS
    q,z=P.project(c+corners,k,e);assert (z>.1).all()
    lo=np.maximum(np.floor(q.min(0)).astype(int)-2,[0,0])
    hi=np.minimum(np.ceil(q.max(0)).astype(int)+2,[1599,1199])
    if (lo>hi).any():return None
    y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    uv=np.column_stack((x.ravel(),y.ravel()))
    i,mid,beg,end=sphere(uv,k,e,c)
    if not i.any():return None
    x,y=uv[i].T
    for z in (beg,end):
        w=P.unproject(uv[i],z,k,e)
        assert np.max(np.abs(np.linalg.norm(w-c,axis=1)-RADIUS))<1.e-8
    return x,y,mid*1.e3,beg*1.e3,end*1.e3
def interp(a,p):
    x,y=p
    if not (0<=x<1599 and 0<=y<1199):return 0.
    i,j=int(x),int(y);u=x-i;v=y-j
    w=a[j:j+2,i:i+2].astype(float)
    if w.min()<=.01:return 0.
    return 1000.*float(np.array([1.-v,v])@w@np.array([1.-u,u]))
def per(cam,j,f,cal):
    k=f['sensor'].astype('f8');e=f['e'].astype('f8')
    c=f['centres'];assert c.shape==(24,3)
    grid,z=P.project(c,k,e)
    maps={m:C.full(cal[m]) for m in MODES} if cal is not None else {}
    rows=[]
    for tx,cen in enumerate(c):
        r=patch(cen,k,e)
        if r is None:continue
        x,y,mid,beg,end=r;plane=z[tx]*1.e3
        seq=x+y*1600+j*1920000
        clip=lambda a:np.minimum(np.maximum(a,beg),end)
        a=dict(id=seq.astype('i4'),task=np.full(len(x),tx,dtype='u1'),Closest=mid,Plane=clip(plane),Front=beg,Back=end)
        for m in MODES:
            w=maps.get(m);p=w[y,x].astype(float)*1000. if w is not None else np.zeros(len(x))
            h=interp(w,grid[tx]) if w is not None else 0.
            ok=p>10.;good=ok&(h>10.)
            a['valid'+m]=good;a['full'+m]=ok
            a['source'+m]=p
            a['Abs'+m]=np.where(ok,clip(p),mid)
            a['Rel'+m]=np.where(good,clip(plane+p-h),mid)
        for m in ARMS:
            assert np.isfinite(a[m]).all() and ((beg<=a[m])&(a[m]<=end)).all()
        rows.append(a)
    return rows
def run(n,t):
    stamp=time.monotonic();fields,h=S.loadfields(n,OLD)
    g=C.read(n,OLD,LOCK)
    assert h==S.link(n,OLD,'depth')['request']['fields']
    req=dict(scan=n,tag=t,previous=h,**meta())
    p=root(t)/f'scan{n}'
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req);parts=[]
    for j,c in enumerate(CAM):
        parts+=per(c,j,fields[c],g.get(c))
    assert parts
    rag={k:np.concatenate([x[k] for x in parts]) for k in parts[0]}
    ids=rag['id'];tx=rag['task'];unique=np.unique(ids)
    assert len(np.unique(ids+tx.astype('i8')*3840000))==len(ids)
    f=p/'predicted.npz';rk.pack(f,**rag);h0=L.digest(rag);assert L.digest(rk.arr(f))==h0
    rec.seal(p,req,[p/'request.json',f],identity=h0,rows=len(ids),unique=len(unique),seconds=time.monotonic()-stamp)
    rec.verify(p,req)
    print('C10_RAYS',n,len(ids),len(unique),len(np.unique(tx)),f.stat().st_size,flush=True)
def seal(t):
    pins={};rows=[]
    for n in rec.DEV:
        d=root(t)/f'scan{n}';a=rec.verify(d)
        assert a['request']['scan']==n and a['request']['tag']==t
        for k,v in meta().items():assert a['request'][k]==v
        assert a['identity']==L.digest(rk.arr(d/'predicted.npz'))
        pins[str(n)]=rec.sha(d/'verified.json')
        rows.append(dict(scan=n,count=a['rows'],unique=a['unique'],overlap=a['rows']-a['unique']))
    d=root(t)/'sealed';req=dict(tag=t,pins=pins,**meta())
    rec.table(d/'rays.csv',rows);rec.seal(d,req,[d/'rays.csv']);rec.verify(d,req)
    print('RAYS_LOCK',rec.sha(d/'verified.json'),flush=True)
def unit():
    k=np.array([[1200.,0.,800.],[0.,1250.,600.],[0.,0.,1.]])
    e=np.eye(4);e[:3,3]=[.1,-.4,.2]
    cen=np.array([-.1,.4,.8])
    x,y,z,a,b=patch(cen,k,e);i=(x==800)&(y==600)
    assert i.sum()==1 and abs(z[i][0]-1000)<1.e-9
    assert abs(b[i][0]-a[i][0]-2000*RADIUS)<1.e-8
    assert patch(np.array([3.,3.,.4]),k,e) is None
    q=np.array([324.3,840.7])
    assert abs(interp(np.ones((1200,1600),'f4'),q)-1000.)<1.e-6
    print('RAY_TEST',len(x),RADIUS,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['test','run','seal'])
    p.add_argument('--tag',default='relative1');p.add_argument('--scan',nargs='+',type=int,default=list(rec.DEV),choices=rec.DEV)
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if a.step=='test':unit()
    elif a.step=='seal':seal(a.tag)
    else:
        for n in a.scan:run(n,a.tag);gc.collect()
