"""Calibrate only against the same K anchors. Depth estimates on a fixed work grid.
No donor-depth or held-view access."""
from . import r45_sidedepth as S
from .r45_sidedepth import A,R,P,L,rec,rk,M,Path,np,cv2,argparse,time,CAM,gc,cKDTree
MODES=('K','Nearest','Plane','Mean')+tuple(k+suffix for k in S.ALGORITHM for suffix in ('Global','Local','Layer'))
def weights(p):
    y,x=np.where(p['query']);query=np.column_stack((x,y))
    pix=p['pts'];ds,idx=cKDTree(pix).query(query,k=32,workers=2)
    assert (ds[:,0]>0).all() and ds[p['mask'][y,x]].min()>6.
    w=1./(1.+ds**2);w/=w.sum(1,keepdims=True)
    return query,ds,idx,w
def fit_one(p,d,k,v,n,cam):
    assert d.shape==(504,672) and np.isfinite(d).all()
    u=p['pts'];z=p['az'];x=d[u[:,1],u[:,0]].astype('f8')
    s,c,loss=A.affine(x,z)
    g=d.astype('f8')*s+c;anchor=s*x+c
    assert np.isfinite(g).all() and .001<=s<=8.
    np.testing.assert_array_equal(g[u[:,1],u[:,0]],anchor)
    return g,anchor,dict(scan=n,cam=cam,mode=k,draw=v,slope=float(s),shift=float(c),mae=loss,source=M.sha(d))
def correct(w,vals,samples,residual):
    diff=(samples-vals[:,None])/.015
    a=w*np.exp(-.5*diff*diff)
    mass=a.sum(1);change=(w*residual).sum(1);l=(a*residual).sum(1)
    assert (mass>=0.).all() and (mass<=1.+1.e-12).all()
    return np.stack((vals,vals+change,vals+l)),mass
def local(p,data,n,cam):
    t=time.monotonic();pt=p['pts'];z=p['az'];q,ds,idx,w=weights(p)
    u,v=q.T;view=(v,u)
    def plane():
        out=[]
        for a in range(0,len(q),8192):
            sl=slice(a,a+8192);I=idx[sl];g=w[sl]
            X=np.concatenate((np.ones((*I.shape,1)),(pt[I]-q[sl,None])/10.),axis=2)
            H=X.transpose(0,2,1)*g[:,None]
            out.append(np.linalg.solve(H@X+np.diag([0.,.0001,.0001]),H@z[I][...,None])[:,0,0])
        return np.concatenate(out)
    arrays={'K':p['original'][view].astype('f8'),'Nearest':z[idx[:,0]],'Plane':plane(),'Mean':(w*z[idx]).sum(1)}
    fit=[];diagnostic={};extra=[]
    for mode in S.ALGORITHM:
        raw=data[mode]
        assert len(raw)==(1 if mode=='DA3' else 4)
        stack=[];masses=[]
        for j,x in enumerate(raw):
            g,az,r=fit_one(p,x,mode,j,n,cam);fit.append(r)
            parts=[];support=[]
            for i in range(0,len(q),8192):
                sl=slice(i,i+8192)
                a=az[idx[sl]];pos=(v[sl],u[sl])
                corrected,mass=correct(w[sl],g[pos],a,z[idx[sl]]-a)
                parts.append(corrected);support.append(mass)
            stack.append(np.concatenate(parts,1));masses.append(np.concatenate(support))
        raw=np.stack(stack);value=np.median(raw,0)
        spread=np.std(raw[:,2],axis=0);mass=np.mean(masses,axis=0)
        for label,y in zip(('Global','Local','Layer'),value):arrays[mode+label]=y
        diagnostic[mode+'Mass']=mass;diagnostic[mode+'Sigma']=spread
        domain=p['mask'][view]
        extra.append(dict(scan=n,cam=cam,mode=mode,anchors=len(z),pixels=int(domain.sum()),nearest=float(np.median(ds[domain,0])),
             support=float(np.median(mass[domain])),below10=int((mass[domain]<.1).sum()),spread=float(np.median(spread[domain])*1e3),
             shift=float(np.median(abs(value[2,domain]-value[1,domain]))*1e3),
             mae=float(np.mean([r['mae'] for r in fit if r['mode']==mode]))))
    assert tuple(arrays)==MODES
    d={'query':p['query'],'mask':p['mask'],'coords':q,'distance':ds[:,0].astype('f4')}
    d.update({k:y.astype('f4') for k,y in diagnostic.items()})
    for k,a in arrays.items():
        assert np.isfinite(a).all()
        img=np.zeros_like(p['original'],dtype='f4');img[view]=a
        d[k]=img
    print('CALIB',n,cam,len(z),len(q),round(time.monotonic()-t,2),flush=True)
    return d,fit,extra
def full(z):
    # OpenCV's centre-preserving map agrees with P.resize(K, .42).
    assert z.shape==(504,672) and z.dtype==np.float32
    return cv2.resize(z,(1600,1200),interpolation=cv2.INTER_LINEAR)
def unit():
    x=np.arange(7.)+2.;w=np.ones((7,32))/32.
    s=np.broadcast_to(x[:,None],w.shape)
    one=np.ones_like(s)*.024
    a,m=correct(w,x,s,one);np.testing.assert_allclose(a[1],a[2]);assert (m==1.).all()
    base,_=correct(w,x,s+1.,one);np.testing.assert_allclose(base[0],base[2])
    np.testing.assert_allclose(base[1]-base[0],.024)
    y,u=np.indices((504,672));loc=full((u+y*.5).astype('f4'))
    i=np.arange(10,1180,12);j=np.arange(10,1590,16)[:len(i)]
    np.testing.assert_allclose(loc[i,j],(j+.5)*.42-.5+((i+.5)*.42-.5)*.5,rtol=0.,atol=.0002)
    # Huber nuisance fit is recoverable even when three matches are outliers.
    z=np.linspace(.1,.7,4000);target=.4*z+.7;target[:3]+=.1
    a,b,_=A.affine(z,target);assert abs(a-.4)<.001 and abs(b-.7)<.001
    print('C9_UNIT',len(MODES),flush=True)
def run(n,t):
    st=time.monotonic();a,h=S.loadfields(n,t)
    prior={k:S.link(n,t,k) for k in ('prior','sample')}
    assert all(x['request']['fields']==h for x in prior.values())
    refs={k:rec.sha(S.site(n,t,k)/'verified.json') for k in prior}
    req=S.request(n,t,'depth',__file__,fields=h,distance=.015,models=list(MODES),raw=refs)
    d,done=S.start(n,t,'depth',req)
    if done:return
    files=[];fit=[];stats=[]
    for cam,p in a.items():
        if not p['active'][0]:
            stats.extend([dict(scan=n,cam=cam,mode=k,anchors=len(p['pts']),pixels=0,nearest=-1,support=0,below10=0,spread=-1,shift=0,mae=-1) for k in S.ALGORITHM])
            continue
        f=f'cam{cam}.npz'
        y={}
        for m,v in prior.items():
            y.update(rk.arr(rec.match(S.site(n,t,m)/f,v['files'][f])))
        assert set(y)=={'DA3','Dec','Replay','initial'}
        y['Shift']=np.roll(y['Dec'],168,axis=2)
        q,x,j=local(p,y,n,cam);fit+=x;stats+=j
        rk.pack(d/f,**q);files.append(d/f)
        assert L.digest(rk.arr(d/f))==L.digest(q)
    if fit:rec.table(d/'fit.csv',fit);files.append(d/'fit.csv')
    S.finish(n,t,'depth',req,st,files,stats)
def seal(t):
    pins={};noise=[]
    for n in rec.DEV:
        v=S.link(n,t,'depth');p=S.site(n,t,'depth');q=v['request']
        pins[str(n)]=rec.sha(p/'verified.json')
        for s,h in q['raw'].items():S.link(n,t,s,h)
        S.link(n,t,'fields',q['fields'])
        for cam in CAM:
            f=f'cam{cam}.npz'
            if f not in v['files']:continue
            y=rk.arr(S.site(n,t,'sample')/f)
            noise.extend([M.sha(x) for x in y['initial']])
    assert len(noise)==len(set(noise))
    dst=S.base(t,'depth')/'frozen';req=dict(tag=t,balls=S.Z.REACH,pins=pins,noise=noise,models=list(MODES),**S.meta(__file__,S.__file__))
    rec.put(dst/'request.json',req);rec.seal(dst,req,[dst/'request.json']);rec.verify(dst,req)
    print('C9_DEPTH_LOCK',rec.sha(dst/'verified.json'),len(noise),flush=True)
def read(n,t,pin):
    d=S.base(t,'depth')/'frozen';rec.match(d/'verified.json',pin);v=rec.verify(d)['request']
    assert v['balls']==S.Z.REACH and v['models']==list(MODES)
    f=S.site(n,t,'depth');r=S.link(n,t,'depth',v['pins'][str(n)])
    return {cam:rk.arr(f/f'cam{cam}.npz') for cam in CAM if f'cam{cam}.npz' in r['files']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',action='store_true');p.add_argument('--tag');p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',nargs='+',choices=rec.DEV,type=int);a=p.parse_args()
    unit()
    if not a.unit:
        assert a.tag and (bool(a.scan)!=a.seal)
        if a.seal:seal(a.tag)
        else:
            for n in a.scan:run(n,a.tag);gc.collect()
