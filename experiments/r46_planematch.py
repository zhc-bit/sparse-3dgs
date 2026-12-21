"""46T2A. Estimate a physical plane from 3 measured views. Freeze before testing held-out spatial cells, never open scanner or target images."""
from . import r46_planeconfirm as B,r46_visibility as T
from .r46_planeconfirm import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
PIN="4a7433b607568cc55aa4f510baff7f6d24a252672401cac7d2bcf5069d10c2d4"
ROOT=rec.checked(rec.base(46)/"results/46T2A-planematch/v1")
SEED=462012
SWEEP=np.linspace(-8.,8.,33)
PIX=np.array([(i,j) for j in range(-4,5,2) for i in range(-4,5,2)],float)
ARMS=("Self","Refit","Move","Tilt","Shuffle","Reverse")
PAIRS=tuple((i,j) for i in range(3) for j in range(3) if i!=j)
def params():
    return dict(prior=PIN,code=rec.sha(Path(__file__)),arms=list(ARMS),seed=SEED,width=30.,limit=4096,offsets=SWEEP.tolist(),grid=PIX.tolist(),std=.012,huber=1.)
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(B.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**B.params())
    d=B.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,cam,role,v,dirs=B.read(n);meta=rec.verify(d,cfg)
    p=np.array(cfg["candidate"]);ref=np.array(meta["planes"]["Cal"])
    assert np.array_equal(p,meta["planes"]["Anchor"]) and abs(norm(p[:3])-1.)<1e-10
    req,z,k,e,K,X=A.source(n)
    z,k,e,K=[np.array(t,dtype=float) for t in (z,k,e,K)]
    Y=(np.stack(X).astype(float)/255.)@np.array([.299,.587,.114])
    assert Y.shape==(3,1200,1600) and Y.min()>=0. and Y.max()<=1.
    a=p[:3]
    good=(role<=1)&(abs(x@a+p[3])<=6.)&(abs(v@a)>=np.cos(np.deg2rad(25.)))&(abs(dirs@a)>=.25)
    pairs=[]
    for r,(i,j) in enumerate(PAIRS):
        ids=np.flatnonzero(good&(cam==i))
        ids=ids[T.survey(*T.project(x[ids],k[j],e[j]),z[j])==0]
        avail=len(ids)
        if len(ids)>4096:ids=np.sort(np.random.default_rng(SEED+10*n+r).choice(ids,4096,replace=False))
        code=np.floor(x[ids]/30.).astype("i8")@np.array([73856093,19349663,83492791],"i8")
        keep=code%3==0
        uv,depth=T.project(x[ids],K[i],e[i])
        assert (depth>0.).all() and np.isfinite(uv).all()
        pairs.append((i,j,avail,ids,keep,uv))
    conf=dict(scan=n,parent=h["pins"][str(n)],mesh=cfg["mesh"],candidate=p.tolist(),ref=ref.tolist(),triplet=req["triplet"],photos=req["photos"],**params())
    return conf,p,ref,K,e,Y,pairs
def unit(a):
    b=a-a.mean(-1,keepdims=True)
    s=np.sqrt(np.mean(b*b,-1))
    return b/np.maximum(s[...,None],1e-10),s
def sample(im,x,y):
    h,w=im.shape
    ok=(x>=0.)&(x<w-1)&(y>=0.)&(y<h-1)
    u=np.clip(x,0.,np.nextafter(float(w-1),0.));v=np.clip(y,0.,np.nextafter(float(h-1),0.))
    a=u.astype("i4");b=v.astype("i4");u-=a;v-=b
    val=(im[b,a]*(1.-u)+im[b,a+1]*u)*(1.-v)+(im[b+1,a]*(1.-u)+im[b+1,a+1]*u)*v
    return val,ok.all(-1)
def windows(i,j,xy,K,e,Y,p,planes=None):
    pts=xy[:,None,:]+PIX
    fixed,ok=sample(Y[i],pts[...,0],pts[...,1])
    src,sx=unit(fixed)
    r=np.concatenate((pts,np.ones((*pts.shape[:2],1))),axis=2)@np.linalg.inv(K[i]).T@e[i,:3,:3]
    origin=-e[i,:3,3]@e[i,:3,:3]*1000.
    den=r@p[:3];assert (abs(den)>.15).all()
    c=-(origin@p[:3]+p[3])
    loc=origin+r[:,12,:]*(c/den[:,12])[:,None]
    assert abs(loc@p[:3]+p[3]).max()<1e-6
    # Camera-j projection of the full ray basis. Depth always in millimetres.
    beam=r@e[j,:3,:3].T@K[j].T
    shift=(origin@e[j,:3,:3].T+e[j,:3,3]*1000.)@K[j].T
    def cost(t):
        zz=t*beam[:,None,:,2]+shift[2]
        depth=(t>0.)&(zz>1e-6)
        def channel(d):return (t*beam[:,None,:,d]+shift[d])/np.maximum(zz,1e-6)
        y,inside=sample(Y[j],channel(0),channel(1))
        tg,st=unit(y)
        return (1.-(src[:,None,:]*tg).mean(-1)).clip(0.,2.),st,inside&depth.all(-1)
    if planes is None:
        cc,sy,inside=cost((c+SWEEP[None,:,None])/den[:,None,:])
        use=ok&inside.all(1)&(sx>=.012)&(sy[:,16]>=.012)
        return use,cc,loc
    h=np.stack(planes)
    divisor=(r@h[:,:3].T).transpose(0,2,1)
    v=abs(divisor)>1.e-10
    t=-(h[:,:3]@origin+h[:,3])[None,:,None]/np.where(v,divisor,1.)
    cc,sy,inside=cost(t)
    invalid=~(inside&v.all(-1)&(sy>1e-10))
    assert np.isfinite(cc).all()
    return np.where(invalid,2.,cc),invalid
def reliable(cost):
    peak=np.argmin(cost,axis=1);rows=np.arange(len(peak))
    mid=cost[rows,peak];left=cost[rows,(peak-1).clip(min=0)];right=cost[rows,(peak+1).clip(max=32)]
    den=left+right-2.*mid
    far=abs(peak[:,None]-np.arange(33))>=4
    gap=np.where(far,cost,3.).min(1)-mid
    good=(peak>0)&(peak<32)&(mid<.5)&(gap>=.03)&(den>1.e-10)&(left>mid)&(right>mid)
    b=SWEEP[peak]+.25*(left-right)/np.maximum(den,1.e-10)
    return good,b
def robust(M,y,w):
    beta=np.zeros(M.shape[1])
    for _ in range(40):
        wt=np.sqrt(w/np.maximum(1.,abs(y-M@beta)))
        pred,_,rank,_=np.linalg.lstsq(M*wt[:,None],y*wt,rcond=None)
        if rank<len(beta):return np.zeros_like(beta),False
        if abs(pred-beta).max()<1.e-10:return pred,True
        beta=pred
    return beta,True
def training(n,p,ref,K,e,Y,pairs):
    arr=[];rows=[];chosen=[]
    for r,(i,j,num,ids,hold,uv) in enumerate(pairs):
        chosen.append(np.column_stack((np.full(len(ids),r),ids,hold)))
        subset=uv[~hold];good=strong=strong0=reliableN=0
        for b in range(0,len(subset),192):
            ok,s,loc=windows(i,j,subset[b:b+192],K,e,Y,p)
            u,y=reliable(s);u&=ok
            good+=int(ok.sum());reliableN+=int(u.sum())
            strong0+=int((s[ok,16]<.5).sum());strong+=int((s[ok].min(1)<.5).sum())
            arr.append(np.column_stack((np.full(int(u.sum()),r),loc[u],y[u])))
        rows.append(dict(scan=n,pair=3*i+j,i=i,j=j,available=num,total=len(ids),train=len(subset),hold=int(hold.sum()),valid=good,strong=strong,base=strong0,reliable=reliableN))
    data=np.concatenate(arr) if arr else np.empty((0,5))
    a=data[:,0].astype("i4");loc=data[:,1:4];y=data[:,4]
    count=len(set(tuple(sorted(PAIRS[r])) for r in a))
    active=len(a)>=128 and count>=2
    zero=p.copy();slope=shuffle=zero;offset=0.;tilts=False
    if active:
        w=1./np.bincount(a)[a];w=w/w.sum()
        rng=np.random.default_rng(SEED+100*n);other=y.copy()
        for r in range(6):other[a==r]=rng.permutation(y[a==r])
        one=np.ones((len(y),1))
        offset=float(robust(one,y,w)[0][0])
        assert abs(offset-robust(one,other,w)[0][0])<1.e-8 and abs(offset)<=8.000001
        center=w@loc
        normal=p[:3];axis=np.eye(3)[np.argmin(abs(normal))]
        u=np.cross(normal,axis);u/=norm(u);v=np.cross(normal,u)
        M=np.column_stack((one,(loc-center)@u,(loc-center)@v))
        def angled(z):
            b,ok=robust(M,z,w)
            tilt=b[1]*u+b[2]*v
            plane=np.r_[normal-tilt,p[3]-b[0]+tilt@center]
            assert np.allclose(loc@plane[:3]+plane[3],-M@b,atol=1e-6)
            return plane/norm(plane[:3]),ok
        slope,ok1=angled(y);shuffle,ok2=angled(other);tilts=ok1 and ok2
        if not tilts:slope=shuffle=zero
    pos=p.copy();pos[3]-=offset
    neg=p.copy();neg[3]+=offset
    meta=dict(count=len(a),pairs=count,active=bool(active),tilts=bool(tilts),offset=offset)
    hp=dict(zip(ARMS,[p,ref,pos,slope,shuffle,neg]))
    assert all(abs(norm(f[:3])-1.)<1e-8 for f in hp.values())
    return rows,np.concatenate(chosen),data,{k:z.tolist() for k,z in hp.items()},meta
def predict(n):
    tic=time.monotonic()
    req,p,ref,K,e,Y,pairs=read(n)
    rows,chosen,data,bank,info=training(n,p,ref,K,e,Y,pairs)
    d=path(n);rec.put(d/"request.json",req);rec.table(d/"train.csv",rows)
    with (d/"anchors.npz").open("xb") as f:np.savez_compressed(f,chosen=chosen,data=data)
    rec.seal(d,req,[d/j for j in ("request.json","train.csv","anchors.npz")],planes=bank,info=info,seconds=time.monotonic()-tic)
    rec.verify(d,req)
    print("T2A_PRED",n,info,flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def score(n,pin):
    tic=time.monotonic();dest=path(n,"score")
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**params())
    d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,p,ref,K,e,Y,pairs=read(n);meta=rec.verify(d,cfg)
    doc=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)])
    rec.put(dest/"request.json",doc)
    chosen=np.concatenate([np.column_stack((np.full(len(ids),r),ids,hold)) for r,(i,j,num,ids,hold,uv) in enumerate(pairs)])
    with np.load(d/"anchors.npz") as f:assert np.array_equal(chosen,f["chosen"])
    planes=[np.array(meta["planes"][k]) for k in ARMS]
    assert np.array_equal(planes[0],p) and np.array_equal(planes[1],ref)
    stats=[];parts=[]
    for r,(i,j,num,ids,hold,uv) in enumerate(pairs):
        subset=uv[hold];valid=0
        obj=np.zeros(len(ARMS));strong=np.zeros_like(obj);bad=np.zeros_like(obj)
        for b in range(0,len(subset),192):
            xy=subset[b:b+192]
            ok,c,_=windows(i,j,xy,K,e,Y,p)
            a,iv=windows(i,j,xy,K,e,Y,p,planes)
            if not ok.any():continue
            assert abs(a[ok,0]-c[ok,16]).max()<1.e-7
            valid+=int(ok.sum())
            obj+=a[ok].sum(0);strong+=(a[ok]<.5).sum(0);bad+=iv[ok].sum(0)
            parts.append(np.column_stack((np.full(int(ok.sum()),r),ids[hold][b:b+192][ok],a[ok])))
        for u,name in enumerate(ARMS):
            stats.append(dict(scan=n,i=i,j=j,arm=name,hold=len(subset),n=valid,cost=float(obj[u]),strong=int(strong[u]),invalid=int(bad[u])))
    rec.table(dest/"full.csv",stats)
    with (dest/"paired.npz").open("xb") as f:np.savez_compressed(f,cost=np.concatenate(parts) if parts else np.empty((0,2+len(ARMS))))
    rec.seal(dest,doc,[dest/j for j in ("request.json","full.csv","paired.npz")],seconds=time.monotonic()-tic);rec.verify(dest,doc)
    print("T2A_SCORE",n,sum(r["n"] for r in stats[::len(ARMS)]),flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
