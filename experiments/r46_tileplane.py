"""46T2C. Predict robust slopes from training-only first-eligible windows; lock all before comparison on withheld cells."""
from . import r46_planematch as Q, r46_anchorscale as G
from .r46_planematch import rec,A,Path,np,o,torch,cv2,time,sys,gc,norm,PAIRS,PIX,SWEEP,unit,sample,robust
PIN="d772242e37e0cff4d49d30b52129a1a52e381efdd4d58b7f93d72078e104fc09"
ANCHORS={"24":"f57dce1249940d86f9bd6245197a0ff436c25b35f9799ae85eec650e34ece80a","37":"ccc2f3c2c35c2df2a0ab3c5e4901dfb809285e52534aef193ed0950940436f58","40":"dc1d38c025e0e97c1ffc602369081425808750e1d9eef52a99557286fdb0cb98","106":"ad021ec92eb55f8a0775d4ac3447b891714556cf450fd0b5c8dc3a0d62c5a0b3"}
ROOT=rec.checked(rec.base(46)/"results/46T2C-tileplane/v1")
ARMS=("Self","Refit","Old","Move","TiltPair","Shuffle","Mirror","Tilt")
SEED=462033
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,train=ANCHORS,arms=list(ARMS),seed=SEED,width=30,scales=list(G.SCALES))
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(Q.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**Q.params())
    old=Q.path(n);rec.match(old/"verified.json",h["pins"][str(n)])
    cfg,p,ref,K,e,Y,pairs=Q.read(n);sl=rec.verify(old,cfg)
    src=G.path(n);rec.match(src/"verified.json",ANCHORS[str(n)])
    v=rec.verify(src);info=v["meta"]
    assert v["request"]["pin"]==PIN and v["request"]["pred"]==h["pins"][str(n)]
    assert v["request"]["code"]==rec.sha(Path(G.__file__))
    req,z,k,e0,_,_=A.source(n);assert np.array_equal(e,e0) and req["triplet"]==cfg["triplet"]
    z,k=z.astype(float),k.astype(float)
    mesh=rec.match(Q.E.OUT/f"fixed-{n}-c1/cold/products/surface.ply",cfg["mesh"])
    g=o.io.read_triangle_mesh(str(mesh));g.scale(1000.,center=(0.,0.,0.))
    x=np.array(g.vertices);del g
    doc=dict(scan=n,pred=h["pins"][str(n)],model=cfg["mesh"],triplet=cfg["triplet"],**params())
    return doc,p,ref,np.array(sl["planes"]["Tilt"]),K,e,Y,pairs,z,k,x,info
def split(cells):
    return cells@np.array([73856093,19349663,83492791],"i8")%3==0
def fit(n,p,ref,old,K,e,pairs,x,status):
    with np.load(G.path(n)/"anchors.npz",allow_pickle=False) as f:data=f["data"]
    assert len(data)==status["total"]
    rr=data[:,0].astype(int);ids=data[:,1].astype("i8")
    cell=np.floor(x[ids]/30.).astype("i8");b=data[:,6]
    assert np.array_equal(cell,data[:,2:5]) and not split(cell).any()
    assert len(np.unique(cell,axis=0))==status["cells"] and np.isfinite(b).all() and (abs(b)<8.001).all()
    assert status["pairs"]==len(set(tuple(sorted(PAIRS[l])) for l in rr))
    assert status["compared"]==int(data[data[:,5]>1,7].sum()) and status["repeat"]==int(data[data[:,5]>1,8].sum())
    active=status["total"]>=128 and status["cells"]>=8 and status["pairs"]>=2 and status["compared"]>0 and status["repeat"]>=status["compared"]*.70
    hp=dict(Self=p,Refit=ref,Old=old,Move=p,TiltPair=p,Shuffle=p,Mirror=p,Tilt=p)
    meta=dict(**status,active=bool(active),tilt=0.,offset=0.,flat=0.,span=0.)
    if not active:return hp,meta
    loc=np.zeros((len(rr),3));w=np.zeros(len(rr));pair=np.zeros(len(rr))
    rng=np.random.default_rng(SEED+n);shuf=b.copy()
    for r,(i,j,num,code,hold,uv) in enumerate(pairs):
        u=rr==r
        if not u.any():continue
        z=np.searchsorted(code,ids[u])
        assert np.array_equal(ids[u],code[z]) and not hold[z].any()
        assert len(set(ids[u]))==int(u.sum())
        ray=np.column_stack((uv[z],np.ones(len(z))))@np.linalg.inv(K[i]).T@e[i,:3,:3]
        org=-e[i,:3,3]@e[i,:3,:3]*1000.
        loc[u]=org-ray*((org@p[:3]+p[3])/(ray@p[:3]))[:,None]
        _,group,count=np.unique(cell[u],axis=0,return_inverse=True,return_counts=True)
        w[u]=1./(len(count)*count[group.reshape(-1)])
        pair[u]=1./u.sum();shuf[u]=rng.permutation(b[u])
        assert abs(w[u].sum()-1.)<1.e-10
    assert abs(loc@p[:3]+p[3]).max()<1.e-6 and (w>0.).all()
    w/=w.sum();pair/=pair.sum();ctr=w@loc
    a=p[:3];u=np.cross(a,np.eye(3)[np.argmin(abs(a))]);u/=norm(u);v=np.cross(a,u)
    one=np.ones((len(b),1));M=np.column_stack((one,(loc-ctr)@u,(loc-ctr)@v))
    span=float(np.sqrt(max(0.,np.linalg.eigvalsh((M[:,1:].T*w)@M[:,1:])[0])))
    constant=robust(one,b,w)[0][0]
    def plane(s):
        d=s[1]*u+s[2]*v
        h=np.r_[a-d,p[3]-s[0]+d@ctr]
        assert np.allclose(loc@h[:3]+h[3],-M@s,atol=1.e-6)
        return h/norm(h[:3])
    beta,ok=robust(M,b,w);gamma,g1=robust(M,b,pair);alt,g2=robust(M,shuf,w)
    assert ok and g1 and g2
    hp.update(Move=plane([constant,0.,0.]),TiltPair=plane(gamma),Shuffle=plane(alt),Mirror=plane(beta*[1.,-1.,-1.]),Tilt=plane(beta))
    tilt=np.degrees(np.arccos(np.clip(a@hp["Tilt"][:3],-1.,1.)))
    meta.update(tilt=float(tilt),offset=float(beta[0]),flat=float(constant),span=span)
    assert all(abs(norm(q[:3])-1.)<1.e-8 for q in hp.values())
    return hp,meta
def predict(n):
    tic=time.monotonic()
    cfg,p,ref,old,K,e,Y,pairs,z,k,x,status=read(n)
    hp,meta=fit(n,p,ref,old,K,e,pairs,x,status)
    assert tuple(hp)==ARMS
    d=path(n);rec.put(d/"request.json",cfg)
    rec.seal(d,cfg,[d/"request.json"],planes={k:y.tolist() for k,y in hp.items()},info=meta,seconds=time.monotonic()-tic)
    rec.verify(d,cfg)
    print("T2C_PRED",n,meta["active"],meta["tilt"],meta["span"],flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)

def windows(i,j,xy,K,e,Y,p,planes,scale):
    pts=xy[:,None,:]+PIX*scale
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
    h=np.stack(planes)
    divisor=(r@h[:,:3].T).transpose(0,2,1)
    v=abs(divisor)>1.e-10
    t=-(h[:,:3]@origin+h[:,3])[None,:,None]/np.where(v,divisor,1.)
    cc,sy,inside=cost(t)
    invalid=~(inside&v.all(-1)&(sy>1e-10))
    assert np.isfinite(cc).all()
    return np.where(invalid,2.,cc),invalid

def score(n,pin):
    tic=time.monotonic()
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**params())
    d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,p,ref,old,K,e,Y,pairs,z,k,x,status=read(n);doc=rec.verify(d,cfg)
    planes=[np.array(doc["planes"][l]) for l in ARMS]
    for q,f in zip(planes,[p,ref,old]):assert np.array_equal(q,f)
    dest=path(n,"score");req=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)])
    rec.put(dest/"request.json",req)
    blocks=[];stats=[]
    for r,(i,j,num,ids,hold,uv) in enumerate(pairs):
        data=uv[hold];src=ids[hold];avail=np.ones(len(data),bool)
        cell=np.floor(x[src]/30.).astype("i8")
        assert split(cell).all()
        for scale in G.SCALES:
            pending=np.flatnonzero(avail);count=0
            for a in range(0,len(pending),192):
                u=pending[a:a+192];pts=data[u]
                b=G.windows(i,j,pts,K,e,Y,p,scale,z,k)
                use=(b[:,:3]>0.).all(1)&(b[:,6]>=23)
                if not use.any():continue
                v=u[use];count+=len(v);avail[v]=False
                scores,bad=windows(i,j,pts[use],K,e,Y,p,planes,scale)
                assert not bad[:,0].any()
                assert np.array_equal(scores[:,0]<.5,b[use,4]>0.)
                if not doc["info"]["active"]:
                    assert np.array_equal(scores[:,0],scores[:,-1])
                blocks.append(np.column_stack((np.full(len(v),r),src[v],cell[v],np.full(len(v),scale),scores,bad)))
            stats.append(dict(i=i,j=j,scale=scale,total=len(data),remaining=int(avail.sum()),chosen=count))
    vals=np.concatenate(blocks) if blocks else np.empty((0,6+2*len(ARMS)))
    assert len(vals)==sum(x["chosen"] for x in stats)
    assert len(set(tuple(u) for u in vals[:,:2]))==len(vals)
    rec.table(dest/"support.csv",stats)
    with (dest/"paired.npz").open("xb") as f:np.savez_compressed(f,values=vals)
    summary=[];rows=[]
    for s,keep in (("Full",np.ones(len(vals),bool)),("Small",vals[:,5]==1),("Extra",vals[:,5]>1)):
        bank=[];a=vals[keep]
        for r,(i,j) in enumerate(PAIRS):
            f=a[a[:,0]==r];cnt=len(f)
            if not cnt:continue
            cost=f[:,6:6+len(ARMS)]
            bank.append(cost.mean(0))
            for u,arm in enumerate(ARMS):
                rows.append(dict(scan=n,arm=arm,part=s,pair=r,n=cnt,cost=cost[:,u].sum(),high=int((cost[:,u]<.5).sum()),invalid=int(f[:,6+len(ARMS)+u].sum())))
        if not bank:continue
        groups=len(np.unique(a[:,2:5],axis=0))
        for u,arm in enumerate(ARMS):
            v=a[:,6+u]
            summary.append(dict(scan=n,arm=arm,part=s,pairs=len(bank),n=len(a),cells=groups,mu=np.mean(bank,axis=0)[u],median=np.median(v),raw=v.sum(),high=int((v<.5).sum()),invalid=int(a[:,6+len(ARMS)+u].sum())))
    rec.table(dest/"full.csv",summary);rec.table(dest/"pairs.csv",rows)
    rec.seal(dest,req,[dest/f for f in ("request.json","full.csv","pairs.csv","support.csv","paired.npz")],seconds=time.monotonic()-tic)
    rec.verify(dest,req)
    print("T2C_SCORE",n,len(vals),len(rows),flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
