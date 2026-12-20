"""44G18. Fit missing-colour priors on source chart omissions. Never open a target photo."""
from . import r44_mipcommon as D
from .r44_mipcommon import P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
from torch.nn import functional as F
import cv2
FRAMES=("Geo","Shift","Local","Shuffle")
LAM=.01
LEVELS=(8,32,128,512)
MXS=32768
SEED=441801
def feat(x,zero,base,mu,ids,K,E):
    # Columns on the known context and the held-out location. x is zero in every masked pixel.
    h,w=zero.shape;assert (x[zero]==0).all()
    pos=np.flatnonzero(zero)[ids];assert len(pos)==len(base)
    a,b=np.divmod(pos,w)
    pts=np.stack((b,a,np.ones_like(a)),axis=1).astype("f8")
    world=pts@np.linalg.inv(K).T@E[:3,:3]
    world/=np.linalg.norm(world,axis=1)[:,None]
    xy=(pts[:,:2]+.5)*np.array([2./w,2./h])-1.
    uv=torch.as_tensor(xy,dtype=torch.float32,device="cuda")[None,:,None]
    g=np.concatenate([x,(~zero)[:,:,None].astype("f4")],axis=-1)
    y=torch.as_tensor(g,device="cuda").permute(2,0,1).contiguous()[None]
    cols=[np.ones((len(ids),1),"f4"),base-mu]
    for l in LEVELS:
        m=F.interpolate(y,size=(math.ceil(h/l),math.ceil(w/l)),mode="area")
        v=sh.numpy(F.grid_sample(m,uv,mode="bilinear",padding_mode="border",align_corners=False)[0,:,:,0].T)
        strength=v[:,3:]
        cols.extend([strength,v[:,:3]-strength*mu])
    cut=sum(x.shape[1] for x in cols)
    attrs=np.column_stack((xy,xy**2,xy[:,0]*xy[:,1],world)).astype("f4")
    interaction=((base-mu)[:,:,None]*attrs[:,None,:2]).reshape(-1,6)
    a=np.ascontiguousarray(np.concatenate(cols+[attrs,interaction],axis=1),dtype="f4")
    assert np.isfinite(a).all() and a.shape==(len(ids),34) and cut==20
    return a
def omitted(j,geo,draw,k,e,h,w):
    def leave(x):
        pts=x.chunk(N,dim=0);assert len(pts)==N and len(pts[j])==448*672
        return torch.cat([v for i,v in enumerate(pts) if i!=j],dim=0).contiguous()
    sub={k:leave(v) for k,v in geo.items()}
    _,out=H.direct(sub,lambda c:leave(draw(c)),k,e,h,w)
    alpha=out["alpha"]
    assert alpha.isfinite().all() and (alpha>=0.).all()
    return sh.numpy(alpha==0.),B.sha(sh.numpy(alpha))
def sample(j,im,z,mu,k,e):
    count=int(z.sum())
    if not count:return np.empty((0,34),"f4"),np.empty((0,3),"f4"),np.empty((0,3),"f4")
    rng=np.random.default_rng(SEED+100*N+j)
    idx=np.sort(rng.choice(count,size=min(count,MXS),replace=False))
    x=im.copy();x[z]=0
    base=D.D.low(x,z,mu)["smooth"][idx]
    vals=feat(x,z,base,mu,idx,k,e)
    return vals,im[z][idx]-base,base
def learn(rows,arm):
    n=20 if arm=="Local" else 34
    moments=[];data=[]
    for j,(x,y,b) in enumerate(rows):
        if arm=="Shuffle":y=y[np.random.default_rng(SEED+100*N+j+10).permutation(len(y))]
        x=x[:,:n].astype("f8");y=y.astype("f8")
        data.append((x,y,b))
        if len(y)>0:moments.append((j,(x.T@x)/len(y),(x.T@y)/len(y)))
    def estimate(skip):
        v=[s for s in moments if s[0]!=skip]
        if not v:return np.zeros((n,3))
        return np.linalg.solve(sum(s[1] for s in v)+np.eye(n)*LAM*len(v),sum(s[2] for s in v))
    p=estimate(-1);out=[];num=[];den=[]
    for j,(x,y,b) in enumerate(data):
        pred=x@estimate(j);truth=b+y
        # Cross-fit on omitted images. Coefficients use the other source masks only.
        if len(y)>0:
            num.append(float((pred*y).mean()));den.append(float((pred*pred).mean()))
        err=lambda z:float((z**2).mean()) if len(z) else 0.
        out.append(dict(arm=arm,source=j,count=len(y),baseline=err(y),full=err(np.clip(b+pred,0.,1.)-truth),
            aligned=num[-1] if len(y) else 0.,norm=den[-1] if len(y) else 0.))
    gamma=float(np.clip(sum(num)/sum(den),0.,1.)) if len(num)>=2 and sum(den)>1.e-10 else 0.
    assert np.isfinite(p).all() and 0<=gamma<=1.
    return p,gamma,out
def request(sc,t):
    snap=D.KMODEL[sc+str(N)]
    return dict(scene=sc,inputs=N,tag=t,compact=snap,levels=list(LEVELS),lam=LAM,samples=MXS,seed=SEED,
      code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,D.__file__,D.D.__file__,Q.__file__,H.__file__,P.__file__,sh.__file__)})
def run(sc,t):
    st=time.monotonic();q=request(sc,t);dest=P.root(sc,t)
    if not (dest/"verified.json").exists():
        rec.put(dest/"request.json",q)
        torch.cuda.reset_peak_memory_stats()
        pin,meta,geo,draw=P.model(sc,q["compact"])
        (K,E,images,_),sig=Q.read(sc,pin);assert sig==meta
        mu=D.D.X.color_prior(sc,pin);scale=2 if sc in B.data.INDOOR else 4
        rows=dict(Geo=[],Shift=[]);masks=[]
        for j,y in enumerate(images):
            h,w=[int(math.ceil(v/scale)) for v in y.shape[:2]]
            k=Q.cal.resize(K[j],y.shape[:2],(h,w))
            im=cv2.resize(y.astype("f4")/255.,(w,h),interpolation=cv2.INTER_AREA)
            z,alpha=omitted(j,geo,draw,k,E[j],h,w)
            a=np.roll(z,(h//2,w//2),axis=(0,1));assert a.sum()==z.sum()
            masks.append(dict(source=j,height=h,width=w,alpha=alpha,zero=B.sha(z),shift=B.sha(a),
                n=int(z.sum()),total=z.size,common=int((a&z).sum()),image=B.sha(im),camera=B.sha(k)))
            for mode,mask in [("Geo",z),("Shift",a)]:
                rows[mode].append(sample(j,im,mask,mu,k,E[j]))
            print("OMIT_MASK",sc,j,h,w,int(z.sum()),flush=True)
            gc.collect();torch.cuda.empty_cache()
        fit={};cv=[];stats=[]
        for arm in FRAMES:
            p,g,o=learn(rows["Shift" if arm=="Shift" else "Geo"],arm);cv+=o
            fit[arm]=dict(weight=p.tolist(),gamma=g)
            stats.append(dict(arm=arm,gamma=g,original=float(np.mean([x["baseline"] for x in o])),
                          cv=float(np.mean([x["full"] for x in o])),norm=float(np.linalg.norm(p))))
        files=[dest/"request.json",dest/"fit.json"]
        rec.put(files[-1],dict(source=pin,geometry=sh.geo_digest(geo),mu=mu.tolist(),models=fit))
        for name,table in [("masks",masks),("cv",cv),("models",stats)]:
            f=dest/(name+".csv");rec.table(f,table);files.append(f)
        rec.seal(dest,q,files,elapsed=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(dest,q);print("OMIT_FIT",sc,N,rec.sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="omit1");a=p.parse_args()
    assert __debug__;T.setup();cv2.setNumThreads(1)
    with torch.no_grad():
        for sc in SCENES:run(sc,a.tag);gc.collect();torch.cuda.empty_cache()
