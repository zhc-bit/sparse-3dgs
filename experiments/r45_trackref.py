"""Blinded tracking and PnP on uncomposited frames. No commanded positions for flow initialization."""
from . import r45_vbook as B
from .r45_vbook import Path,sha,np,time,argparse,hashlib,json
import cv2,csv
FRONT="7b95c404141b5416265739f17c70cea429adddedf71e3426d44cebbb81beac0c"
MODELS=["Replayed","Reference","Geometry","viewcrafter","cami2v"]
def get(n,arm):
    g,cp,p=B.guide(n,arm)
    with np.load(cp) as c:a={k:c[k] for k in c.files}
    with np.load(cp.parent/(arm+".npz")) as f:a.update({k:f[k] for k in f.files if k!="rgb"})
    a["hold"]=np.unpackbits(a["hold"],axis=-1).astype(bool)
    a["visible"]=np.unpackbits(a["visible"],axis=-1).astype(bool)
    a["E"]=a["poses"][B.ARMS.index(arm)]
    a["src"]=g
    a["meta"]=p
    return a
def generated(model,n,arm,seed,a):
    d=B.dest(model,n,arm,seed);proof=sha(d/"verified.json");m=B.read(d/"verified.json",proof)
    for k,h in m["files"].items():assert sha(d/k)==h
    q=json.loads((d/"request.json").read_bytes())
    for k,v in dict(model=model,scan=n,arm=arm,seed=seed,**a["meta"]).items():assert q[k]==v
    x=np.load(d/"frames.npy",allow_pickle=False);assert list(x.shape)==m["shape"] and x.dtype==np.uint8
    if model=="cami2v":
        assert x.shape==(16,256,256,3)
        y=np.zeros((16,576,1024,3),"u1")
        for i in range(16):y[i,:,128:896]=cv2.resize(x[i,32:224],(768,576),interpolation=cv2.INTER_LINEAR)
        x=y
    assert x.shape==(16,576,1024,3);x[:,:,:128]=0;x[:,:,896:]=0
    return x,proof,float(m["seconds"]),int(m["peak"])
def reference(n):
    d=B.ROOT/"blind";m=B.read(d/"sealed/verified.json",FRONT)["request"]
    p=d/f"scan{n}/r64";v=B.read(p/"verified.json",m["pins"][f"{n}_64"])
    assert sha(p/"reference.npz")==v["files"]["reference.npz"]
    with np.load(p/"reference.npz") as r:return {k:r[k] for k in ["sensor","depth","rgb","e"]}
def chart(n):
    x=reference(n);z=x["depth"].astype("f4")
    ker=np.ones((3,3),np.uint8);w,h=1600,1200
    resize=lambda a:cv2.resize(a,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    depth=cv2.resize(z,(w,h),interpolation=cv2.INTER_LINEAR)
    jump=resize(cv2.dilate(z,ker)-cv2.erode(z,ker))>.008
    depth[jump]=resize(z)[jump]
    yy,xx=np.indices((h,w))
    sensor=x["sensor"].astype("f8")
    rays=np.stack([xx.ravel(),yy.ravel(),np.ones(h*w)],1)@np.linalg.inv(sensor).T
    return rays*depth.reshape(-1,1),sensor,x["rgb"]
def nocut(x,a):
    # Same visibility and exact guide outside the withheld marker area. Reconstruct only the holes.
    v=a["src"].copy();src,K0,rgb=x;K=a["K"];E=a["E"]
    for i in range(1,16):
        mask=a["hold"][i]&a["visible"][i]
        if not mask.any():continue
        if np.array_equal(E[i],E[0]):v[i,mask]=v[0,mask];continue
        yy,xx=np.nonzero(mask);R=E[i,:3,:3]@np.linalg.inv(E[0,:3,:3]);b=E[i,:3,3]-R@E[0,:3,3]
        if np.linalg.norm(b)<1.e-6:b=np.zeros_like(b)
        # For small guide holes, use the same forward z-buffer, no inpainting.
        w=src@R.T+b;q=w@K.T
        u,y=np.rint(q[:,:2]/q[:,2:]).astype("i4").T
        keep=(w[:,2]>.01)&(u>=128)&(u<896)&(y>=0)&(y<576)
        keep&=mask[y.clip(0,575),u.clip(0,1023)]
        z=np.full(mask.shape,np.inf);np.minimum.at(z,(y[keep],u[keep]),w[keep,2])
        good=np.isfinite(z[yy,xx])
        assert good.mean()>.999
        xx=xx[good];yy=yy[good]
        rays=np.stack([xx,yy,np.ones(len(xx))],1)@np.linalg.inv(K).T
        loc=((rays*z[yy,xx,None]-b)@np.linalg.inv(R).T)@K0.T
        uv=(loc[:,:2]/loc[:,2:]).astype("f4")
        v[i,yy,xx]=cv2.remap(rgb,uv[:,None],None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]
    assert np.array_equal(v[~a["hold"]],a["src"][~a["hold"]])
    return v
def raw(n,arm,a,model,seed,x):
    st=time.monotonic();g=a["src"]
    if model=="Geometry":im=nocut(x,a)
    elif model=="Replayed":im=g
    elif model=="Reference":im=np.repeat(g[:1],16,axis=0)
    else:return generated(model,n,arm,seed,a)
    h=hashlib.sha256(im.tobytes()).hexdigest()
    return im,h,time.monotonic()-st,0
def mono(v):return cv2.cvtColor(v,cv2.COLOR_RGB2GRAY)
def normpatch(image,p):
    r=np.stack([cv2.getRectSubPix(image,(9,9),tuple(q)) for q in p.astype("f4")]).astype("f4").reshape(len(p),-1)
    r-=r.mean(1,keepdims=True)
    return r/np.linalg.norm(r,axis=1,keepdims=True).clip(.005)
def lk(img,a):
    z=a["anchorUV"].astype("f4");first=mono(a["src"][0]);prev=first;T=normpatch(first,z)
    valid=np.ones(len(z),bool);path=[];score=[];gap=[];alive=[]
    def step(u,v,c):
        p,m,_=cv2.calcOpticalFlowPyrLK(u,v,c,None,winSize=(31,31),maxLevel=4,
                   criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01),minEigThreshold=.0001)
        return p.reshape(-1,2),m.ravel().astype(bool)
    for i,im in enumerate(img):
        cur=mono(im)
        xy,m=step(prev,cur,z);old,k=step(cur,prev,xy)
        fb=np.linalg.norm(old-z,axis=1)
        m&=k&(fb<=1.5)&(xy[:,0]>=133)&(xy[:,0]<891)&(xy[:,1]>=5)&(xy[:,1]<571)
        xy[~m]=z[~m];valid&=m
        sim=(T*normpatch(cur,xy)).sum(1)
        alive.append(valid&(sim>=.55));path.append(xy);score.append(sim);gap.append(fb)
        z=xy;prev=cur
    return {k:np.stack(v) for k,v in dict(uv=path,ncc=score,fb=gap,keep=alive).items()}
def invert(e):return np.linalg.inv(e)[:3,3]
def proj(X,K,R,b):
    z=X@R.T+b.ravel();v=z@K.T
    return v[:,:2]/v[:,2:],z[:,2]
def rt(r,t):
    R=cv2.Rodrigues(r)[0]
    return R,-R.T@t.ravel()
def pose(a,i,flow):
    E=a["E"];K=a["K"].astype("f8");ref=E[0]
    X=a["anchor"]@ref[:3,:3].T+ref[:3,3]
    y=flow["uv"][i].astype("f8")
    eligible=a["eligible"][i]
    ok=flow["keep"][i]&eligible
    if i==0:assert np.all(eligible)
    fit=ok&a["fit"];test=ok&~a["fit"]
    cmd=E[i]@np.linalg.inv(ref)
    desire=invert(cmd);dist=np.linalg.norm(desire);u=desire/max(dist,1.e-8)
    expect,h=proj(X,K,cmd[:3,:3],cmd[:3,3])
    if i:assert np.all(a["hold"][i,np.rint(expect[eligible,1]).astype(int),np.rint(expect[eligible,0]).astype(int)])
    def med(v):return float(np.median(v)) if len(v) else -1.
    r=dict(frame=i+1,fit=int(fit.sum()),test=int(test.sum()),possible=int(eligible.sum()),track=int(flow["keep"][i].sum()),
           planned=float(dist*1000),expectedpx=med(np.linalg.norm(expect[ok]-y[ok],axis=1)),
           inliers=0,cells=0,holdmed=-1.,good=0,length=-1.,ratio=-99.,transverse=-1.,rotation=-1.,lo=-99.,hi=-99.,same=0)
    missing=np.full((4,4),np.nan)
    if fit.sum()<6:return r,missing
    cv2.setRNGSeed(95291+i)
    success,v,b,idx=cv2.solvePnPRansac(np.ascontiguousarray(X[fit]),y[fit],K,None,
           iterationsCount=700,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not success or idx is None or len(idx)<6:return r,missing
    f=np.flatnonzero(fit)[idx.ravel()]
    v,b=cv2.solvePnPRefineLM(X[f],y[f],K,None,v,b)
    R,at=rt(v,b);xy,depth=proj(X,K,R,b)
    err=np.linalg.norm(xy-y,axis=1);use=fit&(err<=3.)&(depth>.01)
    cells=len(np.unique(a["cell"][use],axis=0))
    err[depth<=.01]=np.inf
    held=med(err[test])
    valid=use.sum()>=12 and cells>=4 and test.sum()>=8 and 0<=held<=3.
    ratio=float(at@u/dist) if dist>1.e-7 else -99.
    lateral=float(np.linalg.norm(at-u*(at@u))*1000.)
    angle=float(np.degrees(np.arccos(np.clip((np.trace(R@cmd[:3,:3].T)-1.)/2.,-1.,1.))))
    r.update(inliers=int(use.sum()),cells=cells,holdmed=held,good=int(valid),length=float(np.linalg.norm(at)*1000),
             ratio=ratio,transverse=lateral,rotation=angle,same=int(ratio>0.))
    if valid and dist>1.e-7:
        gen=np.random.default_rng(3892+i);h=[]
        for j in range(64):
            sub=gen.choice(np.flatnonzero(use),int(use.sum()))
            if len(np.unique(sub))<6:continue
            vv,bb=cv2.solvePnPRefineLM(X[sub],y[sub],K,None,v.copy(),b.copy())
            h.append(rt(vv,bb)[1]@u/dist)
        if len(h)>=32:r["lo"],r["hi"]=map(float,np.quantile(h,[.025,.975]))
    e=np.eye(4);e[:3,:3]=R;e[:3,3]=b.ravel()
    return r,e@ref
def fitpose(a,flow):
    r=[];E=[]
    for i in range(16):
        row,e=pose(a,i,flow);r.append(row);E.append(e)
    return r,np.stack(E)
def table(f,data):
    with f.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,list(data[0]));writer.writeheader();writer.writerows(data)
def one(n,arm,a,model,seed,im,info,folder,tracker=lk):
    t=time.monotonic();code=info[0]
    def image_error(m):
        x=im[1:][m[1:]];y=a["src"][1:][m[1:]]
        if not len(x):return -1.,-1.
        return float(np.mean(np.abs(x.astype("i2")-y))),float(np.mean((x==y).all(axis=1)))
    rel,same=image_error(a["visible"]&~a["hold"])
    flow=tracker(im,a);rows,E=fitpose(a,flow)
    x=dict(scan=n,arm=arm,model=model,seed=seed,hash=code,source_seconds=info[1],peak=info[2],
           known=rel,identical=same,first=float(np.abs(im[0,:,128:896].astype("i2")-a["src"][0,:,128:896]).mean()))
    for y in rows:y.update({k:x[k] for k in ("scan","arm","model","seed")})
    def summarize(rows,p):
        u=[v for v in rows if v["good"]];m=[v for v in u if v["same"] and v["lo"]>0]
        z={p+"Good":len(u),p+"Fwd":len(m),p+"Can":sum(r["possible"]>=20 for r in rows)}
        for w in ["fit","test","inliers","holdmed","length","ratio","transverse","rotation","expectedpx"]:
            src=rows if w in ["fit","test","inliers"] else u
            z[p+w]=float(np.median([v[w] for v in src])) if src else -999.
        return z
    x.update(**summarize(rows[1:10],"early"),**summarize(rows[10:],"late"))
    x["read_seconds"]=time.monotonic()-t
    f=folder/f"{model}-{arm}-{seed}.npz"
    with f.open("xb") as out:np.savez_compressed(out,**flow,E=E)
    print("TRACK",n,model,arm,seed,*[x[k] for k in ("earlyGood","lateGood","earlyFwd","lateFwd")],
          round(x["earlyratio"],3),round(x["lateratio"],3),round(x["earlylength"],2),round(x["latelength"],2),flush=True)
    return x,rows,f
def run(n,kind,tag,models,tracker=lk,code=__file__):
    assert tag.isalnum() and n in B.SCANS and kind.isalnum()
    d=B.ROOT/"motion"/tag/f"scan{n}"/kind
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=False)
    st=time.monotonic();req=dict(scan=n,source=B.LOCK,tag=tag,kind=kind,models=models,
        codes={Path(f).name:sha(Path(f).resolve()) for f in [__file__,B.__file__,code]})
    B.write(d/"request.json",req);files=[d/"request.json"];stats=[];rows=[]
    x=chart(n) if "Geometry" in models else None
    for arm in B.ARMS:
        a=get(n,arm)
        for model in models:
            for seed in B.SEEDS if model in ["viewcrafter","cami2v"] else [0]:
                im,*info=raw(n,arm,a,model,seed,x)
                z,s,f=one(n,arm,a,model,seed,im,info,d,tracker)
                stats.append(z);rows+=s;files.append(f)
    for k,y in [("summary",stats),("frames",rows)]:
        f=d/(k+".csv");table(f,y);files.append(f)
    B.write(d/"verified.json",dict(request=req,files={p.name:sha(p) for p in files},seconds=time.monotonic()-st))
    print("MOTION",n,kind,len(rows),sha(d/"verified.json"),flush=True)
def args():
    p=argparse.ArgumentParser()
    p.add_argument("--scan",choices=B.SCANS,type=int,required=True)
    p.add_argument("--kind",choices=["control","viewcrafter","cami2v"],required=True)
    p.add_argument("--tag",default="lk1")
    x=p.parse_args();cv2.setNumThreads(1)
    return x.scan,x.kind,x.tag,MODELS[:3] if x.kind=="control" else [x.kind]
if __name__=="__main__":
    assert __debug__;run(*args())
