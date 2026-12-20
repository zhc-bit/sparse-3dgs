"""45B7. Reprojection estimated solely from fitting points, with frozen photometric checks."""
from . import r45_content as C
from .r45_content import S,Z,T,V,B,np,cv2,sha,Path,json,csv,time,gc,argparse,ROOT
REF="3717bb4be43ecf8081bc00de3e4cee94d97ff85bf445cfaf9cd5cd11f943699c"
POL=("Plane","Raw","Align","Reverse","Free")
DXY=C.offsets(2)
def prove():
    d=ROOT/"content1";v=B.read(d/"verified.json",REF)
    for k,h in v["files"].items():assert sha(d/k)==h
    assert v["request"]["code"]==sha(Path(C.__file__).resolve())
    return d
def fit(a,path):
    # Recover the unique target test inside the fit split. Ignore stored all-anchor uniqueness.
    idx=a["fit"]; X=a["anchor"][idx];ref=a["E"][0]
    X=X@ref[:3,:3].T+ref[:3,3];K=a["K"].astype("f8")
    with np.load(path) as h:
        obs=h["uv"][:,idx]
        gap=h["gap"][:,idx]
    poses={}
    for j in range(1,16):
        y=obs[j];p=y-[128.,0.]
        _,u,c=np.unique(p,axis=0,return_inverse=True,return_counts=True)
        use=(gap[j]<=1.5)&(c[u.reshape(-1)]==1)&a["eligible"][j,idx]
        use&=(p[:,0]>=5)&(p[:,0]<763)&(p[:,1]>=5)&(p[:,1]<571)
        if use.sum()<12:continue
        cv2.setRNGSeed(95291+j)
        yes,v,b,z=cv2.solvePnPRansac(np.ascontiguousarray(X[use]),np.ascontiguousarray(y[use]),K,None,
            iterationsCount=700,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not yes or z is None or len(z)<6:continue
        m=np.flatnonzero(use)[z.ravel()]
        v,b=cv2.solvePnPRefineLM(X[m],y[m],K,None,v,b)
        R,_=V.rt(v,b);uv,h=V.proj(X,K,R,b)
        ok=use&(np.linalg.norm(uv-y,axis=1)<=3.)&(h>.01)
        if ok.sum()<12 or len(np.unique(a["cell"][idx][ok],axis=0))<4:continue
        e=np.eye(4);e[:3,:3]=R;e[:3,3]=b.ravel();poses[j]=e@ref
    return poses
def inner(v):return v.reshape(-1,9,9,3)[:,2:7,2:7].reshape(-1,25,3)
def predict(a,path,img,ix):
    poses=fit(a,path);assert not a["fit"][ix[:,1]].any()
    out={k:np.zeros((len(ix),25,3),"f4") for k in POL[1:]}
    rows=[];vector=np.zeros((len(ix),2),"f8")
    for j in range(1,16):
        sel=ix[:,0]==j;r=ix[sel];X=a["anchor"][r[:,1]];centre=r[:,2:4]
        proj=lambda e:V.proj(X,a["K"].astype("f8"),e[:3,:3],e[:3,3])
        orig,h=proj(a["E"][j]);assert (h>.01).all() and np.array_equal(np.rint(orig),centre)
        xy,z=proj(poses.get(j,a["E"][j]));delta=xy-orig
        assert np.isfinite(delta).all()
        length=np.linalg.norm(delta,axis=1)
        limit=delta*np.minimum(1.,1.5/np.maximum(length,1.e-9))[:,None]
        valid=(z>.01)&(centre[:,0]+delta[:,0]>=131)&(centre[:,0]+delta[:,0]<893)&(centre[:,1]+delta[:,1]>=3)&(centre[:,1]+delta[:,1]<573)
        free=delta*valid[:,None];limit=limit*(z>.01)[:,None]
        vector[sel]=delta
        for mode,add in (("Raw",np.zeros_like(delta)),("Align",limit),("Reverse",-limit),("Free",free)):
            p0=centre[:,None,:]+DXY[None,:,:]+add[:,None,:]
            y0=np.floor(p0).astype(int)
            mask=np.ones(y0.shape[:2],bool)
            # Include all four bilinear neighbours, even exact integer positions.
            for dx in (0,1):
                for dy in (0,1):mask&=a["hold"][j,y0[:,:,1]+dy,y0[:,:,0]+dx]
            if mode!="Free":assert mask.all()
            out[mode][sel]=cv2.remap(img[j].astype("f4"),p0.astype("f4"),None,cv2.INTER_LINEAR)
        rows.append(dict(frame=j+1,n=len(r),pose=int(j in poses),shift=float(np.mean(length)),
             clipped=int((length>1.5).sum()),fallback=int((~valid).sum()),outside=float(1.-mask.mean())))
    return out,rows,vector
def seal(d):
    base=prove();assert d.resolve()==d;d.mkdir(parents=True,exist_ok=False)
    req=dict(code=sha(Path(__file__).resolve()),source=REF,models=list(POL),limit=1.5)
    B.write(d/"request.json",req);audit=[]
    for n in B.SCANS:
        p,I=S.prove(n);T.base(n)
        for arm in B.ARMS[:2]:
            a=V.get(n,arm)
            for seed in B.SEEDS:
                f,g,h,_=T.pair(n,arm,seed,a,None,"extend1")
                with np.load(base/f"{n}-{arm}-{seed}.npz") as x:
                    ix=x["meta"]
                    for m,img in (("Native",f),("Extend",g[:16])):
                        assert Z.rgbhash(img)==I[arm,m,seed]["video"]
                        out,q,delta=predict(a,p/f"{m}-{arm}-{seed}.npz",img,ix)
                        assert np.array_equal(out["Raw"],inner(x[m]))
                        audit.extend([dict(scan=n,arm=arm,seed=seed,model=m,**r) for r in q])
                        with (d/f"{n}-{arm}-{seed}-{m}.npz").open("xb") as z:
                            np.savez_compressed(z,meta=ix,delta=delta,Plane=inner(x["Plane"]),**out)
                del f,g
    assert len(audit)==240
    V.table(d/"audit.csv",audit)
    B.write(d/"verified.json",dict(request=req,files={z.name:sha(z) for z in d.iterdir()}))
    print("CONTENT_INPUT",sum(r["pose"] for r in audit),sum(r["n"] for r in audit),sha(d/"verified.json"),flush=True)
def score(d,pin):
    v=B.read(d/"verified.json",pin)
    assert v["request"]["source"]==REF and v["request"]["code"]==sha(Path(__file__).resolve())
    for k,h in v["files"].items():assert sha(d/k)==h
    s=d/"read";s.mkdir(exist_ok=False);rows=[];gt={}
    for n in B.SCANS:
        _,I=S.prove(n);chart=V.chart(n)
        for arm in B.ARMS[:2]:
            a=V.get(n,arm);full,h,_,_=V.raw(n,arm,a,"Geometry",0,chart)
            assert h==I[arm,"Geometry",0]["sign"];gt[str(n)+arm]=h
            for seed in B.SEEDS:
                for m in ("Native","Extend"):
                    with np.load(d/f"{n}-{arm}-{seed}-{m}.npz") as obj:
                        ix=obj["meta"];x={k:obj[k].astype("f8") for k in POL}
                    y=inner(C.crop(full,ix)).astype("f8")
                    r={k:C.metric(x[k],y) for k in POL}
                    for k in POL:
                        q=r[k]
                        for j,(i,idx,cx,cy,nr) in enumerate(ix):
                            rows.append(dict(scan=n,arm=arm,seed=seed,model=m,name=k,frame=i+1,point=idx,
                                **{key:val[j] for key,val in q.items()},beat=int(q["mae"][j]<r["Plane"]["mae"][j]),
                                flip=int(q["ac"][j]<r["Reverse"]["ac"][j]),flipcorr=q["corr"][j]-r["Reverse"]["corr"][j]))
    keys=("scan","arm","seed","model","name")
    frames=C.group(rows,keys+("frame",));clips=[]
    for stage,a,b in (("early",2,10),("late",11,16),("end",16,16)):
        clips.extend([dict(stage=stage,**z) for z in C.group([v for v in frames if a<=v["frame"]<=b],keys)])
    summary=C.group(clips,("stage","model","name"))
    assert len(frames)==1200 and len(summary)==30
    for name,data in zip(("patches","frames","paths","summary"),(rows,frames,clips,summary)):
        V.table(s/(name+".csv"),data)
    B.write(s/"verified.json",dict(request=dict(pin=pin,gt=gt,code=sha(Path(__file__).resolve())),files={z.name:sha(z) for z in s.iterdir()}))
    print("CONTENT_SCORE",len(rows),len(frames),len(clips),len(summary),sha(s/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="aligned1");p.add_argument("--pin")
    a=p.parse_args();assert a.tag.isalnum() and __debug__
    cv2.setNumThreads(1);Z.torch.set_num_threads(1);d=ROOT/a.tag
    if a.pin:score(d,a.pin)
    else:seal(d)
