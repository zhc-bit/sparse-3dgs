"""46T2F. Post-hoc scan diagnostic only. No experiment or predictor may consume these results."""
from . import r46_rayplane as D,r46_tilegroup as J
from .r46_rayplane import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm,W
PIN="310874ae44a7ff1c43c0000be3978770904950f05468ad11ccb48e28b6f63204"
RISK="81b6666a76be5dc4a9a5d6f2d81487d18975300ef191c1282f13f53a74c98722"
ROOT=rec.checked(rec.base(46)/"results/46T2F-evalonly/v1")
ARMS=("Self","Refit","Tilt")
def measure(x,rays,p,tree,pts):
    near=[];mean=[];eig=[];normals=[];spans=[]
    for i in range(0,len(x),8192):
        dist,idx=tree.query(x[i:i+8192],workers=2)
        core=pts[idx]
        rad,ids=tree.query(core,k=32,workers=2)
        assert (rad[:,0]<1e-9).all()
        u=pts[ids];cen=u.mean(1);u-=cen[:,None,:]
        d,v=np.linalg.eigh(u.transpose(0,2,1)@u/32.)
        a=v[:,:,0];a[a@p[:3]<0.]*=-1.
        near.append(dist);mean.append(cen);eig.append(np.sqrt(d.clip(min=0.)));normals.append(a);spans.append(rad[:,-1])
    near=np.concatenate(near);cen=np.concatenate(mean);sig=np.concatenate(eig);a=np.concatenate(normals)
    span=np.concatenate(spans)
    facing=(a*rays).sum(1);local=((cen-x)*a).sum(1)
    oracle=np.divide(local,facing,out=np.zeros_like(local),where=abs(facing)>.01)
    checks=np.column_stack((near<=10.,sig[:,0]<=.3,sig[:,1]>=.3,a@p[:3]>=np.cos(np.deg2rad(25.)),abs(facing)>=.2))
    return near,cen,sig,a,span,oracle,checks
def run(n):
    tic=time.monotonic()
    h=rec.read(D.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**D.params()) and J.PIN==PIN
    old=rec.read(J.path(None,"lock")/"verified.json",RISK)["request"]
    assert old==dict(pins=old["pins"],**J.params())
    j=J.path(n);rec.match(j/"verified.json",old["pins"][str(n)]);rec.verify(j)
    d=D.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,rays,use,base=D.read(n);rec.verify(d,cfg)
    p=np.array(cfg["planes"]["Self"])
    anchor=W.G.path(n);rec.match(anchor/"verified.json",W.ANCHORS[str(n)]);rec.verify(anchor)
    ref=D.path(n,"score");score=rec.verify(ref)["request"];assert score["pin"]==PIN and score["pred"]==h["pins"][str(n)]
    with np.load(anchor/"anchors.npz") as f:train=np.unique(f["data"][:,1].astype("i8"))
    with np.load(d/"steps.npz") as f:
        assert np.array_equal(use,f["chosen"])
        steps=np.zeros((len(x),len(ARMS)))
        for k,arm in enumerate(ARMS):steps[use,k]=f["steps"][:,D.ARMS.index(arm)]
        opposed=f["opposed"]
    assert not use[train].any() and np.array_equal(steps[:,0],base)
    assert np.isfinite(steps).all() and (abs(steps)<=1.).all()
    req=dict(scan=n,prior=PIN,pre=RISK,step=h["pins"][str(n)],train=W.ANCHORS[str(n)],code=rec.sha(Path(__file__)),truth=E.ground(n),kind="POST_HOC_ONLY")
    assert req["truth"]==score["truth"]
    dest=rec.checked(ROOT/f"scan{n}");rec.put(dest/"request.json",req)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    ids=np.r_[train,np.flatnonzero(use)];tag=use[ids]
    assert len(ids)==len(set(ids)) and np.array_equal(tag,np.arange(len(ids))>=len(train))
    u=x[ids];v=rays[ids];view=cam[ids]
    vis=U.P.visible(obs,x)[ids]
    near,mid,sigma,a,span,oracle,checks=measure(u,v,p,tree,pts)
    fine=checks.all(1)
    assert np.isfinite(oracle).all() and (norm(a)>0.9999).all()
    sets=[("Train",~tag),("Out",tag),("Oppose",tag&opposed[ids]),("Other",tag&~opposed[ids])]
    regions=[];items=[];sections=[]
    for name,y in sets:
        for i in (-1,0,1,2):
            sel=y&((view==i) if i>=0 else True)
            for code,filter1 in (("All",sel),("Visible",sel&vis),("OutsideMask",sel&~vis)):
                if not filter1.any():continue
                m=filter1&fine
                stat=dict(scan=n,part=name,source=i,domain=code,total=int(filter1.sum()),ok=int(m.sum()),
                   near=float(near[filter1].sum()),radius=float(span[filter1].sum()),raw=float(abs(oracle[m]).sum()))
                for k in range(5):stat["through"+str(k)]=int((filter1&checks[:,:k+1].all(1)).sum())
                regions.append(stat)
                sections.append((name,i,code,filter1,m))
    for k,arm in enumerate(ARMS):
        f=np.array(cfg["planes"][arm]);assert abs(norm(f[:3])-1.)<1e-9
        if p[:3]@f[:3]<0.:f=-f
        sign=mid@f[:3]+f[3];angle=np.degrees(np.arccos((a@f[:3]).clip(-1.,1.)))
        denom=v@f[:3]
        assert (abs(denom)>.1).all()
        delta=-(u@f[:3]+f[3])/denom
        step=steps[ids,k];final=u+step[:,None]*v
        dst=tree.query(final,workers=2)[0]
        assert (abs(dst-near)<=abs(step)+1.e-8).all()
        for name,i,code,all1,m in sections:
            def total(x):return float(x[m].sum())
            raw=abs(delta-oracle);shift=abs(step-oracle)
            r=dict(scan=n,part=name,source=i,domain=code,arm=arm,total=int(all1.sum()),ok=int(m.sum()),
               assign=float((dst[all1]-near[all1]).sum()),error=total(abs(sign)),bias=total(sign),angle=total(angle),
               wide1=int((m&(abs(sign)>1.)).sum()),wide5=int((m&(abs(sign)>5.)).sum()),step=total(abs(step)),
               ray=total(raw),local=total(shift),base=total(abs(oracle)),correct=int((m&(delta*oracle>0.)).sum()),
               moved=int((m&(step!=0.)).sum()),change=total(dst-near),strong=int((m&(shift<abs(oracle))).sum()),
               median=float(np.median(abs(sign[m]))) if m.any() else -1.)
            items.append(r)
    rec.table(dest/"domains.csv",regions);rec.table(dest/"positions.csv",items)
    rec.seal(dest,req,[dest/f for f in ("request.json","domains.csv","positions.csv")],timing=time.monotonic()-tic)
    rec.verify(dest,req)
    print("T2F_FINISH",n,len(train),int(tag.sum()),int((fine&vis&tag).sum()),flush=True)
if __name__=="__main__":
    cv2.setNumThreads(1);torch.set_num_threads(1);assert __debug__ and sys.argv[1] in A.GP
    for scan in A.GP[sys.argv[1]]:run(scan);gc.collect()
