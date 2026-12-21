"""46U6. Test mutual surface proximity, with separate audit of threshold churn among R46U5 vertices."""
from . import r46_nearhit as R
from .r46_nearhit import rec,A,S,E,U,P,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
ROOT=rec.checked(rec.base(46)/"results/46U6-mutual/v1")
PIN="439582435ab8569c4a727a00a6f9e6002eaa7c9e8beb25b8264a6c0e565aa53f"
ARMS=("All","Mutual","Short","Random","Nearest")
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,arms=list(ARMS),ratio=.5,add=.1,short=2.)
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(R.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**R.params())
    d=R.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    v,x,t,cam,role,dirs,_,data=R.read(n);rec.verify(d,v)
    req=dict(scan=n,mesh=v["mesh"],parent=h["pins"][str(n)],**params())
    return req,x,t,cam,role,dirs,d,data
def closest(x,t,cam,role,dirs,data):
    z,k,e=data;ids=np.flatnonzero(role==4)
    best=np.full(len(x),np.inf);side=np.full(len(x),-1,"i1");step=np.zeros(len(x))
    log=[];target=np.zeros_like(x)
    for j in range(3):
        src=ids[cam[ids]!=j];mark=P.T.survey(*P.T.project(x[src],k[j],e[j]),z[j])
        assert np.isin(mark,[2,4]).all()
        idx=src[mark==2];tri=t[cam[t[:,0]]==j]
        engine=o.t.geometry.RaycastingScene(nthreads=2)
        engine.add_triangles(o.core.Tensor(np.ascontiguousarray(x,"f4")),o.core.Tensor(np.ascontiguousarray(tri,"u4")))
        c=engine.compute_closest_points(o.core.Tensor(np.ascontiguousarray(x[idx],"f4")),nthreads=2)
        faces=c["primitive_ids"].numpy().astype("i8");uv=c["primitive_uvs"].numpy().astype(float)
        assert ((faces>=0)&(faces<len(tri))).all()
        p=x[tri[faces]]
        b=p[:,0]+(p[:,1]-p[:,0])*uv[:,:1]+(p[:,2]-p[:,0])*uv[:,1:]
        diff=norm(c["points"].numpy()-b)
        # Reject invalid results or a numerical mismatch larger than one micrometre.
        dist=norm(b-x[idx]);check=P.T.survey(*P.T.project(b,k[j],e[j]),z[j])==0
        stable=(diff<.001)&np.isfinite(dist)&(uv>=-1.e-5).all(1)&(uv.sum(1)<=1.+1.e-5)
        use=stable&(dist<=5.)&check
        rep=use&(dist<best[idx])
        best[idx[rep]]=dist[rep];side[idx[rep]]=j
        step[idx[rep]]=P.dot(b[rep]-x[idx[rep]],dirs[idx[rep]])
        target[idx[rep]]=b[rep]
        log.append(dict(camera=j,sources=len(src),tests=len(idx),stable=int(stable.sum()),near=int((stable&(dist<=5.)).sum()),direct=int(use.sum())))
        del engine,c,tri
    idx=np.flatnonzero(side>=0)
    assert np.all(abs(step[idx])<=best[idx]+1.e-7) and len(idx)>0
    return idx,side[idx].astype("i8"),step[idx],best[idx],target[idx]
def predict(n):
    tic=time.monotonic();cfg,x,t,cam,role,dirs,p,data=read(n)
    d=path(n);rec.put(d/"request.json",cfg)
    idx,donor,step,dist,target=closest(x,t,cam,role,dirs,data)
    pair=cam[idx].astype("i8")*3+donor
    with np.load(p/"signs.npz",allow_pickle=False) as h:
        assert np.array_equal(h["idx"],idx) and np.array_equal(h["pairs"],pair)
        assert np.array_equal(h["distance"],dist) and np.array_equal(h["moves"][:,0,0],np.clip(step,-1.,1.))
        move=h["moves"][:,1,0];replay=h["facing"]
    back=np.full(len(idx),np.inf)
    for j in range(3):
        sel=np.flatnonzero(cam[idx]==j);tri=t[cam[t[:,0]]==j]
        engine=o.t.geometry.RaycastingScene(nthreads=2)
        engine.add_triangles(o.core.Tensor(np.ascontiguousarray(x,"f4")),o.core.Tensor(np.ascontiguousarray(tri,"u4")))
        a=engine.compute_closest_points(o.core.Tensor(np.ascontiguousarray(target[sel],"f4")),nthreads=2)
        fa=a["primitive_ids"].numpy().astype("i8");uv=a["primitive_uvs"].numpy().astype(float);q=x[tri[fa]]
        b=q[:,0]+(q[:,1]-q[:,0])*uv[:,:1]+(q[:,2]-q[:,0])*uv[:,1:]
        assert (norm(a["points"].numpy()-b)<.001).all()
        assert (norm(b-target[sel])<=dist[sel]+.001).all()
        back[sel]=norm(x[idx[sel]]-b)
        del engine,q,a
    agree=back<=.5*(dist+.1);short=dist<=2.
    group=2*pair+replay.astype("i8")
    nearest=np.zeros(len(idx),bool);expected=np.zeros(len(idx))
    for code in np.unique(group):
        sel=np.flatnonzero(group==code);order=sel[np.lexsort((idx[sel],dist[sel]))]
        nearest[order[:agree[sel].sum()]]=True
    bucket=(group*3+np.searchsorted([1.,2.],dist))*2+(step>0.)
    for code in np.unique(bucket):
        sel=bucket==code;expected[sel]=agree[sel].mean()
    weights=np.column_stack((np.ones(len(idx)),agree,short,expected,nearest))
    assert np.isfinite(back).all() and (weights>=0.).all() and (weights<=1.).all()
    for m in (replay,~replay):
        assert max(abs(weights[m,j].sum()-agree[m].sum()) for j in (3,4))<1.e-6
    with rec.produce(d/"links.npz") as f:
        np.savez_compressed(f,idx=idx,weights=weights,move=move,target=target,dist=dist,back=back,replay=replay,pairs=pair)
    rec.seal(d,cfg,[d/"request.json",d/"links.npz"],seconds=time.monotonic()-tic)
    rec.verify(d,cfg);print("U6_PRED",n,len(idx),int(agree.sum()),flush=True)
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
    cfg,x,t,cam,role,dirs,_,_=read(n);rec.verify(d,cfg)
    with np.load(d/"links.npz",allow_pickle=False) as f:
        idx=f["idx"];weight=f["weights"];replay=f["replay"];dest3=f["target"];move=f["move"];gap=f["dist"];back=f["back"]
    req=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",req)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    vis=U.P.visible(obs,x);count=int((vis&(role==4)).sum());m=vis[idx]
    before=x[idx];motion=dirs[idx]*move[:,None]
    old,a=tree.query(before,workers=2);new,q=tree.query(before+motion,workers=2)
    other,b=tree.query(dest3,workers=2)
    assert (abs(new-old)<=abs(move)+1.e-8).all()
    va,na,ca=P.pca(pts,tree,pts[a],np.inf);vb,nb,cb=P.pca(pts,tree,pts[b],np.inf)
    fit=va&vb
    split=fit&((abs(P.dot(na,nb))<np.cos(np.deg2rad(30.)))|((abs(P.dot(na,cb-ca))>1.)&(abs(P.dot(nb,ca-cb))>1.)))
    source=pts[a]-before;den=norm(source)*norm(motion);defined=den>1.e-10
    angle=np.rad2deg(np.arccos((P.dot(source,motion)/np.maximum(den,1.e-10)).clip(-1.,1.)))
    sep=norm(pts[a]-pts[b])
    rows=[];audit=[]
    enter=(old>5.)&(new<=5.);leave=(old<=5.)&(new>5.)
    for name,sub in (("All",m),("Replay",m&replay),("New",m&~replay),("In",m&(move<0.)),("Out",m&(move>=0.))):
        for j,arm in enumerate(ARMS):
            w=weight[:,j]*sub
            def e(a):return float(w@a.astype("f8"))
            rows.append(dict(scan=n,part=name,arm=arm,eligible=count,n=int(sub.sum()),used=w.sum(),size=e(abs(move)),
                raw=e(new-old),wins=e(new<old),enter1=e((old>1.)&(new<=1.)),exit1=e((old<=1.)&(new>1.)),enter5=e(enter),exit5=e(leave)))
    for name,a0 in (("All",m),("Enter",m&enter),("Exit",m&leave),("New",m&~replay),("NewEnter",m&~replay&enter),("NewExit",m&~replay&leave)):
        good=a0&defined
        audit.append(dict(scan=n,part=name,n=int(a0.sum()),inside=int((a0&(move<0.)).sum()),under2=int((a0&(gap<=2.)).sum()),
            mutual=int(weight[a0,1].sum()),fit=int((a0&fit).sum()),split=int((a0&split).sum()),ok=int((a0&(other<=1.)).sum()),
            refstep=sep[a0].sum(),dist=gap[a0].sum(),returning=back[a0].sum(),angle=angle[good].sum(),measured=int(good.sum())))
    rec.table(dest/"full.csv",rows);rec.table(dest/"audit.csv",audit)
    rec.seal(dest,req,[dest/f for f in ("request.json","full.csv","audit.csv")],seconds=time.monotonic()-tic)
    rec.verify(dest,req);print("U6_SCORE",n,audit[1]["n"],audit[2]["n"],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
