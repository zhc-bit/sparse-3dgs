"""46U5. Probe the nearest observable surface in a different camera, along the original ray."""
from . import r46_signhit as H
from . import r46_checkhit as P,r46_heightcap as V
from .r46_checkhit import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
ROOT=rec.checked(rec.base(46)/"results/46U5-near/v1")
PIN="bcddc70c4397afc301680cb8addf8afb9868323fcb61544dd18faf15888b9972"
ARMS=("Direct","Reverse","Closer","Farther","Shuffle","Fair")
MODES=("Clip","Bound")
SEED=465105
PREV="649d548d88da3f72fbf5965dab65a58e0c7a51dd8dc6af55c2907a7213f4dc6d"
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,arms=list(ARMS),modes=list(MODES),seed=SEED,limit=1.,side=.15,cut=5.,old=PREV)
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(P.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**P.params())
    d=P.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    v,x,t,cam,role,_,dirs,*rest=P.read(n);rec.verify(d,v)
    req=dict(scan=n,mesh=v["mesh"],parent=h["pins"][str(n)],**params())
    return req,x,t,cam,role,dirs,d,rest[:3]
def closest(x,t,cam,role,dirs,data):
    z,k,e=data;ids=np.flatnonzero(role==4)
    best=np.full(len(x),np.inf);side=np.full(len(x),-1,"i1");step=np.zeros(len(x))
    log=[]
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
        log.append(dict(camera=j,sources=len(src),tests=len(idx),stable=int(stable.sum()),near=int((stable&(dist<=5.)).sum()),direct=int(use.sum())))
        del engine,c,tri
    idx=np.flatnonzero(side>=0)
    assert np.all(abs(step[idx])<=best[idx]+1.e-7) and len(idx)>0
    return idx,side[idx].astype("i8"),step[idx],best[idx],log
def predict(n):
    tic=time.monotonic();cfg,x,t,cam,role,dirs,p,data=read(n)
    d=path(n);rec.put(d/"request.json",cfg)
    idx,donor,step,distance,logs=closest(x,t,cam,role,dirs,data)
    rec.table(d/"proximity.csv",logs)
    h=rec.read(H.path(None,"lock")/"verified.json",PREV)["request"]
    s0=H.path(n);rec.match(s0/"verified.json",h["pins"][str(n)])
    v=rec.verify(s0);assert v["request"]["mesh"]==cfg["mesh"] and v["request"]["parent"]==cfg["parent"]
    with np.load(s0/"signs.npz",allow_pickle=False) as a:facing=np.isin(idx,a["idx"])
    assert len(np.unique(idx))==len(idx) and np.all(role[idx]==4) and np.all(cam[idx]!=donor)
    sel=np.zeros(len(x),bool);sel[idx]=True
    near=t[sel[t].any(1)]
    cap=np.ones(len(x))
    height=.15*V.heights(x,near)
    for j in range(3):np.minimum.at(cap,near[:,j],height)
    raw=np.clip(step,-1.,1.);mag=abs(raw)
    s=np.where(raw>=0.,1.,-1.);k=3*cam[idx].astype("i8")+donor
    prob=np.zeros(len(idx));shuffle=s.copy();rng=np.random.default_rng(SEED+n)
    for sub in np.unique(k):
        z=np.flatnonzero(k==sub);prob[z]=(s[z]>0).mean()
        shuffle[z]=rng.permutation(s[z])
    fair=rng.choice([-1.,1.],len(idx))
    signs=np.column_stack((s,-s,-np.ones_like(s),np.ones_like(s),shuffle,fair))
    sizes=np.column_stack((mag,np.minimum(mag,cap[idx])))
    moves=sizes[:,:,None]*signs[:,None,:]
    assert np.array_equal(moves[:,0,0],raw)
    record=[]
    for a,mode in enumerate(MODES):
        for j,arm in enumerate(ARMS):
            m=moves[:,a,j];delta=np.zeros_like(x);delta[idx]=dirs[idx]*m[:,None]
            r=V.audit(x,near,delta)
            if mode=="Bound":
                assert r["maxedge"]<=.30+1.e-8 and r["jac"]<=.60+1.e-8
                assert r["flip"]==r["zero"]==r["over60"]==0
            record.append(dict(scan=n,mode=mode,arm=arm,chosen=len(idx),moved=int((m!=0.).sum()),plus=int((m>0).sum()),
                size=abs(m).sum(),**r))
    rec.table(d/"shape.csv",record)
    with rec.produce(d/"signs.npz") as z:np.savez_compressed(z,idx=idx,prob=prob,moves=moves,facing=facing,pairs=k,distance=distance)
    rec.seal(d,cfg,[d/j for j in ("request.json","shape.csv","signs.npz","proximity.csv")],seconds=time.monotonic()-tic)
    rec.verify(d,cfg)
    print("U5_PRED",n,len(idx),record[0]["flip"],record[0]["over60"],record[6]["turn"],flush=True)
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
    with np.load(d/"signs.npz",allow_pickle=False) as a:
        idx=a["idx"];prob=a["prob"];moves=a["moves"];facing=a["facing"];pairs=a["pairs"];distance=a["distance"]
    req=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",req)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    vis=U.P.visible(obs,x);denom=int((vis&(role==4)).sum())
    m=vis[idx]
    sel=np.zeros(len(x),bool);sel[idx]=True
    touch=sel[t].any(1);cen=x[t].mean(1);inside=U.P.visible(obs,cen)
    rows=[];parts=[]
    def measure(before,after):
        gain=(after-before)
        return np.stack([gain,abs(gain),1.*(gain<0)]+[1.*((after<=th)&(before>th))-1.*((after>th)&(before<=th)) for th in (1.,5.)],1)
    for label,loc,total in [("vertex",x[idx[m]],int(vis.sum())),("face",cen[inside&touch],int(inside.sum()))]:
        old=tree.query(loc,workers=2)[0]
        for a,mode in enumerate(MODES):
            outcomes={}
            for j,arm in enumerate(ARMS):
                delta=np.zeros_like(x);delta[idx]=dirs[idx]*moves[:,a,j,None]
                offset=delta[idx[m]] if label=="vertex" else delta[t[inside&touch]].mean(1)
                new=tree.query(loc+offset,workers=2)[0]
                assert (abs(new-old)<=norm(offset)+1.e-7).all()
                outcomes[arm]=measure(old,new)
            if label=="vertex":
                w=prob[m,None];hi=outcomes["Farther"];lo=outcomes["Closer"]
                outcomes["PairMean"]=w*hi+(1.-w)*lo;outcomes["FairMean"]=.5*(hi+lo)
            for arm,q in outcomes.items():
                def result(k,mask):
                    raw,amount,wins,net1,net5=q[mask].sum(0)
                    return dict(scan=n,kind=label,mode=mode,arm=arm,part=k,whole=total,occluded=denom,n=int(mask.sum()),
                       raw=raw,change=amount,wins=wins,net1=net1,net5=net5)
                rows.append(result("All",np.ones(len(q),bool)))
                if label=="vertex":
                    group=[("Near",moves[m,0,0]<0),("Other",moves[m,0,0]>=0),("Replay",facing[m]),("New",~facing[m]),("Close",distance[m]<=1.),("Mid",(distance[m]>1.)&(distance[m]<=2.)),("Far",distance[m]>2.)]
                    for name,mask in group:parts.append(result(name,mask))
    rec.table(dest/"full.csv",rows);rec.table(dest/"parts.csv",parts)
    rec.seal(dest,req,[dest/q for q in ("request.json","full.csv","parts.csv")],seconds=time.monotonic()-tic)
    rec.verify(dest,req)
    print("U5_SCORE",n,[(r["mode"],r["raw"],r["net1"]) for r in rows if r["arm"]=="Direct"],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
