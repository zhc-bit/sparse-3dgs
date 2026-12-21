"""46T1A. Source-only shared plane hypotheses and bounded fixed-ray probes by K5 visibility state."""
from . import r46_visibility as T
from .r46_visibility import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree
PIN="ae97608f1dae69416c089d74bdbb93bf63cdcf3aa27820de75d59c208e1f82ca"
ROOT=rec.checked(rec.base(46)/"results/46T1-plane/v1")
SEED=461021
GROUP=("Both","One","Conflict","Mixed","Occluded","Outside")
ARMS=("Forward","Backward","Scramble","Leave")
norm=lambda x:np.linalg.norm(x,axis=-1)
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,fit_width=2.,gate=6.,angle=25.,maximum=1.,seed=SEED,views=[22,25,28],arms=list(ARMS))
def path(n=None,k="pred"):
    assert k in ("pred","score","lock") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(T.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**T.config())
    src=T.path(n);rec.match(src/"verified.json",h["pins"][str(n)])
    config,p,bits,z,k,e,own,op=T.inputdata(n);rec.verify(src,config)
    request=dict(scan=n,mesh=config["geometry"],parent=h["pins"][str(n)],**params())
    g=o.io.read_triangle_mesh(str(p));g.scale(1000.,center=(0.,0.,0.))
    x=np.array(g.vertices);faces=np.array(g.triangles);del g
    blocks,ids,cams=S.build_indices(z,k,e)
    alt,tri=S.M.merge(blocks)
    assert np.array_equal(faces,tri) and np.max(abs(alt*1000.-x))<.001
    camera=np.repeat(np.arange(3,dtype="u1"),[len(j) for j in ids])
    y=T.label(x,camera,z.astype(float),k.astype(float),e.astype(float),own,op)
    a,b=y[:,1],y[:,2]
    has=lambda val:(a==val)|(b==val)
    role=np.select([(a==0)&(b==0),has(0),has(1),has(3),has(2)],[0,1,2,3,4],default=5).astype("u1")
    assert np.array_equal(role==5,(a==4)&(b==4))
    nrm=S.normals(x,faces)
    # Area weights for normals, equal weights for vertices in each source block.
    v=np.zeros_like(x)
    for j in range(3):np.add.at(v,faces[:,j],nrm)
    v/=np.maximum(norm(v)[:,None],1.e-14)
    origin=-np.einsum("ni,nij->nj",e[:,:3,3].astype(float),e[:,:3,:3].astype(float))*1000.
    dirs=x-origin[camera];dirs/=norm(dirs)[:,None]
    return request,x,camera,role,v,dirs
def unitplane(v):
    assert norm(v[:3])>1.e-12
    x=v/norm(v[:3]);return x if x[np.argmax(abs(x[:3]))]>0 else -x
def fit(x,camera,valid,seed):
    rng=np.random.default_rng(seed);train=[];test=[]
    for i in range(3):
        ids=np.flatnonzero((camera==i)&valid)
        if not len(ids):continue
        assert len(ids)>100
        select=rng.choice(ids,size=12000,replace=len(ids)<12000)
        train.append(x[select]);test.append(x[select[:2048]])
    assert len(train)>=2
    p=np.concatenate(train);q=np.concatenate(test)
    tri=p[rng.integers(0,len(p),size=(3072,3))]
    u=tri[:,1]-tri[:,0];v=tri[:,2]-tri[:,0];normal=np.cross(u,v);length=norm(normal)
    ok=(length>1000.)&(length>.15*norm(u)*norm(v))&(norm(u)>30.)&(norm(v)>30.)
    normal=normal[ok]/length[ok,None];offset=-(tri[ok,0]*normal).sum(1)
    assert len(normal)>10
    scores=[]
    for a in range(0,len(normal),96):
        r=q@normal[a:a+96].T+offset[a:a+96]
        scores.append(np.maximum(0.,1.-(r/2.)**2).sum(0))
    j=np.concatenate(scores).argmax();plane=np.r_[normal[j],offset[j]]
    for h in range(7):
        r=p@plane[:3]+plane[3];w=np.maximum(0.,1.-(r/2.)**2)**2
        assert w.sum()>20.
        mean=w@p/w.sum();dif=p-mean
        val,vec=np.linalg.eigh((dif.T*w)@dif/w.sum())
        plane=unitplane(np.r_[vec[:,0],-mean@vec[:,0]])
    return plane
def compare(a,b):
    return float(np.degrees(np.arccos(np.clip(abs(a[:3]@b[:3]),0.,1.))))
def depth(x,d,p):
    r=x@p[:3]+p[3];j=d@p[:3]
    shift=np.divide(-r,j,out=np.zeros_like(r),where=abs(j)>1.e-9)
    return np.clip(shift,-1.,1.),r,abs(j)
def estimate(n,x,camera,role,v,dirs):
    anchor=role<=1;seed=SEED+n*10
    bank={"Anchor":fit(x,camera,anchor,seed),"Self":fit(x,camera,~anchor,seed+1)}
    for i in range(3):bank["Leave"+str(i)]=fit(x,camera,anchor&(camera!=i),seed+2+i)
    p=bank["Anchor"];fwd,dist,cos=depth(x,dirs,p)
    choose=(abs(dist)<=6.)&(abs(v@p[:3])>=np.cos(np.deg2rad(25.)))&(cos>=.25)
    shift=np.zeros((len(x),4),np.float64);shift[:,0]=fwd;shift[:,1]=-fwd
    rng=np.random.default_rng(seed+5)
    for i in range(3):
        m=camera==i;q=bank["Leave"+str(i)]
        shift[m,3]=depth(x[m],dirs[m],q)[0]
        for code in range(6):
            sel=m&(role==code)&choose
            a=fwd[sel];shift[sel,2]=abs(a)*rng.permutation(np.where(a>=0.,1.,-1.))
    shift[~choose]=0.
    assert np.array_equal(abs(shift[:,0]),abs(shift[:,2])) and np.max(abs(shift))<=1.
    rows=[]
    for key,q in bank.items():
        r=abs(x@q[:3]+q[3]);hit=r<=2.
        for i in (-1,0,1,2):
            m=np.ones(len(x),bool) if i<0 else camera==i
            a=m&anchor;single=m&~anchor
            rows.append(dict(scan=n,fit=key,camera=i,n=int(m.sum()),anchor=int(a.sum()),other=int(single.sum()),
                in_support=int((hit&a).sum()),in_other=int((hit&single).sum()),angle=compare(p,q),
                gap=float(np.median(r[choose])) if choose.any() else -1.,nx=q[0],ny=q[1],nz=q[2],offset=q[3]))
    return bank,rows,dict(role=role,camera=camera,chosen=choose,distance=dist,shift=shift[choose])
def predict(n):
    tic=time.monotonic();d=path(n)
    req,x,camera,role,v,dirs=read(n)
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    bank,rows,info=estimate(n,x,camera,role,v,dirs)
    with rec.produce(d/"probe.npz") as f:np.savez_compressed(f,**info)
    with np.load(d/"probe.npz",allow_pickle=False) as h:assert all(np.array_equal(h[k],a) for k,a in info.items())
    rec.table(d/"planes.csv",rows)
    rec.seal(d,req,[d/j for j in ("request.json","planes.csv","probe.npz")],planes={k:a.tolist() for k,a in bank.items()},seconds=time.monotonic()-tic)
    rec.verify(d,req)
    print("T1_FROZEN",n,np.bincount(role[info["chosen"]],minlength=6).tolist(),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def score(n,pin):
    tic=time.monotonic();d=path(n,"score");p=path(n)
    book=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert book==dict(pins=book["pins"],**params())
    req,x,cam,role,v,dirs=read(n)
    rec.match(p/"verified.json",book["pins"][str(n)]);meta=rec.verify(p,req)
    r=dict(scan=n,pin=pin,prior=book["pins"][str(n)],code=params()["code"],truth=E.ground(n))
    if (d/"verified.json").exists():rec.verify(d,r);return
    rec.put(d/"request.json",r)
    with np.load(p/"probe.npz",allow_pickle=False) as f:
        assert np.array_equal(f["role"],role) and np.array_equal(f["camera"],cam)
        mask=f["chosen"];dist=f["distance"];shift=f["shift"]
    anchor=np.array(meta["planes"]["Anchor"])
    assert np.max(abs((x@anchor[:3]+anchor[3])-dist))<1.e-7
    loc=E.dataset(n);obs=U.loadmat(loc/f"ObsMask/ObsMask{n}_10.mat")
    visible=U.P.visible(obs,x)
    plane=unitplane(np.ravel(U.loadmat(loc/f"ObsMask/Plane{n}.mat")["P"]).astype(float))
    sp=x@plane[:3]+plane[3]
    truth=np.array(o.io.read_point_cloud(str(loc/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(truth)
    pred=x[visible];old,j=tree.query(pred,workers=2,eps=0.)
    near=truth[j];pt=np.abs(near@anchor[:3]+anchor[3]);pg=np.abs(near@plane[:3]+plane[3])
    state=role[visible];ok=mask[visible];gap=abs(dist[visible]);sel=visible[mask]
    assert np.array_equal(pred[ok],x[mask][sel])
    bins=[];groups=[];summary=[]
    for code,name in enumerate(GROUP):
        g=state==code
        def write(out,band,a):
            out.append(dict(scan=n,role=name,band=band,n=int(a.sum()),chosen=int(ok[a].sum()),cap=float(np.minimum(old[a],20.).sum()),
                raw=old[a].sum(),hit1=int((old[a]<=1.).sum()),hit5=int((old[a]<=5.).sum()),
                nearest2=int((pt[a]<=2.).sum()),separation=float(abs(sp[visible][a]).sum()),
                floor2=int((pg[a]<=2.).sum()),floor10=int((pg[a]<=10.).sum())))
        write(groups,"All",g);write(groups,"Chosen",g&ok)
        index=np.searchsorted([1.5,6.,10.],gap,side="left")
        for i in range(4):write(bins,str(i),g&(index==i))
    assert sum(t["n"] for t in bins)==len(old)
    sta=state[ok];base=old[ok];rays=dirs[visible][ok];probes=shift[sel]
    for k,arm in enumerate(ARMS):
        amount=probes[:,k]
        alt=tree.query(pred[ok]+rays*amount[:,None],workers=2,eps=0.)[0]
        delta=alt-base
        assert (abs(delta)<=abs(amount)+1.e-8).all()
        for i,name in enumerate(GROUP):
            m=sta==i
            summary.append(dict(scan=n,arm=arm,role=name,n=int(m.sum()),eligible=len(pred),
                 raw=delta[m].sum(),cap=float((np.minimum(alt[m],20.)-np.minimum(base[m],20.)).sum()),
                 before=base[m].sum(),move=abs(amount[m]).sum(),signed=amount[m].sum(),
                 better=int((delta[m]<0.).sum()),net1=int((alt[m]<=1.).sum()-(base[m]<=1.).sum()),
                 net5=int((alt[m]<=5.).sum()-(base[m]<=5.).sum())))
    files=[d/"request.json"]
    for name,part in [("probe",summary),("groups",groups),("bins",bins)]:
        dest=d/(name+".csv");rec.table(dest,part);files.append(dest)
    angle=compare(anchor,plane);ht=abs(sp[visible][ok])
    rec.seal(d,r,files,angle=angle,gap=float(np.median(ht)) if len(ht) else -1.,
             count=int(visible.sum()),used=int(ok.sum()),seconds=time.monotonic()-tic)
    rec.verify(d,r)
    print("T1_SCORE",n,int(ok.sum()),round(angle,3),*[round(u["raw"],3) for u in summary if u["role"]=="Outside"],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
