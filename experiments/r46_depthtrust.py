"""46U7. Are depth perturbations informative about which surface to trust? Three source images only."""
from . import r46_mutualhit as R,r41_triplet as K,r42_camera as cal,r39_input as front
from .r46_mutualhit import rec,A,S,E,U,P,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
from unittest.mock import patch
ROOT=rec.checked(rec.base(46)/"results/46U7-depth/v1")
PIN="6bb9fab16545ddc951e27510516c05ceb274d9af3c9a9ee9b1c95fe9c2ecc4d5"
ARMS=("Relative","Confidence","Receiver","Donor")
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,arms=list(ARMS),cuts=[1.,2.],seed=601,cap=15.9,
        source={a.__name__:rec.sha(Path(a.__file__)) for a in (K,cal,front,A,R)})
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

def probe(x,cam,k,e,cube):
    h,w=cube.shape[1:3];out=np.empty((len(x),cube.shape[-1]))
    for j in range(3):
        a=cam==j;uv,depth=P.T.project(x[a],k[j],e[j])
        assert (depth>10.).all() and np.isfinite(uv).all()
        u,v=np.clip(uv,[0.,0.],[w-1.,h-1.]).T
        left=np.minimum(u.astype(int),w-2);top=np.minimum(v.astype(int),h-2)
        px=(u-left)[:,None];py=(v-top)[:,None]
        out[a]=sum(cube[j,top+y,left+t]*fx*fy for y,fy in enumerate((1.-py,py)) for t,fx in enumerate((1.-px,px)))
    assert np.isfinite(out).all()
    return out
def split(score,bucket):
    weights=np.zeros_like(score)
    for c in np.unique(bucket):
        a=np.flatnonzero(bucket==c)
        for j in range(score.shape[1]):
            m=score[a,j];pivot=np.median(m)
            over=m>pivot;equal=m==pivot
            frac=(len(m)*.5-over.sum())/max(1,equal.sum())
            assert 0<=frac<=1
            weights[a,j]=over+equal*frac
        assert (abs(weights[a].sum(0)-len(a)*.5)<1.e-6).all()
    return weights
@torch.no_grad()
def predict(n,model,api):
    tic=time.monotonic();cfg,x,t,cam,role,dirs,p,data=read(n)
    z,k,e=data;del t,dirs;d=path(n)
    with np.load(p/"links.npz",allow_pickle=False) as f:
        idx=f["idx"];donor=f["target"];pair=f["pairs"];replay=f["replay"];move=f["move"];dist=f["dist"]
    assert np.array_equal(pair//3,cam[idx]) and (pair%3!=cam[idx]).all()
    req,z0,k0,e0,orig,photos=A.source(n)
    file=rec.match(A.L.OUT/f"fixed-{n}-c1/cold/products/triplet.json",req["triplet"])
    name,trip,doc=K.read_inputs(file)
    assert name==f"scan{n}" and doc["aperture"]=="rectified" and np.array_equal(orig,trip[0])
    assert np.array_equal(photos,trip[2]) and all(np.array_equal(a,b) for a,b in zip((z0,k0,e0),data))
    assert trip[3]==req["photos"]
    rows=[];K.reset39();torch.cuda.reset_peak_memory_stats()
    with K.kernel39("strict"),patch.object(front,"apply",cal.apply):
        w,basis=front.run_network39(model,api,trip,rows)
    assert len(rows)==8 and basis.shape==(3,3,504,672)
    assert abs(w["K"]-k).max()<.0006 and abs(w["E"]-e).max()<1.e-6
    cube=np.concatenate((basis.cpu().numpy().transpose(0,2,3,1).astype(float),w["conf"][...,None],w["z"][...,None]),axis=3)
    a=probe(x[idx],cam[idx],k,e,cube);b=probe(donor,pair%3,k,e,cube)
    sa=abs(a[:,:3]).mean(1);sb=abs(b[:,:3]).mean(1)
    q=np.stack([sa-sb,b[:,3]-a[:,3],sa,-sb],axis=1)
    bucket=(((pair*2+replay)*2+(move>0.))*3+np.searchsorted(params()["cuts"],dist))
    weights=split(q,bucket);assert np.isfinite(q).all()
    rec.put(d/"request.json",cfg);rec.table(d/"sensors.csv",rows)
    with rec.produce(d/"ranking.npz") as f:
        np.savez_compressed(f,idx=idx,a=a,b=b,score=q,weight=weights,bucket=bucket)
    rec.seal(d,cfg,[d/i for i in ("request.json","sensors.csv","ranking.npz")],seconds=time.monotonic()-tic,
        triplet=req["triplet"],peak=max(v["peak"] for v in rows),basis_shape=list(basis.shape))
    rec.verify(d,cfg);print("U7_PRED",n,len(idx),len(np.unique(bucket)),sa.mean(),sb.mean(),flush=True)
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
    cfg,x,t,cam,role,dirs,parent,_=read(n);rec.verify(d,cfg)
    with np.load(d/"ranking.npz",allow_pickle=False) as v:
        rank=v["weight"];orig=v["idx"];assert np.allclose(rank,split(v["score"],v["bucket"]))
    with np.load(parent/"links.npz",allow_pickle=False) as f:
        idx=f["idx"];assert np.array_equal(orig,idx);replay=f["replay"];dest3=f["target"];move=f["move"];gap=f["dist"];back=f["back"]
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
    separate=fit&((abs(P.dot(na,nb))<np.cos(np.deg2rad(30.)))|((abs(P.dot(na,cb-ca))>1.)&(abs(P.dot(nb,ca-cb))>1.)))
    orient=np.where(P.dot(na,dirs[idx])>0.,-1.,1.)
    aligned=np.where(P.dot(na,nb)<0.,-1.,1.)
    da=orient*P.dot(na,before-ca);db=orient*aligned*P.dot(nb,dest3-cb)
    tgood=fit&~separate
    rows=[];audit=[]
    for part,subset in (("All",m),("Replay",m&replay),("New",m&~replay)):
        flag=subset&tgood;a1=da[flag];b1=db[flag]
        audit.append(dict(scan=n,part=part,n=int(subset.sum()),fit=int((subset&fit).sum()),valid=int(flag.sum()),
            equal=int((a1*b1>0.).sum()),u=a1.sum(),v=b1.sum(),uu=a1@a1,vv=b1@b1,uv=a1@b1,
            same10=int(((a1*b1>0.)&(abs(a1)>.1)&(abs(b1)>.1)).sum()),valid10=int(((abs(a1)>.1)&(abs(b1)>.1)).sum())))
        for j,arm in enumerate(ARMS):
            for side,w0 in [("High",rank[:,j]),("Low",1.-rank[:,j])]:
                w=w0*subset
                def e(arr):return float(w@arr.astype(float))
                rows.append(dict(scan=n,part=part,arm=arm,side=side,n=int(subset.sum()),eligible=count,
                    used=w.sum(),size=e(abs(move)),better=e(other<old),delta=e(other-old),
                    raw=e(new-old),wins=e(new<old),old=e(old),new=e(new),other=e(other),
                    enter1=e((old>1.)&(new<=1.)),exit1=e((old<=1.)&(new>1.)),enter5=e((old>5.)&(new<=5.)),exit5=e((old<=5.)&(new>5.)),
                    both=e((other<old)&(new<old))))
    rec.table(dest/"full.csv",rows);rec.table(dest/"audit.csv",audit)
    rec.seal(dest,req,[dest/f for f in ("request.json","full.csv","audit.csv")],seconds=time.monotonic()-tic)
    rec.verify(dest,req);print("U7_SCORE",n,len(rows),audit[2]["valid"],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        if action=="pred":
            K.precise();K.reset39();model,api,_=K.setup()
        for n in A.GP[g]:
            if action=="pred":predict(n,model,api)
            else:score(n,sys.argv[3])
            gc.collect()
