"""46U1. Separate recoverable double surfaces from occlusion in the three RGB cameras. Observation-only decisions."""
from . import r46_planeconfirm as B,r46_planematch as Q,r46_visibility as T
from .r46_planeconfirm import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
ROOT=rec.checked(rec.base(46)/"results/46U1-hit/v1")
PIN="4a7433b607568cc55aa4f510baff7f6d24a252672401cac7d2bcf5069d10c2d4"
ARMS=("Photo","Reverse","Full","Texture","Geometry","Every","AllFull")
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,search=20.,cosine=.20,angle=30.,std=.012,corr=.8,gap=.1,
            levels=[1.,2.,5.,10.],limit=1.,grid=Q.PIX.tolist(),arms=list(ARMS),sampler=rec.sha(Path(Q.__file__)))
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(B.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**B.params())
    d=B.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,cam,role,normals,rays=B.read(n);rec.verify(d,cfg)
    req,z,k,e,K,X=A.source(n)
    z,k,e,K=[np.array(t,dtype=float) for t in (z,k,e,K)]
    Y=(np.stack(X).astype(float)/255.)@np.array([.299,.587,.114])
    assert Y.shape==(3,1200,1600) and Y.min()>=0. and Y.max()<=1.
    file=rec.match(E.OUT/f"fixed-{n}-c1/cold/products/surface.ply",cfg["mesh"])
    g=o.io.read_triangle_mesh(str(file));t=np.array(g.triangles);del g
    assert np.all(cam[t]==cam[t[:,0],None])
    doc=dict(scan=n,mesh=cfg["mesh"],parent=h["pins"][str(n)],triplet=req["triplet"],photos=req["photos"],**params())
    return doc,x,t,cam,role,normals,rays,z,k,e,K,Y
def dot(a,b):return np.einsum("...i,...i->...",a,b)
def normalize(x):return x/np.maximum(norm(x)[:,None],1.e-12)
def nearest(vertices,tri,pts,dirs):
    count=len(pts);row=np.full(count,-1,"i8");step=np.zeros(count)
    if not count:return row,step
    engine=o.t.geometry.RaycastingScene(nthreads=2)
    engine.add_triangles(o.core.Tensor(np.ascontiguousarray(vertices,"f4")),o.core.Tensor(np.ascontiguousarray(tri,"u4")))
    data=np.column_stack([pts-20.*dirs,dirs]).astype("f4")
    result=engine.list_intersections(o.core.Tensor(data),nthreads=2)
    a=result["ray_ids"].numpy().astype("i8");u=result["primitive_ids"].numpy().astype("i8");h=result["t_hit"].numpy().astype("f8")-20.
    slot=np.flatnonzero(np.isfinite(h)&(abs(h)<=20.))
    if len(slot):
        order=slot[np.lexsort((u[slot],abs(h[slot]),a[slot]))]
        best=order[np.r_[True,np.diff(a[order])!=0]]
        row[a[best]]=u[best];step[a[best]]=h[best]
    return row,step
def propose(x,t,cam,ids,normals,rays,z,k,e):
    m=len(ids);here=x[ids];dirs=rays[ids];which=cam[ids];facing=abs(dot(normals[ids],dirs))>=.2
    center=-np.einsum("ni,nij->nj",e[:,:3,3],e[:,:3,:3])*1000.
    count=np.zeros((m,4),"u1");best=np.full(m,np.inf);face=np.zeros((m,3));supplier=np.full(m,-1,"i1");records=[]
    for j in range(3):
        pool=np.flatnonzero(which!=j);lab=T.survey(*T.project(here[pool],k[j],e[j]),z[j])
        assert np.isin(lab,[2,4]).all()
        rows=pool[lab==2];count[rows,0]+=1
        tri=t[cam[t[:,0]]==j]
        idx,step=nearest(x,tri,here[rows],dirs[rows])
        hit=np.flatnonzero(idx>=0);a=rows[hit];count[a,1]+=1
        q=x[tri[idx[hit]]]
        normal=normalize(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]))
        den=dot(normal,dirs[a]);valid=abs(den)>=.20
        exact=np.divide(dot(normal,q[:,0]-here[a]),den,out=np.zeros(len(a)),where=valid)
        valid&=(abs(exact)<=20.)&(abs(exact-step[hit])<.01)
        at=here[a]+exact[:,None]*dirs[a]
        check=(T.survey(*T.project(at,k[j],e[j]),z[j])==0)&valid
        count[a[check],2]+=1
        orientation=abs(dot(normal,normals[ids[a]]))>=np.cos(np.deg2rad(30.))
        ok=check&orientation&facing[a]&(abs(dot(normal,normalize(at-center[j])))>=.20)
        count[a[ok],3]+=1
        pick=ok&(abs(exact)<abs(best[a]))
        target=a[pick];best[target]=exact[pick];face[target]=normal[pick];supplier[target]=j
        for i in range(3):
            if i==j:continue
            f=which[a]==i;records.append(dict(source=i,donor=j,occluded=int((which[rows]==i).sum()),cross=int(f.sum()),
                    visible=int((f&check).sum()),geometry=int((f&ok).sum()),steep=int((f&(~valid)).sum())))
    candidate=np.flatnonzero(supplier>=0)
    assert (count[:,0]>=1).all() and np.array_equal(supplier>=0,count[:,3]>0)
    assert np.isfinite(best[candidate]).all() and (abs(best[candidate])<=20.).all()
    return candidate,supplier[candidate],best[candidate],face[candidate],count,records
def costs(i,j,pts,direction,move,plane,K,e,Y):
    uv,_=T.project(pts,K[i],e[i]);xy=uv[:,None,:]+Q.PIX
    patch,inside=Q.sample(Y[i],xy[...,0],xy[...,1]);common,st=Q.unit(patch)
    rays=np.concatenate((xy,np.ones((*xy.shape[:2],1))),axis=-1)@np.linalg.inv(K[i]).T@e[i,:3,:3]
    origin=-e[i,:3,3]@e[i,:3,:3]*1000.
    denom=dot(rays,plane[:,None,:]);good=inside&(st>=.012)&(abs(denom)>.1).all(1)
    beam=rays@e[j,:3,:3].T@K[j].T
    bias=(origin@e[j,:3,:3].T+e[j,:3,3]*1000.)@K[j].T
    matches=[]
    for z in (pts,pts+direction*move[:,None]):
        t=dot(z-origin,plane)[:,None]/np.where(abs(denom)>.1,denom,1.)
        proj=t[...,None]*beam+bias
        a=proj[...,:2]/np.maximum(proj[...,2:],1.e-6)
        y,ok=Q.sample(Y[j],a[...,0],a[...,1]);other,std=Q.unit(y)
        good&=ok&(std>=.012)&(t>0.).all(1)&(proj[...,2]>1.e-6).all(1)
        matches.append((common*other).mean(1).clip(-1.,1.))
    return good,np.column_stack(matches)
def probability(group,pool,take):
    assert not (take&~pool).any()
    base=np.bincount(group[pool],minlength=90);chosen=np.bincount(group[take],minlength=90)
    weight=np.divide(chosen,base,out=np.zeros(len(base)),where=base>0)[group]*pool
    assert abs(weight.sum()-take.sum())<1.e-7
    return weight
def flags(src,donor,step,texture,c):
    group=((src.astype("i8")*3+donor)*2+(step>=0))*5+np.searchsorted(np.array([1.,2.,5.,10.]),abs(step),side="right")
    take=texture&(c[:,1]>=.8)&((c[:,1]-c[:,0])>=.1)
    return take,probability(group,texture,take),probability(group,np.ones(len(src),bool),take)
def predict(n):
    start=time.monotonic()
    doc,x,t,cam,role,v,d,z,k,e,K,Y=read(n);ids=np.flatnonzero(role==4)
    candidates,j,step,face,flow,records=propose(x,t,cam,ids,v,d,z,k,e)
    idx=ids[candidates];src=cam[idx]
    ok=np.zeros(len(idx),bool);c=np.zeros((len(idx),2))
    for i,h in Q.PAIRS:
        rows=np.flatnonzero((src==i)&(j==h))
        for u in range(0,len(rows),4096):
            a=rows[u:u+4096];b=idx[a]
            ok[a],c[a]=costs(i,h,x[b],d[b],step[a],face[a],K,e,Y)
    take,pt,pg=flags(src,j,step,ok,c)
    f=path(n);rec.put(f/"request.json",doc)
    with rec.produce(f/"probe.npz") as fp:
        np.savez_compressed(fp,ids=ids,rows=candidates,src=src,donor=j,steps=step,flow=flow,texture=ok,
            correlation=c,take=take,randTexture=pt,randGeometry=pg)
    rec.table(f/"counts.csv",records)
    rec.seal(f,doc,[f/k for k in ("request.json","probe.npz","counts.csv")],seconds=time.monotonic()-start)
    rec.verify(f,doc);print("U1_FREEZE",n,len(ids),len(idx),int(ok.sum()),int(take.sum()),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def score(n,pin):
    start=time.monotonic();dest=path(n,"score")
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**params())
    d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,role,v,ray,_,_,_,_,_=read(n);rec.verify(d,cfg)
    with np.load(d/"probe.npz",allow_pickle=False) as f:
        ids=f["ids"];pos=f["rows"];j=f["donor"];step=f["steps"];flow=f["flow"];ok=f["texture"];c=f["correlation"]
        assert np.array_equal(ids,np.flatnonzero(role==4)) and np.array_equal(pos,np.flatnonzero(flow[:,3]))
        idx=ids[pos];src=cam[idx];assert np.array_equal(src,f["src"]) and (src!=j).all()
        take,pt,pg=flags(src,j,step,ok,c)
        assert all(np.array_equal(f[k],a) for k,a in (("take",take),("randTexture",pt),("randGeometry",pg)))
    req=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",req)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    vis=U.P.visible(obs,x)[ids];scoreMask=vis[pos]
    def dist(y):return tree.query(y,workers=2)[0]
    prior=dist(x[ids]);old=prior[pos]
    small=np.clip(step,-1.,1.)
    def trial(move):
        y=dist(x[idx]+move[:,None]*ray[idx]);assert (abs(y-old)<=abs(move)+1.e-7).all()
        return y
    forward=trial(small);back=trial(-small);whole=trial(step)
    info=[];stats=[]
    for group,zone in (("Source",np.ones(len(ids),bool)),("Visible",vis)):
        a=zone[pos]
        info.append(dict(scan=n,group=group,n=int(zone.sum()),cross=int(((flow[:,1]>0)&zone).sum()),
            direct=int(((flow[:,2]>0)&zone).sum()),geom=int(a.sum()),texture=int((a&ok).sum()),selected=int((a&take).sum()),
            two=int(((flow[:,3]==2)&zone).sum()),length=float(abs(step[a&take]).sum()),gross=int((abs(step[a&take])>5.).sum())))
    def nudge(arr,w):return float(np.dot(arr.astype(float),w))
    for arm,z,w in (("Photo",forward,take),("Reverse",back,take),("Full",whole,take),
                    ("Texture",forward,pt),("Geometry",forward,pg),("Every",forward,np.ones(len(step))),("AllFull",whole,np.ones(len(step)))):
        for source in (-1,0,1,2):
            b=vis if source<0 else vis&(cam[ids]==source)
            weights=w*b[pos];measure=lambda x:nudge(x,weights)
            stats.append(dict(scan=n,arm=arm,source=source,total=int(b.sum()),chosen=float(weights.sum()),
                hit=int((w>0).sum()) if source<0 else int(((w>0)&(src==source)).sum()),
                baseline=prior[b].sum(),start=measure(old),end=measure(z),delta=measure(z-old),
                capped=measure(np.minimum(z,20.)-np.minimum(old,20.)),win=measure(z<old),
                enter1=measure((z<=1.)&(old>1.)),exit1=measure((z>1.)&(old<=1.)),
                enter5=measure((z<=5.)&(old>5.)),exit5=measure((z>5.)&(old<=5.))))
    rec.table(dest/"flow.csv",info);rec.table(dest/"pairs.csv",stats)
    rec.seal(dest,req,[dest/f for f in ("request.json","pairs.csv","flow.csv")],seconds=time.monotonic()-start);rec.verify(dest,req)
    print("U1_SCORE",n,int(vis.sum()),int(scoreMask.sum()),int((take&scoreMask).sum()),flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
