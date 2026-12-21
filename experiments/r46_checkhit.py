"""46U2. Audit the geometric rejection and a bounded upper limit on recoverable error for U1 hits."""
from . import r46_occludedhit as I
from .r46_occludedhit import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm,T,Q,dot,normalize,nearest
ROOT=rec.checked(rec.base(46)/"results/46U2-surfaces/v1")
PIN="1fcb8fdd5333564ce2853ee1e21a3d4a254f70433c6c3ef1d86ccc529d4e94c3"
ARMS=("Photo","PCA","Free","Direct","Ideal")
def params():
    return dict(code=rec.sha(Path(__file__)),prior=PIN,arms=list(ARMS),radius=5.,support=32,minpoints=12,tolerance=.3,original=I.params())
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    h=rec.read(I.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**I.params())
    d=I.path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    v,*data=I.read(n);rec.verify(d,v)
    req=dict(scan=n,mesh=v["mesh"],parent=h["pins"][str(n)],**params())
    return req,*data
def pca(y,tree,query,cut):
    dist,k=tree.query(query,k=32,workers=2)
    ok=dist<=cut;count=ok.sum(1);q=y[k]
    center=(q*ok[...,None]).sum(1)/np.maximum(count,1)[:,None]
    zero=(q-center[:,None,:])*ok[...,None]
    vals,b=np.linalg.eigh(zero.transpose(0,2,1)@zero/np.maximum(count,1)[:,None,None])
    sig=np.sqrt(vals.clip(min=0.));fit=(count>=12)&(sig[:,0]<=.3)&(sig[:,1]>=.3)
    return fit,b[:,:,0],center
def stack(x,t,cam,ids,normals,rays,z,k,e):
    m=len(ids);here=x[ids];dirs=rays[ids];which=cam[ids];facing=abs(dot(normals[ids],dirs))>=.2
    center=-np.einsum("ni,nij->nj",e[:,:3,3],e[:,:3,:3])*1000.
    count=np.zeros((m,4),"u1");allrows=[];meta=[]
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
        donor=abs(dot(normal,normalize(at-center[j])))>=.20
        for i in range(3):
            if i==j:continue
            h=which[a]==i
            meta.append(dict(reference=i,donor=j,tests=int((which[rows]==i).sum()),hit=int(h.sum()),
              face=int((h&(abs(den)>=.20)).sum()),exact=int((h&valid).sum()),direct=int((h&check).sum()),
              donorface=int((h&check&donor).sum()),ownface=int((h&check&donor&facing[a]).sum()),aligned=int((h&ok).sum())))
        b=np.flatnonzero(check)
        allrows.append(np.column_stack([a[b],np.full(len(b),j),exact[b],normal[b],donor[b],facing[a[b]],orientation[b],ok[b]]))
    table=np.concatenate(allrows);row=table[:,0].astype("i8");supplier=table[:,1].astype("i8")
    support=np.column_stack([table[:,6:10].astype(bool)])
    return row,supplier,table[:,2],table[:,3:6],support,count,meta,center
def subset(row,side,move,mask):
    a=np.flatnonzero(mask)
    if not len(a):return a
    b=a[np.lexsort((side[a],abs(move[a]),row[a]))]
    return b[np.r_[True,np.diff(row[b])!=0]]
def photo(i,j,pts,dirs,step,p,K,e,Y):
    active=np.zeros(len(i),bool)
    for u,v in Q.PAIRS:
        a=np.flatnonzero((i==u)&(j==v))
        if not len(a):continue
        t,c=I.costs(u,v,pts[a],dirs[a],step[a],p[a],K,e,Y)
        active[a]=t&(c[:,1]>=.8)&((c[:,1]-c[:,0])>=.1)
    return active
def predict(n):
    tic=time.monotonic()
    req,x,t,cam,role,v,d,z,k,e,K,Y=read(n);ids=np.flatnonzero(role==4)
    row,j,step,f,flags,count,logs,center=stack(x,t,cam,ids,v,d,z,k,e)
    idx=ids[row];i=cam[idx];pts=x[idx];dirs=d[idx];end=pts+step[:,None]*dirs
    own=np.zeros_like(f);opp=np.zeros_like(f);ok=np.zeros(len(f),bool);more=ok.copy()
    for a in range(3):
        cloud=x[cam==a];tree=cKDTree(cloud)
        sel=i==a;good,b,_=pca(cloud,tree,pts[sel],5.)
        ok[sel]=good;own[sel]=b
        sel=j==a;good,b,_=pca(cloud,tree,end[sel],5.)
        more[sel]=good;opp[sel]=b
    pupil=normalize(end-center[j])
    geo=ok&more&(abs(dot(own,dirs))>=.2)&(abs(dot(opp,dirs))>=.2)&(abs(dot(opp,pupil))>=.2)
    coplanar=abs(dot(own,opp))>=np.cos(np.deg2rad(30.))
    target=geo&coplanar
    a0=photo(i,j,pts,dirs,step,f,K,e,Y)
    a1=photo(i,j,pts,dirs,step,opp,K,e,Y)
    use=np.zeros((len(row),4),bool);columns=(flags[:,3],target,np.ones(len(row),bool),np.ones(len(row),bool))
    for h,u in enumerate(columns):
        selected=subset(row,j,step,u)
        if h<3:selected=selected[(a1 if h==1 else a0)[selected]]
        use[selected,h]=True
    with np.load(I.path(n)/"probe.npz",allow_pickle=False) as w:
        assert np.array_equal(w["flow"],count) and np.array_equal(w["ids"],ids)
        at=subset(row,j,step,flags[:,3])
        assert np.array_equal(w["rows"],row[at]) and np.array_equal(w["donor"],j[at]) and np.allclose(w["steps"],step[at],atol=1.e-6,rtol=0.)
        assert np.array_equal(w["take"],use[at,0])
    assert np.array_equal(np.sort(row[use[:,3]]),np.flatnonzero(count[:,2]>0))
    info=np.column_stack([flags,ok&more,geo,target,a0,a1])
    p=path(n);rec.put(p/"request.json",req)
    with rec.produce(p/"decisions.npz") as z:
        np.savez_compressed(z,ids=ids,row=row,side=j,step=step,info=info,use=use,flow=count)
    rec.table(p/"replay.csv",logs)
    rec.seal(p,req,[p/f for f in ("request.json","decisions.npz","replay.csv")],seconds=time.monotonic()-tic)
    rec.verify(p,req);print("U2_CHOICE",n,len(row),use.sum(0).tolist(),flush=True)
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
    cfg,x,t,cam,role,v,ray,_,_,_,_,_=read(n);rec.verify(d,cfg)
    with np.load(d/"decisions.npz",allow_pickle=False) as f:
        ids=f["ids"];row=f["row"];step=f["step"];info=f["info"];use=f["use"];count=f["flow"]
        assert np.array_equal(ids,np.flatnonzero(role==4)) and len(ids)==len(count)
    req=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n))
    rec.put(dest/"request.json",req)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    vis=U.P.visible(obs,x)[ids];idx=ids[row];visible=vis[row]
    old,ob=tree.query(x[ids],workers=2)
    start=x[idx];ending=start+ray[idx]*step[:,None]
    new,nb=tree.query(ending,workers=2)
    cap=tree.query(start+ray[idx]*np.clip(step,-1.,1.)[:,None],workers=2)[0]
    assert (abs(cap-old[row])<1.000001).all()
    a,na,ca=pca(pts,tree,pts[ob[row]],np.inf)
    b,nb,cb=pca(pts,tree,pts[nb],np.inf)
    both=(old[row]<=1.)&(new<=1.);separated=both&(abs(step)>5.)
    distinct=(a&b)&((abs(dot(na,nb))<np.cos(np.deg2rad(30.)))|((abs(dot(na,cb-ca))>1.)&(abs(dot(nb,ca-cb))>1.)))
    stats=[];cases=[]
    # Diagnostic union at the original vertex level with any qualifying donor.
    def seen(mask):
        v=np.zeros(len(ids),bool);v[row[mask]]=True
        return int((v&vis).sum())
    donor,own,aligned,orig,stable,orient,final,col0,col1=info.T
    assert np.array_equal(donor&own&aligned,orig)
    flags=[np.ones(len(row),bool),donor,donor&own,orig,stable,orient,final,col0,final&col1]
    keys=("direct","donorFacing","ownFacing","aligned","pcaFit","pcaFacing","pcaAligned","corr","pcaCorr")
    line=dict(scan=n,n=int(vis.sum()),cross=int(((count[:,1]>0)&vis).sum()))
    line.update({k:seen(m) for k,m in zip(keys,flags)})
    assert line["direct"]==int(((count[:,2]>0)&vis).sum()) and line["aligned"]==int(((count[:,3]>0)&vis).sum())
    for label,m in (("Direct",use[:,3]),("PCA",use[:,1]),("Free",use[:,2])):
        m=m&visible
        cases.append(dict(scan=n,arm=label,n=int(m.sum()),oldOnly=int((m&(old[row]<=1.)&(new>1.)).sum()),
          newOnly=int((m&(old[row]>1.)&(new<=1.)).sum()),both=int((m&both).sum()),apart=int((m&separated).sum()),
          fitted=int((m&separated&a&b).sum()),split=int((m&separated&distinct).sum()),
          gap=abs(step[m]).sum(),full=(new[m]-old[row[m]]).sum()))
    for h,arm in enumerate(ARMS):
        trial=old.copy()
        if arm=="Ideal":
            np.minimum.at(trial,row,cap);pick=trial<old
        else:
            m=use[:,h];assert len(np.unique(row[m]))==int(m.sum())
            pick=np.zeros(len(ids),bool);pick[row[m]]=True
            trial[row[m]]=cap[m]
        active=vis&pick
        stats.append(dict(scan=n,arm=arm,total=int(vis.sum()),used=int(active.sum()),old=old[active].sum(),proposal=trial[active].sum(),
             delta=(trial[vis]-old[vis]).sum(),win=int(((trial<old)&vis).sum()),
             net1=int(((trial<=1.)&vis).sum()-((old<=1.)&vis).sum()),net5=int(((trial<=5.)&vis).sum()-((old<=5.)&vis).sum())))
    assert all(r["delta"]>=stats[-1]["delta"]-1.e-7 for r in stats)
    rec.table(dest/"flow.csv",[line]);rec.table(dest/"layers.csv",cases);rec.table(dest/"pairs.csv",stats)
    rec.seal(dest,req,[dest/f for f in ("request.json","pairs.csv","flow.csv","layers.csv")],seconds=time.monotonic()-tic);rec.verify(dest,req)
    print("U2_SCORE",n,line["direct"],line["aligned"],line["pcaAligned"],stats[-1]["used"],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
