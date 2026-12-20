"""45D10. Cross-check fixed local and stereo proposals on the other baseline.
No truth, scanner, novel-camera data or diagnostic successes are used by this code."""
from . import r44_deepadd as D8,r44_parawrite as D6,r44_parallax as Z
from .r44_deepadd import H,M,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A
from .r44_spaceadd import X
from scipy.spatial import cKDTree
RECHECK="ebc4719db89846632f094dc38039aefa5e1ae3d81c05dfc33e2206f5ab21bc67"
WIDE="21f3cd623f2487d1a0d23988cee068167d855d8f97b637edebc6366a77a08b7e"
MODES=("Cross","Random","Switch")
DELTA=[0.,-.005,.005,-.01,.01,-.02,.02]
KEYS=("Long",)
def folder(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/"results/44F-crosspair"/t)
def signature():
    return R.meta(__file__,D6.__file__,D8.__file__,Z.__file__,H.__file__,V.__file__,W.__file__,A.__file__,J.__file__)
def collect(n):
    p,j,o,u=D6.read("vis1","Long",n,"Recheck",D6.pair("vis1",RECHECK))
    b,i,r,v=D8.read("extra1","Long",n,"Wide",D8.pair("extra1",WIDE))
    for k in ("source","parent"):assert o["request"][k]==r["request"][k]
    fields=("x","id","donor","task","kind","quat","scale","color","alpha","legal","strict")
    a={k:np.concatenate([p[k][j],b[k][i]]) for k in fields}
    assert np.array_equal(p["centres"],b["centres"])
    a["centres"]=p["centres"];a["visible"]=np.concatenate([p["visible"][:,j],b["visible"][:,i]],axis=1)
    a["bank"]=np.repeat([0,1],[len(j),len(i)]);a["rawindex"]=np.concatenate([j,i])
    assert a["legal"].all() and a["strict"].all() and a["visible"].any(0).all()
    assert np.array_equal(a["id"]//1920000,a["donor"])
    return a,dict(source=o["request"]["source"],parent=o["request"]["parent"],legacy=o["hash"],wide=r["hash"],check=u,side=v)
def cross(a,idx,j,bank):
    p=a["x"][idx].astype("f8");ids=a["id"][idx]%1920000;other=1-j
    k,e,im=bank["fit"];pixel=np.c_[ids%1600,ids//1600]
    uv,z=H.P.project(p,k[j],e[j]);assert abs(uv-pixel).max()<.05
    T=lambda x:torch.as_tensor(x,device=im.device,dtype=torch.float64)
    base=T(np.indices((9,9)).reshape(2,-1).T-4)
    grid=T(pixel)[:,None]+torch.cat([base,base*2.])[None]
    orig,valid=Z.patch(im[j],grid[:,None]);assert valid.all()
    assert abs(orig[:,0,0,40]-T(a["color"][idx])).max()<.001
    allz=T(z)[:,None]+T(DELTA)[None]
    data={}
    for s,stage in enumerate(("fit","check")):
        l,f,real=bank[stage];false=bank[("check","fit")[s]][2]
        rot=f[other,:3,:3]@np.linalg.inv(e[j,:3,:3])
        off=f[other,:3,3]-rot@e[j,:3,3]
        rays=torch.cat([grid,torch.ones_like(grid[:,:,:1])],2)@T(l[other]@rot@np.linalg.inv(k[j])).T
        points=rays[:,None]*allz[:,:,None,None]+T(l[other]@off)
        depth=points[...,2];q=points[...,:2]/depth.clamp_min(1.e-5)[...,None]
        test=depth.amin((1,2))>.01
        shift=(q[:,1:,40]-q[:,0:1,40]).norm(dim=-1)
        data[stage+"px"]=sh.numpy(shift[:,:2].mean(1))
        for name,image in (("true",real[other]),("swap",false[other])):
            rgb,inside=Z.patch(image,q);loss,std=Z.compare(orig,rgb)
            assert torch.isfinite(loss).all()
            cost=loss[:,0];gap=loss[:,1:].amin(1)-cost
            valid=test&inside.all(1)
            qualifies=valid&(std>=4./255.)&(cost<=1.5)&(gap>=.05)
            for key,x in [("valid",valid),("pass",qualifies),("gap",gap),("cost",cost),("texture",std)]:
                data[stage+name+key]=sh.numpy(x)
    return data
def select(a,e,mode,seed):
    assert mode in MODES
    n=len(a["id"]);base=np.arange(n)
    if mode=="Random":
        priority=np.random.default_rng(seed).random(n);usable=np.ones(n,bool)
    else:
        which="true" if mode=="Cross" else "swap"
        scores=[]
        for name in ("fit","check"):
            f=name+which
            scores.append(np.where(e[f+"pass"],e[f+"gap"]-e[f+"cost"],-1.e4))
        priority=np.maximum(*scores);usable=priority>-1.e3
    order=base[np.lexsort((base,-priority))];order=order[usable[order]]
    _,ii=np.unique(a["id"][order],return_index=True)
    picks=order[np.sort(ii)]
    cell=np.floor(a["x"][picks].astype("f8")/.001).astype("i8")
    _,ix=np.unique(cell,axis=0,return_index=True)
    picks=picks[np.sort(ix)]
    if mode=="Random":
        selected=[]
        # Match quotas by task and donor exactly, including geometric conflicts.
        occupied=set();seen=set()
        for i in range(24):
            for donor in [0,1]:
                u=(a["task"]==i)&(a["donor"]==donor)
                cnt=int(u[e["Cross"]].sum())
                if not cnt:continue
                candidates=order[u[order]]
                assert np.all(u[e["Cross"][u[e["Cross"]]]])
                allowed=e["Cross"][u[e["Cross"]]]
                for v in candidates:
                    label=int(a["id"][v]);voxel=tuple(np.floor(a["x"][v].astype("f8")/.001).astype("i8"))
                    if voxel in occupied or label in seen:continue
                    occupied.add(voxel);seen.add(label);selected.append(v);cnt-=1
                    if not cnt:break
                if cnt:
                    # Restoring the pre-certified set preserves exact matching without inventing support.
                    return e["Cross"].copy(),1
        return np.sort(np.asarray(selected,dtype="i8")),0
    legal=np.zeros(n,bool);legal[picks]=True
    final=J.pick(dict(a,legal=legal))
    return np.flatnonzero(final),0
def source(n):
    a,meta=collect(n);e={};src,sig=Z.sources(n)
    cap=W.f.CAP
    for j in (0,1):
        ids=np.flatnonzero(a["donor"]==j)
        for i in range(0,len(ids),384):
            sub=ids[i:i+384];part=cross(a,sub,j,src)
            for k,x in part.items():e.setdefault(k,np.empty(len(a["x"]),x.dtype))[sub]=x
    if not len(a["id"]):
        for k in ["fit","check"]:
            for label in ["true","swap"]:
                for key in ["pass","valid","gap","cost","texture"]:e[k+label+key]=np.zeros(0,bool if key in ("pass","valid") else "f8")
            e[k+"px"]=np.zeros(0)
    flags={}
    for m in MODES:
        e[m],flags[m]=select(a,e,m,451000+n)
        assert len(e[m])<=cap and np.all(np.diff(e[m])>0)
        assert len(np.unique(a["id"][e[m]]))==len(e[m])
        if m=="Random":
            for field in [a["task"]*2+a["donor"]]:
                assert np.array_equal(np.bincount(field[e[m]],minlength=48),np.bincount(field[e["Cross"]],minlength=48))
    pix,ct=np.unique(a["id"],return_counts=True);assert np.all(ct<=2)
    both=np.where(np.isin(a["id"],pix[ct>1]))[0]
    ids=both[np.argsort(a["id"][both])]
    dist=np.linalg.norm(a["x"][ids[::2]]-a["x"][ids[1::2]],axis=1)
    stats=dict(scan=n,count=len(a["id"]),R=int((a["bank"]==0).sum()),W=int((a["bank"]==1).sum()),same=len(dist),
       separate=int((dist>.003).sum()),projection=int((e["fittruevalid"]|e["checktruevalid"]).sum()),
       support=int((e["fittruepass"]|e["checktruepass"]).sum()),dual=int((e["fittruepass"]&e["checktruepass"]).sum()),
       swapped=int((e["fitswappass"]|e["checkswappass"]).sum()),**{k:len(e[k]) for k in MODES},fallback=flags["Random"],
       cap=cap,px=float(np.median(np.r_[e["fitpx"],e["checkpx"]])) if len(a["id"]) else 0.)
    return a,e,meta,stats,sig
def freeze(t):
    root=folder(t);pins={};rows=[]
    for n in DEV:
        d=root/f"scan{n}";a,e,meta,stats,photos=source(n)
        q=dict(tag=t,scan=n,source=meta,recheck=RECHECK,wide=WIDE,images=photos,delta=DELTA,**signature())
        rec.put(d/"request.json",q)
        rk.pack(d/"candidates.npz",**a);rk.pack(d/"checks.npz",**e)
        for f,x in [("candidates",a),("checks",e)]:assert L.digest(rk.arr(d/(f+".npz")))==L.digest(x)
        rec.seal(d,q,[d/k for k in ("request.json","candidates.npz","checks.npz")],actions=L.digest(a),evidence=L.digest(e),stats=stats)
        rec.verify(d,q);pins[str(n)]=rec.sha(d/"verified.json");rows.append(stats)
        print("CROSS_SRC",n,stats["count"],stats["projection"],stats["Cross"],stats["Switch"],stats["fallback"],flush=True)
        gc.collect();torch.cuda.empty_cache()
    p=root/"sealed";q=dict(tag=t,pins=pins,recheck=RECHECK,wide=WIDE,**signature())
    rec.table(p/"counts.csv",rows);rec.seal(p,q,[p/"counts.csv"]);rec.verify(p,q)
    print("D10_LOCK",rec.sha(p/"verified.json"),flush=True)
def read(t,k,n,m,h):
    assert m in MODES and k=="Long" and n in DEV
    p=folder(t)/"sealed";rec.match(p/"verified.json",h);w=rec.verify(p)["request"]
    assert w["tag"]==t and w["recheck"]==RECHECK and w["wide"]==WIDE
    for f,z in w["code"].items():rec.match(Path(__file__).parent/f,z)
    d=folder(t)/f"scan{n}";rec.match(d/"verified.json",w["pins"][str(n)])
    v=rec.verify(d);meta=v["request"]["source"]
    a=rk.arr(d/"candidates.npz");e=rk.arr(d/"checks.npz")
    assert L.digest(a)==v["actions"] and L.digest(e)==v["evidence"]
    assert np.array_equal(a["centres"],V.centres(n,k)[0])
    origin=dict(request=dict(source=meta["source"],parent=meta["parent"],tag=t),hash=v["actions"])
    return a,e[m],origin,dict(policy=k,method=m,bank=h,tag=t,balls=V.BALLS,ids=v["evidence"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="d10a")
    assert __debug__;a=p.parse_args();R.setup();freeze(a.tag)
