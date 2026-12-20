"""45D8. Two sealed RGB-only vetoes on the already selected, strictly local stereo bank."""
from . import r44_finiteadd as Y,r44_parallax as Z
from .r44_finiteadd import X,H,M,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A
PIN="c41afa7cbf0cbd5b681d1e90f2c515a65231e9580ef389aba0a93657136f3ebc"
MODES=("Wide","Depth","Joint")
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/"results/44F-depthveto"/t)
def meta(*files):
    return X.meta(__file__,Y.__file__,Z.__file__,M.__file__,H.__file__,*files)
def maps(n):
    store={}
    for phase,doc in zip(("fit","check"),M.pair(Z.TAG,Z.SIGN)[:2]):
        p,v=H.load(Z.TAG,n,phase,doc);store[phase]=[]
        for cam in H.IDS[phase]:
            a=rk.arr(p/f"camera{cam}.npz");assert a["Native"].shape==(504,672)
            store[phase].append(a)
    return store
def depth(p,j,w):
    recs={};q=[]
    for key in ("fit","check"):
        a=w[key][j];uv,z=H.P.project(p,a["k"],a["e"])
        val=H.footprint(uv,z,a["Native"],a["query"])
        q.append(val)
        for attr in ("valid","yes","residual","worst"):recs[key+attr]=val[attr]
    s,v=q
    recs["Depth"]=s["valid"]&v["valid"]&(s["yes"]|v["yes"])&(np.minimum(s["residual"],v["residual"])>=-10.)
    return recs
def sweep(a,ix,j,src):
    # The original ray is indexed by the unmodified integer donor pixel.
    P=a["x"][ix].astype("f8");ids=a["id"][ix]%1920000
    k,e,A0=src["fit"];l,f,B0=src["check"]
    srcuv,z=H.P.project(P,k[j],e[j]);pixel=np.column_stack((ids%1600,ids//1600))
    assert abs(srcuv-pixel).max()<.05 and z.min()>.1
    rot=f[j,:3,:3]@e[j,:3,:3].T;off=f[j,:3,3]-rot@e[j,:3,3]
    T=lambda v:torch.as_tensor(v,device="cuda",dtype=torch.float64)
    mat=T(l[j]@rot@np.linalg.inv(k[j]));shift=T(l[j]@off)
    base=T(np.indices((9,9)).reshape(2,-1).T-4);grid=T(pixel)[:,None]+torch.cat([base,2.*base])[None]
    rays=torch.cat([grid,torch.ones_like(grid[:,:,:1])],2)@mat.T
    initial,valid0=Z.patch(A0[j],grid[:,None]);assert valid0.all()
    assert abs(initial[:,0,0,40]-T(a["color"][ix])).max()<.001
    old=T(z)[:,None];depths=(torch.arange(300,1501,2,device=old.device,dtype=old.dtype)/1000.)[None]
    allz=torch.cat([old,depths.expand(len(z),-1)],1)
    chunks=[];valid=[]
    for chunk in allz.split(32,1):
        p=rays[:,None]*chunk[:,:,None,None]+shift
        assert p[...,2].min()>.01
        uv=p[...,:2]/p[...,2:]
        patch,m=Z.patch(B0[j],uv)
        val,_=Z.compare(initial,patch)
        chunks.append(val);valid.append(m)
    scores=torch.cat(chunks,1);good=torch.cat(valid,1)
    assert scores.shape==good.shape==(len(ix),602) and good[:,0].all() and torch.isfinite(scores).all()
    legal=good[:,1:]&((depths-old).abs()>=.005)
    minimum,pos=scores[:,1:].masked_fill(~legal,1.e4).min(1);nz=legal.sum(1);center=scores[:,0]
    gap=minimum-center
    return {key:sh.numpy(val) for key,val in dict(center=center,nearest=minimum,source=old[:,0],compete=depths[0,pos],
          valid=nz,gap=gap,Wide=(nz>=30)&(gap>=.05),difference=abs(center-T(a["cost"][ix]))).items()}
def build(a,ids,src,ds):
    data={x:a[x][ids] for x in ("id","donor","task","fresh","cost","slack")}
    data["ix"]=ids
    assert np.array_equal(ids,np.flatnonzero(a["chosen"]))
    for j in (0,1):
        rows=np.flatnonzero(data["donor"]==j)
        for i in range(0,len(rows),256):
            sub=rows[i:i+256];ix=ids[sub];y=sweep(a,ix,j,src)
            y.update(depth(a["x"][ix].astype("f8"),j,ds))
            for k,v in y.items():data.setdefault(k,np.empty(len(ids),v.dtype))[sub]=v
    if not len(ids):
        for k in ("Wide","Depth"):data[k]=np.zeros(0,bool)
        data["difference"]=np.zeros(0,"f8")
    data["Joint"]=data["Wide"]&data["Depth"]
    assert np.isfinite(data["difference"]).all()
    return data
def detail(n,k,a):
    stat=[]
    for j in range(24):
        u=a["task"]==j
        row=dict(scan=n,policy=k,task=j,original=int(u.sum()),peak=float(np.max(a["difference"][u],initial=0.)))
        for name in MODES:row[name]=int((u&a[name]).sum())
        def count(cond):return int((u&cond).sum())
        if len(a["id"]):
            row.update(closer=count((~a["Wide"])&(a["compete"]<a["source"]-.02)),
                far=count((~a["Wide"])&(a["compete"]>a["source"]+.02)),valid=count(a["valid"]>=30),
                shared=count(a["fityes"]&a["checkyes"]),one=count(a["fityes"]|a["checkyes"]),
                blocked=count(np.minimum(a["fitresidual"],a["checkresidual"])< -10.))
        stat.append(row)
    return stat
@torch.no_grad()
def freeze(t):
    bank=Y.pair("sides1",PIN,"Stereo");pins={};rows=[]
    for n in DEV:
        d=root(t)/f"scan{n}"
        src,cert=Z.sources(n);w=maps(n)
        req=dict(tag=t,scan=n,prior=PIN,depth=Z.SIGN,images=cert,states=list(MODES),sample=[300,1500,2],**meta())
        if not (d/"verified.json").exists():
            files=[];identity={};allrows=[];st=R.now();torch.cuda.reset_peak_memory_stats()
            for k in H.KEYS:
                a,ids,_,_=Y.read("sides1",k,n,"Stereo",bank);z=build(a,ids,src,w)
                f=d/(k+".npz");rk.pack(f,**z);identity[k]=L.digest(z);assert L.digest(rk.arr(f))==identity[k]
                files.append(f);allrows+=detail(n,k,z)
                print("D8_SWEEP",n,k,len(ids),*[int(z[m].sum()) for m in MODES],round(float(np.max(z["difference"],initial=0.)),6),flush=True)
            files.append(d/"tasks.csv");rec.table(files[-1],allrows)
            rec.seal(d,req,files,identity=identity,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
        rec.verify(d,req);pins[str(n)]=rec.sha(d/"verified.json");rows+=C.rows(d/"tasks.csv")
        del src,w;gc.collect();torch.cuda.empty_cache()
    d=root(t)/"sealed";rec.table(d/"tasks.csv",rows);assert len(rows)==288
    req=dict(tag=t,pins=pins,bank=PIN,depth=Z.SIGN,**meta())
    rec.seal(d,req,[d/"tasks.csv"]);rec.verify(d,req)
    print("D8_LOCK",rec.sha(d/"verified.json"),flush=True)
def bind(t,h):
    p=root(t)/"sealed";rec.match(p/"verified.json",h);r=rec.verify(p)["request"]
    assert r["tag"]==t and r["bank"]==PIN and r["depth"]==Z.SIGN
    for name,w in r["code"].items():rec.match(Path(__file__).parent/name,w)
    return r
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="extra1");a=p.parse_args()
    assert __debug__;R.setup();freeze(a.tag)
