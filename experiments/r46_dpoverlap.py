"""46P5. Exact same reference points in three immutable geometries. No fusion or per-point selection at inference."""
from . import r46_dpcompare as J, r46_dpgeo as E
from .r46_dpcompare import rec,D,I,home,SIX,Path,argparse,np,table,math
from .r46_dpgeo import geo,pack,cv2,torch,Zones,precise
from scipy.io import loadmat
import open3d as o
import tempfile,time,os,gc
BASE=rec.checked(rec.base(46)/"results/46P5-overlap")
H="e8f77cf17fd2ccdd1df2c0eaab66fee0629153fd21e50c5894b4ced7bb9b5c9e"
ARMS=("K5","DPPNative","DPPGrid")
GROUP={"0":[55,65,83],"1":[63,69,97]}
SPLIT=tuple(geo.ZONES)+("all",)
def original(n,report):
    root=home("paired1")
    p=root/"report";rec.match(p/"verified.json",report)
    a=rec.verify(p)["request"]
    assert a["lock"]==H and a["tag"]=="paired1" and a["labels"]["DPP"]=="DPS"
    pins=a["inputs"][str(n)]
    items=D.locked("paired1",H)[str(n)]
    _,_,d=I.original(n)
    models={}
    for arm in ARMS:
        if arm=="K5":
            entry=items[arm];mesh=rec.match(d/"surface.ply",entry["mesh"])
            r=I.K5/"build1/geo"/f"scan{n}"/"Native";lock=entry["source"]
        else:
            mesh,out=E.branch(n,arm,"paired1",H)
            r=out.parent;lock=H
        m,c,t,z,pin=J.geo(r,n,r.name,rec.sha(mesh),lock);assert pin==pins[arm]
        trace=rec.read(r/"output/dtueval-trace.json");compact=rec.read(r/"scratch-pack.json")
        assert compact["input"]==rec.sha(mesh) and compact["region"]==rec.sha(r/"region.json")
        assert compact["code"]==rec.sha(Path(pack.__file__))
        payload=rec.match(r/"scratch-pack.npz",compact["payload"])
        models[arm]=(mesh,r,trace,payload,compact,c,t,z)
    return models,{arm:pins[arm] for arm in ARMS}
def sampled(entry,tmp):
    mesh,r,tr,archive,comp,*_=entry
    assert rec.sha(Path(geo.ev.sf.__file__))==tr["adapter"]["sampler"]
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        f=rec.checked(Path(td)/"mesh-in-dtu-mm.ply")
        g=o.io.read_triangle_mesh(str(mesh))
        g.scale(1000.,center=(0.,0.,0.))
        assert o.io.write_triangle_mesh(str(f),g);del g
        rec.match(f,comp["sha"][f.name])
        g=o.io.read_triangle_mesh(str(f))
        samples=geo.ev.sf.sample(np.asarray(g.vertices),np.asarray(g.triangles))
        del g
    assert len(samples)==tr["raw_sample_count"]
    order=np.arange(len(samples),dtype="i8");np.random.default_rng(23).shuffle(order,axis=0)
    with np.load(archive,allow_pickle=False) as source:
        keep=np.unpackbits(source["bits"],count=len(order)).astype(bool)
    pts=samples[order[keep]]
    assert pack.fingerprint(pts)==tr["data_down"]
    return pts
def truth(n,proof):
    source=geo.formal.dataset(n)
    f=source/f"Points/stl/stl{n:03d}_total.ply"
    p=source/f"ObsMask/Plane{n}.mat";obs=source/f"ObsMask/ObsMask{n}_10.mat"
    for a in [p,obs,f]:rec.match(a,proof[a.name])
    cloud=o.io.read_point_cloud(str(f));stl=np.asarray(cloud.points)
    shape=loadmat(p)["P"]
    ok=((shape.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0)
    b=loadmat(obs)["BB"].astype(np.float32)
    return stl[ok],b
def distance(entry,tmp,gt,bb):
    mesh,r,tr,_,_,zones,_,_=entry
    samples=sampled(entry,tmp);inside=samples[(((samples>=bb[:1]-60)&(samples<bb[1:]+120)).sum(-1)==3)]
    del samples
    assert len(gt)==zones["all"]["s_n"] and np.isfinite(inside).all()
    engine=geo.formal.Engine("cuda",tmp)
    ds=engine.fit(inside).kneighbors(gt,n_neighbors=1,return_distance=True)[0]
    hist=rec.read(r/"s2d-bins.json")
    assert pack.fingerprint(ds)==hist["dist"] and hist["n"]==len(gt)
    if ds.ndim!=len(tr["dist_s2d"]["shape"]):ds=ds.ravel()
    assert pack.fingerprint(ds)==tr["dist_s2d"]
    dist=ds.ravel()
    assert np.isfinite(dist).all() and np.all(dist>=0.)
    return dist
def counts(k,a,b):
    m=len(k);assert k.shape==a.shape==b.shape==(m,) and k.dtype==a.dtype==b.dtype==bool
    pattern=4*k.astype("i4")+2*a.astype("i4")+b.astype("i4")
    hist=np.bincount(pattern,minlength=8)
    assert hist.sum()==m and hist[3]==((~k)&a&b).sum() and hist[4]==(k&~a&~b).sum()
    assert hist[0]==(~k&~a&~b).sum()
    return {f"b{i:03b}":int(v) for i,v in enumerate(hist)}
def check(zone,ds,r):
    assert len(ds)==r["s_n"] and (ds<20).sum()==r["s_kept"]
    for cut in (1,5):assert (ds<=cut).sum()==r["s_F"+str(cut)]
    for a,key in [(ds,"s_total"),(ds[ds<20],"s_sum20")]:
        assert math.isclose(float(a.sum()),r[key],rel_tol=2.e-12,abs_tol=1.e-6),(zone,key)
def bins(n,zone,v,cut):
    k,a,b=v;kt,at,bt=[u<=cut for u in v]
    t=counts(kt,at,bt)
    a0,b0,c0=[np.minimum(u,20.) for u in v]
    return dict(scan=n,zone=zone,mm=cut,n=len(k),**t,
          rescued=int(((k>=20)&at&bt).sum()),onlyK=int((kt&(a>=20)&(b>=20)).sum()),
          k20=float(a0.sum()),native20=float(b0.sum()),grid20=float(c0.sum()),
          best20=float(np.minimum(a0,np.minimum(b0,c0)).sum()),
          conservative20=float(np.minimum(a0,np.maximum(b0,c0)).sum()))
def test():
    a=np.arange(8)
    x=[(a&m)!=0 for m in [4,2,1]]
    assert all(z==1 for z in counts(*x).values())
    assert sum(counts(*[z[:0] for z in x]).values())==0
    q=bins(0,"all",[np.where(v,5.,20.) for v in x],5)
    assert q["rescued"]==q["onlyK"]==1 and q["best20"]==55. and q["conservative20"]==85.
    print("OVERLAP_TEST",8,rec.sha(Path(__file__)),flush=True)
def run(n,t,h):
    assert n in SIX and t.isalnum()
    d=rec.checked(BASE/t/f"scan{n}");models,pins=original(n,h)
    zones=Zones(n);gt,bb=truth(n,models["K5"][6]);label=zones.label(gt)%8
    assert len(gt)==len(label) and np.max(label)<len(geo.ZONES)
    req=dict(scan=n,tag=t,report=h,lock=H,receipts=pins,truth=pack.fingerprint(gt),
            areas=pack.fingerprint(label),arms=list(ARMS),source=zones.hashes,program=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        start=time.monotonic();rec.put(d/"request.json",req);dists={};trace=[]
        for key in ARMS:
            m=models[key]
            assert m[6]==models["K5"][6] and m[7]==zones.hashes
            tmp=rec.checked(d/key);tmp.mkdir(exist_ok=True)
            ds=distance(m,tmp,gt,bb)
            trace.append(dict(arm=key,mm=m[4]["sha"]["mesh-in-dtu-mm.ply"],points=len(ds),kept=int((ds<20.).sum()),
                fingerprint=pack.fingerprint(ds)))
            print("OVERLAP_DIST",n,key,len(ds),int((ds<=5).sum()),flush=True)
            dists[key]=ds
            gc.collect();torch.cuda.empty_cache()
        rows=[]
        for j,region in enumerate(SPLIT):
            idx=label==j if region!="all" else slice(None)
            obs=[dists[z][idx] for z in ARMS]
            for values,key in zip(obs,ARMS):check(region,values,models[key][5][region])
            for mm in [1,5]:rows.append(bins(n,region,obs,mm))
        for mm in [1,5]:
            a=[r for r in rows if r["mm"]==mm]
            for k in list(a[0])[3:]:
                assert math.isclose(sum(v[k] for v in a[:-1]),a[-1][k],rel_tol=1.e-10,abs_tol=1.e-6)
        rec.table(d/"matches.csv",rows);rec.put(d/"proof.json",trace)
        rec.seal(d,req,[d/k for k in ("request.json","proof.json","matches.csv")],seconds=time.monotonic()-start)
    rec.verify(d,req);print("OVERLAP_RUN",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("test","run"))
    p.add_argument("--tag",default="exact1");p.add_argument("--gpu",choices=GROUP);p.add_argument("--report")
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1);torch.set_num_threads(2)
    if a.mode=="test":test()
    else:
        assert a.gpu==os.environ["CUDA_VISIBLE_DEVICES"]
        precise()
        for n in GROUP[a.gpu]:run(n,a.tag,a.report);gc.collect();torch.cuda.empty_cache()
