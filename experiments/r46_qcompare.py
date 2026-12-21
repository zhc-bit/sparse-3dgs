"""46Q2. Same GT point coincidences and bidirectional regional error for two sealed meshes."""
from . import r46_dpoverlap as A,r46_fifteen_eval as E,r42_index as F
from .r46_dpoverlap import rec,Path,argparse,np,math,geo,pack,cv2,torch,Zones,precise,o,time,os,gc,loadmat,GROUP,SPLIT
BASE=rec.checked(rec.base(46)/"results/46Q2-overlap/exact1")
LOCK="46de0c862010c48b75a5e7023f17ac98e6025688d814fe0d71365bb0ec4c9e49"
ARMS=("K5","DP")
def replay(n,name):
    d=E.GEO/f"scan{n}"/name;t=d/"output"
    p=rec.read(d/"proof.json");s=rec.read(d/"request.json",p["request"]);a=rec.read(d/"verified.json",p["verified"])["row"]
    z=rec.read(d/"visual-pack.json")
    assert z["proof"]==rec.sha(d/"proof.json") and all(z["original"][k]==p["out"][k] for k in z["original"])
    assert s["seal"]==LOCK and s["scan"]==a["scan"]==n and a["arm"]==name
    path=rec.match(d/"visual-pack.npz",z["payload"])
    tr=rec.read(t/"dtueval-trace.json",p["out"]["dtueval-trace.json"])
    assert tr["inputs"]["seed"]==23 and tr["inputs"]["mesh"]==a["mesh"]==s["mesh"]
    assert tr["inputs"]["truth"]=={Path(k).name:v for k,v in E.ground(n).items()}
    assert rec.sha(Path(geo.ev.sf.__file__))==tr["adapter"]["sampler"]
    if name=="K5":assert E.lock(LOCK)[str(n)]["mesh"]==s["mesh"]
    else:
        u=rec.read(d/"dp-world-m.json");r=rec.read(E.AUTH/f"receipt/scan{n}/evaluated.json")
        assert u["input_sha"]==r["world"]["sha"] and u["output_sha"]==s["mesh"] and u["max_error_mm"]<1.e-8
    mm=rec.match(t/"mesh-in-dtu-mm.ply",p["out"]["mesh-in-dtu-mm.ply"])
    info=dict(proof=z["proof"],compressed=rec.sha(d/"visual-pack.json"),trace=p["out"]["dtueval-trace.json"])
    return path,mm,tr,a,info
def sample(data):
    path,mm,tr,_,_=data
    g=o.io.read_triangle_mesh(str(mm))
    samples=geo.ev.sf.sample(np.asarray(g.vertices),np.asarray(g.triangles))
    del g
    assert len(samples)==tr["raw_sample_count"]
    ids=np.arange(len(samples),dtype="i8")
    np.random.default_rng(23).shuffle(ids)
    with np.load(path,allow_pickle=False) as f:
        vis=np.unpackbits(f["bits"],count=len(ids)).astype(bool)
    x=samples[ids[vis]]
    assert pack.fingerprint(x)==tr["data_down"]
    return x
class Recorder:
    def __init__(self,zone):self.model=zone;self.labels=[]
    def label(self,x):
        r=self.model.label(x);self.labels.append(r%8)
        return r
def bins(x):
    return dict(n=len(x),in20=int((x<20).sum()),h1=int((x<=1).sum()),h5=int((x<=5).sum()),
                loss=float(np.minimum(x,20).sum()),kept=float(x[x<20].sum()),full=float(x.sum()))
def sums(rows):
    for k,t in rows[-1].items():
        if isinstance(t,(int,float)) and k not in ("scan","cut"):
            assert math.isclose(t,sum(x[k] for x in rows[:-1]),rel_tol=1e-10,abs_tol=2.e-6),k
def directions(n,arm,data,tmp,model,gt,stl,obs,bb,labels):
    tmp.mkdir(exist_ok=True);a=sample(data)
    inside=a[(((a>=bb[:1]-60)&(a<bb[1:]+120)).sum(-1)==3)]
    del a
    cell=np.around((inside-bb[:1])/obs["Res"]).astype("i4")
    mask=obs["ObsMask"];valid=((cell>=0)&(cell<np.array(mask.shape)[None])).all(1)
    queries=inside[valid][mask[tuple(cell[valid].T)].astype(bool)]
    del cell,mask,valid
    tr=data[2];old=data[3];u=Recorder(model)
    engine=F.Indexed(u,tmp);rows=[]
    for k,src,target in [("d2s",stl,queries),("s2d",inside,gt)]:
        d=engine.fit(src).kneighbors(target,n_neighbors=1,return_distance=True)[0]
        if d.ndim!=len(tr["dist_"+k]["shape"]):d=d.ravel()
        assert pack.fingerprint(d)==tr["dist_"+k]
        z=d.ravel();label=u.labels[-1]
        assert np.all(np.isfinite(z)) and (z>=0.).all() and z.shape==label.shape
        if k=="s2d":assert np.array_equal(labels,label)
        group=[]
        for i,region in enumerate(SPLIT):
            x=z if region=="all" else z[label==i]
            group.append(dict(scan=n,arm=arm,direction=k,region=region,**bins(x)))
        sums(group);rows.extend(group);a=group[-1]
        assert a["n"]==old[k+"_n"] and abs(a["kept"]/a["in20"]-old[k+"_keep"])<1.e-8
        for b in [1,5]:assert abs(a["h"+str(b)]/a["n"]*100.-old[k+"_F"+str(b)])<1.e-8
        print("Q2_HASH",n,arm,k,len(z),flush=True)
    assert len(u.labels)==2
    return z,rows
def cross(a,b,c):
    x=a<=c;y=b<=c;both=x&y;none=~(x|y)
    v=dict(n=len(a),both=int(both.sum()),onlyK=int((x&~y).sum()),onlyDP=int((y&~x).sum()),neither=int(none.sum()),
        Kfar_DPgood=int(((a>=20)&y).sum()),DPfar_Kgood=int(((b>=20)&x).sum()),
        Knear_DPgood=int(((a>c)&(a<20)&y).sum()),DPnear_Kgood=int(((b>c)&(b<20)&x).sum()),
        best=float(np.minimum(np.minimum(a,b),20).sum()),K=float(np.minimum(a,20).sum()),DP=float(np.minimum(b,20).sum()))
    assert v["n"]==v["both"]+v["onlyK"]+v["onlyDP"]+v["neither"]
    assert v["Knear_DPgood"]+v["Kfar_DPgood"]==v["onlyDP"]
    assert v["DPnear_Kgood"]+v["DPfar_Kgood"]==v["onlyK"]
    return v
def run(n):
    model=Zones(n);d=rec.checked(BASE/f"scan{n}")
    files={k:replay(n,k) for k in ARMS}
    req=dict(scan=n,seal=LOCK,source={k:x[-1] for k,x in files.items()},zone=model.hashes,code=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);start=time.monotonic()
        s=E.dataset(n);o0=loadmat(s/f"ObsMask/ObsMask{n}_10.mat")
        stl=np.asarray(o.io.read_point_cloud(str(s/f"Points/stl/stl{n:03d}_total.ply")).points).copy()
        gt,bb=A.truth(n,files["K5"][2]["inputs"]["truth"])
        label=model.label(gt)%8
        assert label.max()<len(geo.ZONES)
        rows=[];dist={};paths=[]
        for arm in ARMS:
            dist[arm],r=directions(n,arm,files[arm],d/arm,model,gt,stl,o0,bb,label)
            rows+=r;paths.append(d/arm/"index-checked.json")
            gc.collect();torch.cuda.empty_cache()
        matches=[]
        for cut in (1,5):
            group=[]
            for i,region in enumerate(SPLIT):
                ix=label==i if region!="all" else slice(None)
                v=cross(dist["K5"][ix],dist["DP"][ix],cut)
                for arm,key in [("K5","onlyK"),("DP","onlyDP")]:
                    u,=[a for a in rows if a["region"]==region and a["arm"]==arm and a["direction"]=="s2d"]
                    assert u["n"]==v["n"] and u["h"+str(cut)]==v[key]+v["both"]
                group.append(dict(scan=n,cut=cut,region=region,**v))
            sums(group);matches+=group
        rec.table(d/"regions.csv",rows);rec.table(d/"matches.csv",matches)
        rec.seal(d,req,[d/f for f in ("request.json","regions.csv","matches.csv")]+paths,elapsed=time.monotonic()-start)
    rec.verify(d,req)
    print("Q2_DONE",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    gpu=os.environ["CUDA_VISIBLE_DEVICES"];assert __debug__ and gpu in GROUP and E.lock(LOCK)
    assert cross(np.array([1.,6.,0.,20.]),np.array([5.,6.,20.,3.]),5)["Kfar_DPgood"]==1
    cv2.setNumThreads(1);torch.set_num_threads(2);precise()
    for scan in GROUP[gpu]:run(scan);gc.collect();torch.cuda.empty_cache()
