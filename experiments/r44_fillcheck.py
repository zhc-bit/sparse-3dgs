"""45F16 / 44G38. Paired replication at all E1 poses, retaining original controls and the independent lock."""
from . import r44_plainwarp as G8,r44_completion as V
from .r44_plainwarp import F,D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,KEYS,JACK,gradient,NAMES
VROOT=rec.base(45)/"results/45F16-pairs/fill1"
ROOT=rec.base(44)/"results/44G38-pairs"
F8="4a2506f6a691ccc54b2987c39a4f0513a6d2486d66e823f8b65f4274e7ad63e5"
ROUTE="ec6a35ce55ce3f115f32268aee6a0f5db221a4402085468373532f004c3e3466"
COMMIT="ae2089cd3fcc53d729bf430eec6857c6f7f46db7"
VIDEO="58143525c575b956b811c53ab509b4c535b6abf729814e408f3bdd8d9de670bb"
SEEDS=E.SEEDS
assert SEEDS==(452101,452107)
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)


def film(k,h):
    p=rec.checked(VROOT/k);v=rec.read(p/"verified.json",h)
    q=rec.read(p/"config.json",v["config"]);assert q==v["request"]
    assert q["key"]==k and q["commit"]==COMMIT and q["code"]["r45_fillpose.py"]==VIDEO
    assert q["tag"]=="vcpair1" and set(v["clips"])=={f"{idx}-{s}-Extend" for idx in V.TARGET[k] for s in SEEDS}
    assert q["random_seeds"]==list(SEEDS)
    past=rec.read(L.OLD/k/"verified.json",L.PINS[k]);u=past["request"]
    assert rec.read(L.OLD/k/"config.json",past["config"])==u
    assert u["commit"]==E.COMMIT and u["code"]["r45_mipvideo.py"]==E.VIDEO
    assert u["tag"]=="vcroute1" and u["steps"]==50
    assert all(q[f]==u[f] for f in ("steps","eta","fs","cfg","prompt","spacing","rescale","weight","torch","key"))
    assert all(q["code"][f]==g for f,g in u["code"].items())
    assert set(past["clips"])=={f"{part}-{s}-{m}" for part in ("near","wide") for s in SEEDS for m in E.ORD}
    return past,v
def clips(k,v,r,t,fresh):
    q=v["request"];ret=[];log=[]
    for s in E.SEEDS:
        stem=r["idx" if fresh else "part"]+"-"+str(s)+"-Extend";p=(VROOT if fresh else L.OLD)/k/stem;sig=v["clips"][stem]
        rec.match(p/"verified.json",sig);doc=rec.verify(p)
        assert set(doc["files"])=={"request.json","all.npy","target.npy","rng.json"}
        assert rec.read(p/"request.json")==dict(**q,pose=r,mode="Extend",length=20,seed=s,guide=B.sha(t))
        z=rec.read(p/"rng.json");assert len(z["prefix"])==len(z["extra"])==51 and len(z["latent"])==1
        target=np.load(p/"target.npy",allow_pickle=False);seq=np.load(p/"all.npy",mmap_mode="r",allow_pickle=False)
        assert seq.shape==(20,576,1024,3) and list(seq.shape)==doc["shape"] and seq.dtype==np.uint8
        assert doc["index"]==15 and doc["keep"]==16 and doc["drop"]==4 and B.sha(target)==doc["target"]
        assert np.array_equal(np.rint(target*255.).astype("u1"),seq[15])
        assert target.dtype==np.float32 and np.isfinite(target).all() and target.min()>=0 and target.max()<=1
        ret.append(target)
        log.append(dict(group=k,fresh=int(fresh),camera=r["idx"],seed=s,pin=sig,target=doc["target"],rng=doc["files"]["rng.json"],
              prefix=z["prefix"][0],tail=z["extra"][0],source=r["first"],seconds=doc["seconds"],peak=doc["peak"]))
    assert log[0]["prefix"]!=log[1]["prefix"] and log[0]["tail"]!=log[1]["tail"]
    h,w,l,b,a,c=[int(r[m]) for m in ("H","W","left","top","width","height")]
    def up(img):return cv2.resize(img[b:b+c,l:l+a],(w,h),interpolation=cv2.INTER_LINEAR)
    return (up(.5*(ret[0]+ret[1])),up(ret[0]),up(ret[1])),log

def data(k,h):
    sc=k[:-1];past,cur=film(k,h);s=F.prior(k)
    cache,sel,_=V.prepare(sc);other=V.V.prepare(sc)[1]
    assert not set(sel)&set(other) and len(sel)==len(other)==2
    seen={}
    for fresh,doc,inds in ((False,past,other),(True,cur,sel)):
        q=doc["request"];p=P.root(sc,q["tag"]);rec.match(p/"verified.json",q["pin"])
        cfg=rec.verify(p)["request"];tgt=V.TARGET[k] if fresh else V.V.TARGET[k]
        assert cfg==rec.read(p/"request.json") and cfg["targets"]==tgt and cfg["scene"]==sc
        assert cfg["inputs"]==N and cfg["canvas"]==V.CANVAS[k] and cfg["condition"]==X.PINS[k]
        if fresh:assert cfg["code"]["r44_completion.py"]==ROUTE and cfg["excluded"]==sorted(set(V.V.TARGET[k]))
        for name,sig in cfg["code"].items():rec.match(Path(__file__).parent/name,sig)
        index=H.U.table(p/"selected.csv");assert [int(v["index"]) for v in index]==inds
        for i,r in zip(inds,index):
            cam,hw=cache[3][i];idx=int(r["idx"]);part=cam["part"]
            assert idx==int(cam["idx"]) and part==r["part"]
            x,z,low=X.field(cache,i)
            assert int(r["pixels"])==int(z.sum()) and tuple(hw)==z.shape
            guide=P.load(p/f"guide{i}.npz");t=guide["rgb"]
            assert t.shape==(20,576,1024,3) and guide["grid"][15]==1. and guide["grid"][-1]==1.25
            assert all(B.sha(img)==r[key] for img,key in ((t,"full"),(t[:16],"prefix"),(t[0],"first"),(t[15],"target")))
            samples,a=clips(k,doc,r,t,fresh)
            assert all(u.shape==x.shape and u.dtype==np.float32 for u in samples)
            for b in a:
                rng=rec.read((VROOT if fresh else L.OLD)/k/((r["idx"] if fresh else part)+"-"+str(b["seed"])+"-Extend")/"rng.json",b["rng"])
                val={y:rng[y] for y in ("prefix","extra")}
                assert val==seen.setdefault(b["seed"],val)
                assert len(rng["tokens"])>=2 and rng["tokens"]==seen.setdefault((b["seed"],b["source"]),rng["tokens"])
            jack=F.base(k,i,x,z,low,idx,s)
            meta=dict(group=k,camera=idx,part=part,index=i,fresh=int(fresh))
            yield meta,x,z,low,a,G8.pairs(x,z,low,jack,samples,guide,r,{})
def config(tag,k,h):
    code=L.origin(tag,"fill1",k,h)["code"]
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (V.__file__,D4.__file__,L.__file__,J.__file__,F.__file__,G8.__file__,__file__)})
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f8=F8,e1=L.PINS[k],sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
        modes=list(NAMES),targets=V.V.TARGET[k]+V.TARGET[k],seed=list(SEEDS))
def valid(t,k,pin=None):
    p=dest(t,k,"pred")
    if pin:rec.match(p/"verified.json",pin)
    q=rec.verify(p)["request"];assert q==config(t,k,q["video"])==rec.read(p/"request.json")
    past,doc=film(k,q["video"])
    a=H.U.table(p/"predictions.csv");b=H.U.table(p/"clips.csv")
    assert len(a)==4*len(NAMES) and len(b)==8
    new=[x for x in b if x["fresh"]=="1"];assert len(new)==4
    assert abs(sum(float(x["seconds"]) for x in new)-doc["seconds"])<1.e-6
    assert max(int(x["peak"]) for x in new)==doc["peak"]
    assert all(x["group"]==k for x in a+b)
    for i,j in enumerate(q["targets"]):
        r=[x for x in a if int(x["camera"])==j];s=[x for x in b if int(x["camera"])==j]
        assert [x["method"] for x in r]==list(NAMES) and [int(x["seed"]) for x in s]==list(SEEDS)
        part=("near","wide")[i%2]
        assert all(x["part"]==part for x in r)
        assert all(int(x["fresh"])==int(i>=2) for x in r+s)
        for f in ("pixels","mask","keep","gate","protected","index","meanWeight","maskwarp","factor"):assert len({x[f] for x in r})==1
        assert [int(x["seed"]) for x in r[-3:]]==[0,*SEEDS]
        for x in s:assert (doc if i>=2 else past)["clips"][(str(j) if i>=2 else part)+"-"+x["seed"]+"-Extend"]==x["pin"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_,_ in it)
            print("F16_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F16_PRED",k,rec.sha(p/"verified.json"),flush=True)
def lock(t):
    p=dest(t,KEYS[0],"lock");pins={};cfg={}
    for k in KEYS:
        v,_,_=valid(t,k);pins[k]=rec.sha(dest(t,k,"pred")/"verified.json")
        cfg[k]=v
    for sc in ("bonsai","garden"):
        assert set(cfg[sc+"5"]["targets"])==set(cfg[sc+"3"]["targets"]) and len(set(cfg[sc+"5"]["targets"]+D4.TARGET[sc]))==10
    assert all(x["commit"]==v["commit"] and x["code"]==v["code"] for x in cfg.values())
    q=dict(tag=t,pins=pins,config=cfg);rec.put(p/"request.json",q)
    rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("F16_LOCK",rec.sha(p/"verified.json"),flush=True)
def frozen(t,k,h):
    p=dest(t,k,"lock");rec.match(p/"verified.json",h)
    q=rec.verify(p)["request"]
    assert set(q["pins"])==set(q["config"])==set(KEYS) and q["tag"]==t
    for key in KEYS:
        cfg,a,b=valid(t,key,q["pins"][key])
        assert q["config"][key]==cfg
        if k==key:rows,logs=a,b
    return q["config"][k],q["pins"][k],rows,logs
def score(t,k,h):
    cfg,s,rows,logs=frozen(t,k,h)
    _,_,test,cam,_,_,_=W.prior(k[:-1],"band2",X.PINS[k])
    p=dest(t,k,"score");req=dict(**cfg,lock=h,prediction=s,truth=rec.sha(test/"verified.json"))
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);result=[];checks=[]
        for info,x,z,low,a,it in data(k,cfg["video"]):
            checks.extend(a);c,hw=cam[info["index"]]
            assert c["part"]==info["part"] and int(c["idx"])==info["camera"] and tuple(hw)==z.shape
            y=B.imgread(test/c["name"]).astype("f8")/255.;measure=L.region(z,low,y);edge=gradient(z,low,y)
            for r,b,d,keep in it:
                row=dict(**info,**r)
                assert {f:str(q) for f,q in row.items()}==rows[len(result)]
                m=measure(b,None,d,False);m.pop("knownMAE")
                metric=edge(b)
                if row["method"]=="Jack":ref=metric["edge"]
                if row["method"] in NAMES[2:]:assert ref==metric["edge"]
                dot=power=0.
                if row["method"]=="Shrink":start=b.astype("f8");err0=m["zero"]
                if row["method"] in NAMES[3:]:
                    change=b.astype("f8")-start
                    power=float((change**2).sum()/3.);dot=float(((y[z]-start)*change).sum()/3.)
                    assert abs(err0-m["zero"]-2.*dot+power)<1.e-7
                err=((y[z]-b)**2).mean(-1)
                mapped=float(err[keep].sum());other=float(err[~keep].sum())
                assert abs(mapped+other-m["zero"])<1.e-6
                result.append(dict(**row,**m,**metric,videoDot=dot,videoNorm=power,mapSSE=mapped,outSSE=other))
            print("F16_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==4*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F16_SCORE",k,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("pred","lock","score"))
    p.add_argument("tag");p.add_argument("key",nargs="?",choices=KEYS);p.add_argument("--pin")
    a=p.parse_args();assert a.tag.isalnum() and __debug__
    cv2.setNumThreads(1)
    if a.action=="lock":lock(a.tag)
    else:
        assert int(a.key[-1])==N
        if a.action=="pred":pred(a.tag,a.key,a.pin)
        else:score(a.tag,a.key,a.pin)
