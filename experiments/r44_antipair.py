"""45F12 / 44G34. Sign-paired draws and all crossed pairs; re-evaluate non-video controls; no test photos before lock."""
from . import r44_plainwarp as G8,r44_singlecheck as Ten
from .r44_plainwarp import F,D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,ROUTE,KEYS,JACK,gradient
VROOT=rec.base(45)/"results/45F12-anti/neg1"
ROOT=rec.base(44)/"results/44G34-anti"
F10_LOCK="b79e0cb02c5dd6959fba7cbc4fd358dfec6a3a0c4a87e983686ffe81b1605bd3"
F8="4a2506f6a691ccc54b2987c39a4f0513a6d2486d66e823f8b65f4274e7ad63e5"
CODE="dfae6bdf97f9aa0e8d63eb9345e2babfc7e29e3a50b8663d60af14f66bf48293"
COMMIT="675ca4d58fd0cf15510f747335c24a87933c5a90"
SEEDS=(453019,)
NAMES=("Low","Jack","Shrink","First","Select","A","B","C","D","AB","AC","AD","BC","BD","CD","ABCD")
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)
def old(k):
    v=rec.read(G8.dest("warp3",k,"lock")/"verified.json",F8)["request"]
    p=G8.dest("warp3",k,"pred")
    rec.match(p/"verified.json",v["pins"][k]);rec.verify(p,v["config"][k])
    return p,v["config"][k]
def film(k,h):
    p=rec.checked(VROOT/k);v=rec.read(p/"verified.json",h)
    q=rec.read(p/"config.json",v["config"]);assert q==v["request"]
    assert q["key"]==k and q["commit"]==COMMIT and q["code"]["r45_antipose.py"]==CODE and q["random_seeds"]==list(SEEDS)
    assert q["tag"]=="vcnew2" and set(v["clips"])=={f"{idx}-{s}-Extend" for idx in D4.TARGET[k[:-1]] for s in SEEDS}
    prior=F.film(k,old(k)[1]["video"])["request"]
    book=rec.read(Ten.dest("one1",k,"lock")/"verified.json",F10_LOCK)["request"]
    dp=Ten.dest("one1",k,"pred");rec.match(dp/"verified.json",book["pins"][k])
    old10=book["config"][k];rec.verify(dp,old10)
    assert old10["commit"]=="1ea24d6433d432ea4c0450765c76685ba2e9724c" and old10["code"]["r44_singlecheck.py"]==rec.sha(Path(Ten.__file__))
    assert q["master"]==old10["video"]
    assert q["code"]["r45_antivideo.py"]=="e65e99bcb0ea3d7babf96b4b2b192a1f5e7c793511a0468de8b9fe9d5657cae8"
    assert q["noise_sign"]==-1 and q["steps"]==prior["steps"]==50
    assert all(q[f]==prior[f] for f in ("eta","fs","cfg","prompt","spacing","rescale","weight","torch","tag","pin","key"))
    assert all(q["code"][f]==g for f,g in prior["code"].items() if f!="r45_newpose.py")
    return v
def clips(k,v,r,t):
    q=v["request"];ret=[];log=[]
    for s in SEEDS:
        stem=r["idx"]+"-"+str(s)+"-Extend";p=VROOT/k/stem;sig=v["clips"][stem]
        rec.match(p/"verified.json",sig);doc=rec.verify(p)
        assert set(doc["files"])=={"request.json","all.npy","target.npy","rng.json"}
        assert rec.read(p/"request.json")==dict(**q,pose=r,mode="Extend",length=20,seed=s,guide=B.sha(t))
        z=rec.read(p/"rng.json");assert len(z["prefix"])==len(z["extra"])==51 and len(z["latent"])==1
        o=Ten.VROOT/k
        digest=rec.read(o/"verified.json",q["master"])["clips"][stem]
        a=rec.read(o/stem/"verified.json",digest)
        stage=rec.read(o/stem/"rng.json",a["files"]["rng.json"])
        assert all(z[f]==stage[f] for f in ("condition","tokens","latent"))
        assert z["base"]==stage["prefix"] and z["tail"]==stage["extra"]
        for f in ("prefix","extra"):assert all(x!=y for x,y in zip(z[f],stage[f]))
        target=np.load(p/"target.npy",allow_pickle=False);seq=np.load(p/"all.npy",mmap_mode="r",allow_pickle=False)
        assert seq.shape==(20,576,1024,3) and list(seq.shape)==doc["shape"] and seq.dtype==np.uint8
        assert doc["index"]==15 and doc["keep"]==16 and doc["drop"]==4 and B.sha(target)==doc["target"]
        assert np.array_equal(np.rint(target*255.).astype("u1"),seq[15])
        assert target.dtype==np.float32 and np.isfinite(target).all() and target.min()>=0 and target.max()<=1
        ret.append(target)
        log.append(dict(group=k,camera=r["idx"],seed=s,pin=sig,target=doc["target"],rng=doc["files"]["rng.json"],
              prefix=z["prefix"][0],tail=z["extra"][0],source=r["first"],seconds=doc["seconds"],peak=doc["peak"]))
    assert len(log)==len(ret)==1
    h,w,l,b,a,c=[int(r[m]) for m in ("H","W","left","top","width","height")]
    def up(img):return cv2.resize(img[b:b+c,l:l+a],(w,h),interpolation=cv2.INTER_LINEAR)
    v8=F.film(k,old(k)[1]["video"])
    v10=Ten.film(k,q["master"])
    _,ab=F.clips(k,v8,r,t);_,orig=Ten.clips(k,v10,r,t)
    assert list(E.SEEDS)==[452101,452107] and len(ab)==2 and len(orig)==1
    def get(root,entry):
        loc=root/k/(r["idx"]+"-"+str(entry["seed"])+"-Extend")
        a=np.load(loc/"target.npy",allow_pickle=False);assert B.sha(a)==entry["target"]
        return a
    bank=dict(A=get(F.VROOT,ab[0]),B=get(F.VROOT,ab[1]),C=get(Ten.VROOT,orig[0]),D=ret[0])
    assert np.array_equal(bank["D"],ret[0]) and len({B.sha(x) for x in bank.values()})==4
    def items():
        for group in NAMES[5:]:
            if len(group)==1:a=bank[group]
            elif len(group)==2:a=.5*(bank[group[0]]+bank[group[1]])
            else:a=.25*((bank["A"]+bank["B"])+(bank["C"]+bank["D"]))
            yield group,up(a)
    return items(),log
def readouts(x,z,low,jack,sample,guide,r,ref):
    first,image,selected,mapped_ok,info=G8.warp(guide,r,z,low)
    target=int(r["idx"])
    dist=np.rint(J.distance_transform_edt(z)[z]**2).astype("i8")
    assert dist.min()==1
    g=np.minimum((np.sqrt(dist.astype("f8"))[:,None]-1.)/32.,1.)
    edge=dist==1
    assert np.array_equal(edge,g[:,0]==0.) and edge.any() and g.sum()>0.
    def smooth(a):return cv2.GaussianBlur(a,(65,65),8.,borderType=cv2.BORDER_CONSTANT)
    temp=np.zeros_like(x,dtype="f8");denom=smooth(z.astype("f8"))[z,None]
    assert np.isfinite(denom).all() and (denom>0).all()
    def transform(b):
        c=b[z].astype("f8");temp[z]=c-c.mean(0)
        return g*(smooth(temp)[z]/denom)
    lowpart=-transform(low)
    img=x.copy();mask=B.sha(z);keep=B.sha(low[~z]);gate=B.sha(g)
    def variant(method,kind,seed,donor,change,den,scale,base=None):
        video=change*scale;power=float((video**2).sum()/3.)
        if base is None:
            assert not video[edge].any()
            b=np.ascontiguousarray(np.clip(jack+.10*(lowpart+video),0.,1.),dtype="f4")
        else:b=base
        if kind!="Low":assert np.array_equal(b[edge],jack[edge])
        img[z]=b
        assert np.isfinite(b).all() and b.dtype==np.float32 and (b>=0.).all() and (b<=1.).all()
        assert np.array_equal(img[~z],low[~z])
        item=dict(**info,method=method,kind=kind,seed=seed,donor=donor,scale=scale,power=power,goal=den,
            pixels=len(b),protected=int(edge.sum()),meanWeight=float(g.mean()),gate=gate,
            mask=mask,out=B.sha(img),keep=keep,term=B.sha(video))
        if method in ref:
            assert all(str(item[k])==ref[method][k] for k in ("gate","mask","pixels","protected","out","keep"))
        return item,b,video,mapped_ok
    zero=np.zeros_like(lowpart)
    for name,b in (("Low",low[z]),("Jack",jack),("Shrink",None)):
        yield variant(name,name,-1,-1,zero,0.,1.,b)
    def emit(name,img):
        change=transform(img);norm=float((change**2).sum()/3.)
        return variant(name,name,-1,target,change,norm,1.)
    yield emit("First",first)
    yield emit("Select",selected)
    for group,img0 in sample:
        d=transform(img0);power=float((d**2).sum()/3.)
        rseed={"A":452101,"B":452107,"C":453019,"D":453019}.get(group,0)
        yield variant(group,"video",rseed,target,d,power,1.)
def data(k,h):
    prev,config8=old(k);ref=H.U.table(prev/"predictions.csv")
    assert len(ref)==72 and config8["inputs"]==N
    ref10=H.U.table(Ten.dest("one1",k,"pred")/"predictions.csv")
    assert len(ref10)==36
    sc=k[:-1];v=film(k,h);q=v["request"];s=F.prior(k)
    cache,sel,_=D4.prepare(sc);p=P.root(sc,q["tag"]);rec.match(p/"verified.json",q["pin"])
    cfg=rec.verify(p)["request"]
    assert cfg==rec.read(p/"request.json") and cfg["targets"]==D4.TARGET[sc] and cfg["scene"]==sc
    assert cfg["inputs"]==N and cfg["canvas"]==D4.CANVAS[k] and cfg["condition"]==X.PINS[k]
    assert cfg["code"]["r44_newroute.py"]==ROUTE
    for name,sig in cfg["code"].items():rec.match(Path(__file__).parent/name,sig)
    index=H.U.table(p/"selected.csv");assert [int(v["index"]) for v in index]==sel
    for i,r in zip(sel,index):
        cam,hw=cache[3][i];idx=int(r["idx"]);part=cam["part"]
        assert idx==int(cam["idx"]) and part==r["part"]
        x,z,low=X.field(cache,i)
        assert int(r["pixels"])==int(z.sum()) and tuple(hw)==z.shape
        guide=P.load(p/f"guide{i}.npz");t=guide["rgb"]
        assert t.shape==(20,576,1024,3) and guide["grid"][15]==1. and guide["grid"][-1]==1.25
        assert all(B.sha(img)==r[key] for img,key in ((t,"full"),(t[:16],"prefix"),(t[0],"first"),(t[15],"target")))
        sample,a=clips(k,v,r,t)
        assert len(a)==1
        jack=F.base(k,i,x,z,low,idx,s)
        refs={u["method"]:u for u in ref if int(u["camera"])==idx and u["method"] in NAMES}
        assert set(refs)==set(NAMES[:5])
        for short,full in (("A","SmoothS1"),("B","SmoothS2"),("C","Single"),("AB","Smooth")):
            refs[short],=[u for u in (ref10 if short=="C" else ref) if int(u["camera"])==idx and u["method"]==full]
        meta=dict(group=k,camera=idx,part=part,index=i)
        yield meta,x,z,low,a,readouts(x,z,low,jack,sample,guide,r,refs)
def config(tag,k,h):
    code=L.origin(tag,"neg1",k,h)["code"]
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (D4.__file__,L.__file__,J.__file__,F.__file__,G8.__file__,Ten.__file__,__file__)})
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f8=F8,f10=F10_LOCK,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
        modes=list(NAMES),targets=D4.TARGET[k[:-1]],seed=list(SEEDS))
def valid(t,k,pin=None):
    p=dest(t,k,"pred")
    if pin:rec.match(p/"verified.json",pin)
    q=rec.verify(p)["request"];assert q==config(t,k,q["video"])==rec.read(p/"request.json")
    doc=film(k,q["video"])
    a=H.U.table(p/"predictions.csv");b=H.U.table(p/"clips.csv")
    assert len(a)==6*len(NAMES) and len(b)==6
    assert abs(sum(float(x["seconds"]) for x in b)-doc["seconds"])<1.e-6
    assert max(int(x["peak"]) for x in b)==doc["peak"]
    assert all(x["group"]==k for x in a+b)
    for i,j in enumerate(q["targets"]):
        r=[x for x in a if int(x["camera"])==j];s=[x for x in b if int(x["camera"])==j]
        assert [x["method"] for x in r]==list(NAMES) and [int(x["seed"]) for x in s]==list(SEEDS)
        assert all(x["part"]==("near" if i<3 else "wide") for x in r)
        for f in ("pixels","mask","keep","gate","protected","index","meanWeight"):assert len({x[f] for x in r})==1
        assert len({x["maskwarp"] for x in r})==1 and len({x["factor"] for x in r})==1
        assert [int(u["seed"]) for u in r[5:9]]==[452101,452107,453019,453019]
        assert all(int(u["seed"])==0 for u in r[9:])
        for x in s:assert doc["clips"][str(j)+"-"+x["seed"]+"-Extend"]==x["pin"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_,_ in it)
            print("F12_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F12_PRED",k,rec.sha(p/"verified.json"),flush=True)
def lock(t):
    p=dest(t,KEYS[0],"lock");pins={};cfg={}
    for k in KEYS:
        v,_,_=valid(t,k);pins[k]=rec.sha(dest(t,k,"pred")/"verified.json")
        cfg[k]=v
    for sc in ("bonsai","garden"):
        assert cfg[sc+"5"]["targets"]==cfg[sc+"3"]["targets"]
    assert all(x["commit"]==v["commit"] and x["code"]==v["code"] for x in cfg.values())
    q=dict(tag=t,pins=pins,config=cfg);rec.put(p/"request.json",q)
    rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("F12_LOCK",rec.sha(p/"verified.json"),flush=True)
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
            bank={}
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
                name=row["method"];gain=spread=nonlinear=0.
                if name in ("A","B","C","D"):bank[name]=(b.copy(),m["zero"])
                if name in NAMES[9:15]:
                    (a0,r0),(a1,r1)=[bank[c] for c in name]
                    gain=.5*(r0+r1)-m["zero"]
                    u=.5*(a0.astype("f8")+a1)
                    spread=float(np.square(a0.astype("f8")-a1).sum()/12.)
                    sep=float(np.square(y[z]-u).sum()/3.)
                    assert abs(.5*(r0+r1)-sep-spread)<1.e-6
                    nonlinear=sep-m["zero"]
                    assert abs(gain-spread-nonlinear)<1.e-6
                result.append(dict(**row,**m,**metric,videoDot=dot,videoNorm=power,mapSSE=mapped,outSSE=other,
                    pairGain=gain,spread=spread,nonlinear=nonlinear))
            print("F12_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==6*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F12_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
