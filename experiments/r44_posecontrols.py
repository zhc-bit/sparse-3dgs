"""45F7 / 44G29. Smooth, same-scene, off-pose video controls under the frozen F6 field."""
from . import r44_decompose as D6
from . import r44_posecheck as F,r44_residualguard as R5
from .r44_posecheck import (D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,
    VROOT,KEYS,JACK,VIDEO,COMMIT,ROUTE,film,gradient)
ROOT=rec.base(44)/"results/44G29-pose"
F4="06d52dc75848102190a0e64f1205db0228e831e084e636481740b20429d12947"
F5="1428b2c9462be411b22492602eef2fcf1e33965f52713c821ef32a8ca5dc6d7a"
F6="6423a71ffdeb108f56e0a5afeade50465ad49f92be884a4402bf486a7d6ea3d7"
SEEDS=(0,*E.SEEDS)
TYPES=("Smooth",*(f"{m}{i}" for i in range(5) for m in ("Raw","Eq")),"Mean5","Mean6")
NAMES=("Low","Jack","Shrink",*(name+suffix for suffix in ("","S1","S2") for name in TYPES))
assert len(NAMES)==len(set(NAMES))==42
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)

def pairs(x,z,low,jack,frames,target,ref):
    assert len(frames)==6 and target in frames
    others=[k for k in frames if k!=target]
    assert len(others)==5 and len(set(others))==5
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
        item=dict(method=method,kind=kind,seed=seed,donor=donor,scale=scale,power=power,goal=den,
            pixels=len(b),protected=int(edge.sum()),meanWeight=float(g.mean()),gate=gate,
            mask=mask,out=B.sha(img),keep=keep,term=B.sha(video))
        if method in ref:
            assert all(str(item[k])==ref[method][k] for k in ("gate","mask","pixels","protected","out","keep"))
        return item,b,video
    zero=np.zeros_like(lowpart)
    for name,b in (("Low",low[z]),("Jack",jack),("Shrink",None)):
        yield variant(name,name,-1,-1,zero,0.,1.,b)
    for j,(seed,suffix) in enumerate(zip(SEEDS,("","S1","S2"))):
        goal=transform(frames[target][j]);den=float((goal**2).sum()/3.)
        if den<=0.:raise ValueError(("target has no power",target,seed))
        yield variant("Smooth"+suffix,"Smooth",seed,target,goal,den,1.)
        avg=np.zeros_like(goal)
        for a,i in enumerate(others):
            v=transform(frames[i][j]);avg+=v
            p=float((v**2).sum()/3.)
            if p<=0.:raise ValueError(("donor has no power",i,target,seed))
            yield variant("Raw"+str(a)+suffix,"Raw",seed,i,v,den,1.)
            eq=variant("Eq"+str(a)+suffix,"Eq",seed,i,v,den,math.sqrt(den/p))
            assert abs(eq[0]["power"]-den)<1.e-9*max(1.,den)
            yield eq
        yield variant("Mean5"+suffix,"Mean5",seed,-5,avg/5.,den,1.)
        yield variant("Mean6"+suffix,"Mean6",seed,-6,(avg+goal)/6.,den,1.)
def data(k,h):
    d=D6.dest("terms1",k,"lock");rec.match(d/"verified.json",F6)
    r6=rec.verify(d)["request"];prev=D6.dest("terms1",k,"pred")
    rec.match(prev/"verified.json",r6["pins"][k]);cfg6=rec.verify(prev,r6["config"][k])["request"]
    assert cfg6["video"]==h and cfg6["f4"]==F4 and cfg6["f5"]==F5
    for f,v in cfg6["code"].items():rec.match(Path(__file__).parent/f,v)
    ref=H.U.table(prev/"predictions.csv");reg=H.U.table(prev/"clips.csv")
    assert len(ref)==84 and len(reg)==12
    frames={};sources={};logs=[]
    sc=k[:-1];v=film(k,h);q=v["request"];s=F.prior(k)
    cache,sel,_=D4.prepare(sc);p=P.root(sc,q["tag"]);rec.match(p/"verified.json",q["pin"])
    cfg=rec.verify(p)["request"]
    assert cfg==rec.read(p/"request.json") and cfg["targets"]==D4.TARGET[sc] and cfg["scene"]==sc
    assert cfg["inputs"]==N and cfg["canvas"]==D4.CANVAS[k] and cfg["condition"]==X.PINS[k]
    assert cfg["code"]["r44_newroute.py"]==ROUTE and cfg["excluded"]==sorted(set(D4.V.TARGET[sc+"3"]+D4.V.TARGET[sc+"5"]))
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
        samples,a=F.clips(k,v,r,t)
        assert all(u.shape==x.shape and u.dtype==np.float32 for u in samples)
        frames[idx]=samples;sources[idx]=a;logs.extend(a)
    assert [{key:str(v) for key,v in y.items()} for y in logs]==reg and list(frames)==D4.TARGET[sc]
    for i,r in zip(sel,index):
        idx=int(r["idx"]);part=r["part"]
        x,z,low=X.field(cache,i);jack=F.base(k,i,x,z,low,idx,s)
        assert all(u.shape==x.shape for f in frames.values() for u in f)
        anchor={u["method"]:u for u in ref if int(u["camera"])==idx}
        assert set(anchor)==set(D6.NAMES)
        meta=dict(group=k,camera=idx,part=part,index=i)
        yield meta,x,z,low,sources[idx],pairs(x,z,low,jack,frames,idx,anchor)
def config(tag,k,h):
    code=L.origin(tag,"videos1",k,h)["code"]
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (D4.__file__,L.__file__,J.__file__,F.__file__,R5.__file__,D6.__file__,__file__)})
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f4=F4,f5=F5,f6=F6,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
        modes=list(NAMES),targets=D4.TARGET[k[:-1]],seed=list(E.SEEDS))
def valid(t,k,pin=None):
    p=dest(t,k,"pred")
    if pin:rec.match(p/"verified.json",pin)
    q=rec.verify(p)["request"];assert q==config(t,k,q["video"])==rec.read(p/"request.json")
    doc=film(k,q["video"])
    a=H.U.table(p/"predictions.csv");b=H.U.table(p/"clips.csv")
    assert len(a)==6*len(NAMES) and len(b)==12
    assert abs(sum(float(x["seconds"]) for x in b)-doc["seconds"])<1.e-6
    assert max(int(x["peak"]) for x in b)==doc["peak"]
    assert all(x["group"]==k for x in a+b)
    for i,j in enumerate(q["targets"]):
        r=[x for x in a if int(x["camera"])==j];s=[x for x in b if int(x["camera"])==j]
        assert [x["method"] for x in r]==list(NAMES) and [int(x["seed"]) for x in s]==list(E.SEEDS)
        assert all(x["part"]==("near" if i<3 else "wide") for x in r)
        for f in ("pixels","mask","keep","gate","protected","index","meanWeight"):assert len({x[f] for x in r})==1
        for seed in SEEDS:
            sub=[x for x in r if int(x["seed"])==seed]
            for method in ("Raw","Eq"):
                ids=[int(x["donor"]) for x in sub if x["kind"]==method]
                assert ids==[i for i in q["targets"] if i!=j]
        for x in s:assert doc["clips"][str(j)+"-"+x["seed"]+"-Extend"]==x["pin"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_ in it)
            print("F7_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F7_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F7_LOCK",rec.sha(p/"verified.json"),flush=True)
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
            for r,b,d in it:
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
                result.append(dict(**row,**m,**metric,videoDot=dot,videoNorm=power))
            print("F7_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==6*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F7_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
