"""44G26 / 45F4. Paired evaluation against aggregate colour and the frozen jackknife estimator.
Computer vision readout only. All four sets of predictions must precede decoding evaluation photographs.
"""
from . import r44_newroute as D4,r44_factorvideo as L,r44_jack as J
from .r44_factorvideo import E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A
VROOT=rec.base(45)/"results/45F4-extra/videos1"
ROOT=rec.base(44)/"results/44G26-extra"
KEYS=L.KEYS
JACK={"bonsai5":"f8c05a859ae35a611c04545209a13d8ff2043c2f6c508dbd0706ba604fec9798","bonsai3":"71f1a491be0a87fda58740c863962d2dae44b2da9529371e057f73dc977c39f5","garden5":"bd55ccad1fd7cf69d0099ae8367f7b76a5ebabf4b314fbfaf14a610210e0ba8d","garden3":"1dde2058afd6f1d9312cfe28b1276500c7bbd7693abe0174c8c815fd74b51bef"}
VIDEO="f73a88e5e5411ac657f694db9d15f4920dc8dcc217b38bfc6bda239e6b6399dd"
COMMIT="01bc070fb690f44733a707d6b683ca29402f8b4d"
ROUTE="32ceca87060a1bb68b7efe3675681959eb521191d1b8e7b234aa057d906c3c40"
NAMES=("Low","Fixed","DC","Shift","Minus","Centered","Raw","Seed1","Seed2","Mean","Both","Jack","JackPlus","JackShift")
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)
def prior(k):
    assert k in KEYS and int(k[-1])==N
    sc=k[:-1];d=P.root(sc,"jack1")
    rec.match(d/"verified.json",JACK[k]);rec.verify(d,J.request(sc,J.PINS[k],"jack1"))
    src=P.root(sc,"splitdc2");rec.match(src/"verified.json",J.PINS[k])
    rec.verify(src,J.U.request(sc,J.U.PINS[k],"splitdc2"))
    return H.U.table(d/"sealed.csv"),H.U.table(src/"sealed.csv")
def base(k,i,x,z,low,idx,prev):
    u,v=[r[i] for r in prev]
    assert u["idx"]==v["idx"]==str(idx) and u["mask"]==v["mask"]==B.sha(z)
    assert B.sha(low)==u["Low"]==v["Low"] and int(u["count"])==int(z.sum())
    c=np.array([float(v[y]) for y in ("rr","gg","bb")])
    power=float(u["signal"]);risk=float(u["risk"]);gain=float(u["gain"])
    assert abs(c@c-power)<1.e-12 and gain==(power/(power+risk) if power+risk>0 else 0.)
    dist=np.rint(J.distance_transform_edt(z)[z]**2).astype("i8")
    t=np.minimum(np.sqrt(dist.astype("f8"))[:,None]/32.,1.)
    jack=np.ascontiguousarray(np.clip(low[z]+t*(c*gain),0.,1.),dtype="f4")
    y=x.copy();y[z]=jack
    assert B.sha(y)==u["Jack"] and np.array_equal(y[~z],low[~z])
    return jack
def probe(k):
    sc=k[:-1];snap=prior(k);cache,ids,_=D4.prepare(sc)
    for i in ids:
        x,z,low=X.field(cache,i);idx=int(cache[3][i][0]["idx"])
        base(k,i,x,z,low,idx,snap)
    print("F4_BASE",k,len(ids),JACK[k],flush=True)
def film(k,h):
    p=rec.checked(VROOT/k);v=rec.read(p/"verified.json",h)
    q=rec.read(p/"config.json",v["config"]);assert q==v["request"]
    assert q["key"]==k and q["commit"]==COMMIT and q["code"]["r45_newpose.py"]==VIDEO
    assert q["tag"]=="vcnew1" and set(v["clips"])=={f"{idx}-{s}-Extend" for idx in D4.TARGET[k[:-1]] for s in E.SEEDS}
    past=rec.read(L.OLD/k/"verified.json",L.PINS[k])["request"]
    assert all(q[f]==past[f] for f in ("steps","eta","fs","cfg","prompt","spacing","rescale","weight","torch"))
    assert all(q["code"][f]==g for f,g in past["code"].items())
    return v
def clips(k,v,r,t):
    q=v["request"];ret=[];log=[]
    for s in E.SEEDS:
        stem=r["idx"]+"-"+str(s)+"-Extend";p=VROOT/k/stem;sig=v["clips"][stem]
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
        log.append(dict(group=k,camera=r["idx"],seed=s,pin=sig,target=doc["target"],rng=doc["files"]["rng.json"],
              prefix=z["prefix"][0],tail=z["extra"][0],source=r["first"],seconds=doc["seconds"],peak=doc["peak"]))
    assert log[0]["prefix"]!=log[1]["prefix"] and log[0]["tail"]!=log[1]["tail"]
    h,w,l,b,a,c=[int(r[m]) for m in ("H","W","left","top","width","height")]
    def up(img):return cv2.resize(img[b:b+c,l:l+a],(w,h),interpolation=cv2.INTER_LINEAR)
    return (up(.5*(ret[0]+ret[1])),up(ret[0]),up(ret[1])),log
def render(z,x,low,jack,samples):
    v,o,p=samples;before=low[z].astype("f8");d=v[z].astype("f8")-before
    mean=d.mean(0);detail=d-mean
    mid=len(d)//2
    cast=lambda x:np.ascontiguousarray(np.clip(x,0.,1.),dtype="f4")
    a={}
    for r,u,w,b in A.render(x,z,low,{"Extend":samples}):
        if r["arm"] in ("Both","Mean"):a[r["arm"]]=(u,r["mean"])
    assert np.isclose(a["Both"][1],a["Mean"][1],atol=1.e-13,rtol=0.)
    values=dict(Low=low[z],Fixed=cast(before+.10*d),DC=cast(before+.10*mean),
        Shift=cast(before+.10*np.roll(d,mid,axis=0)),Minus=cast(before-.10*d),Centered=cast(before+.10*detail),
        Raw=v[z],Seed1=cast(before+.10*(o[z]-before)),Seed2=cast(before+.10*(p[z]-before)),
        Mean=a["Mean"][0],Both=a["Both"][0],Jack=jack,
        JackPlus=cast(jack+.10*detail),JackShift=cast(jack+.10*np.roll(detail,mid,axis=0)))
    assert tuple(values)==NAMES
    img=x.copy();mu=mean.tolist()
    for name,b in values.items():
        assert b.dtype==np.float32 and np.isfinite(b).all() and b.min()>=0 and b.max()<=1
        img[z]=b
        assert np.array_equal(img[~z],low[~z])
        row=dict(method=name,mask=B.sha(z),pixels=len(d),keep=B.sha(img[~z]),out=B.sha(img),meanWeight=a["Mean"][1],
              red=mu[0],green=mu[1],blue=mu[2],diff=B.sha(d),detailPower=(detail**2).sum()/3.)
        yield row,b,d
def data(k,h):
    sc=k[:-1];v=film(k,h);q=v["request"];s=prior(k)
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
        x,z,low=X.field(cache,i);jack=base(k,i,x,z,low,idx,s)
        assert int(r["pixels"])==int(z.sum()) and tuple(hw)==z.shape
        guide=P.load(p/f"guide{i}.npz");t=guide["rgb"]
        assert t.shape==(20,576,1024,3) and guide["grid"][15]==1. and guide["grid"][-1]==1.25
        assert all(B.sha(img)==r[key] for img,key in ((t,"full"),(t[:16],"prefix"),(t[0],"first"),(t[15],"target")))
        samples,a=clips(k,v,r,t)
        meta=dict(group=k,camera=idx,part=part,index=i)
        yield meta,x,z,low,a,render(z,x,low,jack,samples)
def config(tag,k,h):
    code=L.origin(tag,"videos1",k,h)["code"]
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (D4.__file__,L.__file__,J.__file__,__file__)})
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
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
        for f in ("pixels","mask","keep","diff","detailPower","index","meanWeight"):assert len({x[f] for x in r})==1
        for x in s:assert doc["clips"][str(j)+"-"+x["seed"]+"-Extend"]==x["pin"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_ in it)
            print("F4_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F4_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F4_LOCK",rec.sha(p/"verified.json"),flush=True)
def frozen(t,k,h):
    p=dest(t,k,"lock");rec.match(p/"verified.json",h)
    q=rec.verify(p)["request"]
    assert set(q["pins"])==set(q["config"])==set(KEYS) and q["tag"]==t
    for key in KEYS:
        cfg,a,b=valid(t,key,q["pins"][key])
        assert q["config"][key]==cfg
        if k==key:rows,logs=a,b
    return q["config"][k],q["pins"][k],rows,logs
def gradient(z,low,y):
    links=[]
    known=low-y
    for axis in (0,1):
        if axis==0:j1,j2=z[:-1],z[1:]
        else:j1,j2=z[:,:-1],z[:,1:]
        links.append((j1^j2,j1&j2))
    def apply(b):
        r=known.copy();r[z]=b.astype("f8")-y[z]
        tot=np.zeros(2);count=np.zeros(2,dtype="i8")
        for ax,pair in enumerate(links):
            val=np.mean(np.diff(r,axis=ax)**2,axis=2)
            for i,s in enumerate(pair):
                tot[i]+=val[s].sum();count[i]+=s.sum()
        return dict(edge=tot[0],nedge=count[0],internal=tot[1],ninternal=count[1])
    return apply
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
                result.append(dict(**row,**m,**edge(b)))
            print("F4_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==6*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F4_SCORE",k,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("probe","pred","lock","score"))
    p.add_argument("tag");p.add_argument("key",nargs="?",choices=KEYS);p.add_argument("--pin")
    a=p.parse_args();assert a.tag.isalnum() and __debug__
    cv2.setNumThreads(1)
    if a.action=="lock":lock(a.tag)
    else:
        assert int(a.key[-1])==N
        if a.action=="probe":probe(a.key)
        elif a.action=="pred":pred(a.tag,a.key,a.pin)
        else:score(a.tag,a.key,a.pin)
