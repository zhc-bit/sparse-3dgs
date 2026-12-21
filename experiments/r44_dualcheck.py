"""45F15 / 44G37. Verify both orientations and the two endpoint slots. Freeze all outputs before scoring."""
from . import r44_plainwarp as G8,r44_singlecheck as Ten
from .r44_plainwarp import F,D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,ROUTE,KEYS,JACK,gradient
VROOT=rec.base(45)/"results/45F15-dual/double1"
ROOT=rec.base(44)/"results/44G37-dual"
F10_LOCK="b79e0cb02c5dd6959fba7cbc4fd358dfec6a3a0c4a87e983686ffe81b1605bd3"
F8="4a2506f6a691ccc54b2987c39a4f0513a6d2486d66e823f8b65f4274e7ad63e5"
CODE="fa0e9c415493dc618e34b208f183c9e9eb51c21765669c0e4a69667d3eabde31"
COMMIT="1858eccedbb3447505aac1c50a522ce6999b5df1"
SEEDS=(453019,)
NAMES=("Low","Jack","Shrink","First","Select","Early","Late","Both")
OLD={"bonsai5":"bacd6dd81dc714ed1cfd63a99e057113f04e77edac6a3884bbeea0c7a83a8d5c","garden5":"0568aca0385ece17d85577c6541f644f9a1b0b4c382775d0e16976a942268595","bonsai3":"9c42fd07019fb37c0ed05def37242180c2f4ea17d7b729e3d78e71d8f51f27cc","garden3":"067bac84284488fff94136681b9725688c0c0ef23800dfc30dca9b0777743ec9"}
ALT={"bonsai5":"c05ff1e44b8e4c809707f4e67a72a9556c033832051ea93ffd7d91c1b1a7d589","garden5":"ca2644cd5c8545d7adae5fe3836c35480529a08e30fbd2e3d355b8a2d4ee9bb5","bonsai3":"c8b5380a16cb63be5af43c684a19c28c9e6811111b689341d4151fcc7353b298","garden3":"8d0451653b2e0a347a2d101b218a7bab452643001ec54eba1a3330862b1a563c"}
ROUTES={"bonsai5":[[[1,0],[281,0]],[[147,0],[109,0]],[[218,1],[178,0]]],"bonsai3":[[[1,0],[281,0]],[[147,0],[109,0]],[[218,0],[178,0]]],"garden5":[[[33,1],[158,0]],[[167,0],[16,1]],[[29,0],[89,0]]],"garden3":[[[33,1],[158,0]],[[167,0],[16,1]],[[29,0],[89,0]]]}
FIRST=[0,2,4,6,8,10,12,14,15,16]
LAST=list(range(10,20))
PATHCODE="122bfe2bfb2adbe15ffcb9f1abe1c9b182f759f6c14445140170e8c1f4f0fa02"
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
    assert q["key"]==k and q["commit"]==COMMIT and q["code"]["r45_dualpose.py"]==CODE
    assert q["code"]["r45_secondpose.py"]=="9cf5a5f75fe05d988a264a7e12cfd39e7341e1c82cf0c4346a13e37986786246" and q["code"]["r45_singlepose.py"]=="699ac7b4f616c7208271a4196e0f360c850c625642fd545d0c0eae276075e16e"
    assert q["pin"]==ALT[k] and q["ancestor"]==OLD[k] and q["tag"]=="vcsecond1"
    assert q["random_seeds"]==list(SEEDS) and q["pairs"]==ROUTES[k] and q["first"]==FIRST and q["last"]==LAST
    assert set(v["clips"])=={f"{idx}-{s}-Dual" for idx in D4.TARGET[k[:-1]] for s in SEEDS}
    book=rec.read(Ten.dest("one1",k,"lock")/"verified.json",F10_LOCK)["request"]
    dp=Ten.dest("one1",k,"pred");rec.match(dp/"verified.json",book["pins"][k]);rec.verify(dp,book["config"][k])
    assert q["master"]==book["config"][k]["video"]
    prev=Ten.film(k,q["master"])["request"]
    assert all(q[f]==prev[f] for f in ("steps","eta","fs","cfg","prompt","spacing","rescale","weight","torch","key"))
    assert q["steps"]==50 and all(q["code"][f]==a for f,a in prev["code"].items())
    return v
def clips(k,v,sel,sc):
    q=v["request"];items={};early={};late={};logs={};ref={};poses={};s,=SEEDS
    prev=rec.read(Ten.VROOT/k/"verified.json",q["master"])
    for route,(tag,pin) in enumerate((("vcnew2",OLD[k]),("vcsecond1",ALT[k]))):
        root=P.root(sc,tag);rec.match(root/"verified.json",pin)
        sig=rec.verify(root)["request"]
        assert sig==rec.read(root/"request.json") and sig["targets"]==D4.TARGET[sc] and sig["scene"]==sc
        assert sig["inputs"]==N and sig["canvas"]==D4.CANVAS[k] and sig["condition"]==X.PINS[k]
        if route:assert sig["ancestor"]==OLD[k] and sig["rank"]==2 and sig["code"]["r44_secondpath.py"]==PATHCODE
        else:assert sig["code"]["r44_newroute.py"]==ROUTE
        for name,h in sig["code"].items():rec.match(Path(__file__).parent/name,h)
        index=H.U.table(root/"selected.csv");assert [int(r["index"]) for r in index]==sel
        for i,r in zip(sel,index):
            idx=int(r["idx"])
            z=P.load(root/f"guide{i}.npz")
            t=z["rgb"];assert t.shape==(20,576,1024,3)
            assert all(B.sha(w)==r[name] for w,name in ((t,"full"),(t[:16],"prefix"),(t[0],"first"),(t[15],"target")))
            items[idx,route]=(r,z)
            if route:
                a,b=items[idx,0]
                assert all(np.array_equal(b[kk][15],z[kk][15]) for kk in ("K","E","rgb"))
                assert a["ref"]==r["nearest"] and a["ref"]!=r["ref"]
    for g,pair in enumerate(q["pairs"]):
        for swap in (0,1):
            (i,a),(j,b)=pair[::1-2*swap]
            r,f=items[i,a];m,y=items[j,b];z=f["rgb"];w=y["rgb"]
            assert r["ref"]==m["ref"] and np.array_equal(z[0],w[0])
            expected=np.concatenate((z[FIRST],w[LAST]))
            assert np.array_equal(expected[7:10],z[14:17]) and np.array_equal(expected[14:17],w[14:17])
            stem=f"{i}-{s}-Dual";p=VROOT/k/stem;lock=v["clips"][stem]
            rec.match(p/"verified.json",lock);doc=rec.verify(p)
            assert set(doc["files"])=={"request.json","all.npy","target.npy","rng.json"}
            assert rec.read(p/"request.json")==dict(**q,pose=r,mate=m,group=g,swap=swap,mode="Dual",length=20,seed=s,guide=B.sha(expected))
            noise=rec.read(p/"rng.json")
            for dest in (i,j):
                ss=f"{dest}-{s}-Extend";pr=Ten.VROOT/k/ss;record=rec.read(pr/"verified.json",prev["clips"][ss])
                seq=rec.read(pr/"rng.json",record["files"]["rng.json"])
                assert all(noise[f1]==seq[f1] and len(seq[f1])==51 for f1 in ("prefix","extra"))
                assert noise["latent"]!=seq["latent"]
            t=np.load(p/"target.npy",allow_pickle=False);clip=np.load(p/"all.npy",allow_pickle=False,mmap_mode="r")
            assert clip.shape==(20,576,1024,3) and clip.dtype==np.uint8 and list(clip.shape)==doc["shape"]
            assert t.shape==(2,576,1024,3) and t.dtype==np.float32 and np.isfinite(t).all() and t.min()>=0. and t.max()<=1.
            assert doc["keep"]==16 and doc["drop"]==4 and doc["index"]==[8,15] and B.sha(t)==doc["target"]
            assert np.array_equal(np.rint(t*255.).astype("u1"),clip[[8,15]])
            assert i not in early and j not in late
            early[i]=t[0];late[j]=t[1];poses[i]=(g,swap,a,j)
            logs[i]=dict(group=k,camera=i,mate=j,route=a,order=swap,pair=g,seed=s,pin=lock,target=doc["target"],
                source=r["first"],early=B.sha(t[0]),late=B.sha(t[1]),seconds=doc["seconds"],peak=doc["peak"])
    assert set(early)==set(late)==set(D4.TARGET[sc])
    for i in early:
        g,swap,a,j=poses[i]
        assert logs[j]["mate"]==i and logs[j]["order"]==1-swap and logs[j]["source"]==logs[i]["source"]
        assert B.sha(early[i])!=B.sha(late[i])
    return early,late,poses,logs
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
    for method,value in sample:
        d=transform(value);power=float((d**2).sum()/3.)
        yield variant(method,method,SEEDS[0],target,d,power,1.)
def data(k,h):
    prev,config8=old(k);ref=H.U.table(prev/"predictions.csv")
    assert len(ref)==72 and config8["inputs"]==N
    sc=k[:-1];v=film(k,h);q=v["request"];s=F.prior(k)
    cache,sel,_=D4.prepare(sc);p=P.root(sc,"vcnew2");rec.match(p/"verified.json",OLD[k])
    early,late,pairs,logs=clips(k,v,sel,sc)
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
        a=[logs[idx]];pair,swap,route,mate=pairs[idx]
        h,w,l,b,width,height=[int(r[k0]) for k0 in ("H","W","left","top","width","height")]
        def up(img):return cv2.resize(img[b:b+height,l:l+width],(w,h),interpolation=cv2.INTER_LINEAR)
        sample=[("Early",up(early[idx])),("Late",up(late[idx])),("Both",up(.5*(early[idx]+late[idx])))]
        assert all(value.shape==x.shape and value.dtype==np.float32 for arm,value in sample)
        jack=F.base(k,i,x,z,low,idx,s)
        refs={u["method"]:u for u in ref if int(u["camera"])==idx and u["method"] in NAMES}
        assert set(refs)==set(NAMES[:5])
        meta=dict(group=k,camera=idx,part=part,index=i,pair=pair,order=swap,route=route,mate=mate)
        yield meta,x,z,low,a,readouts(x,z,low,jack,sample,guide,r,refs)
def config(tag,k,h):
    code=L.origin(tag,"double1",k,h)["code"]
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
        assert int(r[-1]["seed"])==SEEDS[0]
        for x in s:assert doc["clips"][str(j)+"-"+x["seed"]+"-Dual"]==x["pin"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_,_ in it)
            print("F15_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F15_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F15_LOCK",rec.sha(p/"verified.json"),flush=True)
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
            print("F15_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==6*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F15_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
