"""45F23 / 44G45. Verify the unchanged F18 conditions and temporal filter boundary, then evaluate both queries."""
from . import r44_plainwarp as G8,r44_fillcheck as R,r44_transfercheck as I
from .r44_fillcheck import F,D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,V,KEYS,JACK,gradient,SEEDS
VROOT=rec.base(45)/"results/45F23-endpad/hold1"
ROOT=rec.base(44)/"results/44G45-endpad"
LOCK="248964dfb1bcfa536f2a73c80b79f2cd87eb9eb8a8fd9a03e4e71c5c78bfdbc3"
CODE="398a640166da0fa809d7f1e906f86dd9161a17b454ac8261b35b9ed4f9c025c1"
COMMIT="260c9dc3d515630e5081fc4b01939a224fb4b9bf"
NAMES=("Low","Jack","Shrink","First","Select","Smooth","Early","Late","EarlyA","LateA","EarlyB","LateB","Both")
PAIRS={"bonsai5":[[45,32],[74,290]],"garden5":[[80,6],[61,116]],"bonsai3":[[45,32],[74,290]],"garden3":[[80,6],[61,116]]}
FIRST=[0,2,4,6,8,10,12,14,15,16]
LAST=list(range(10,20))
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)
def book(k):
    p=R.dest("pairs1",k,"lock");pin=rec.sha(p/"verified.json")
    a=rec.verify(p)["request"];cfg=a["config"][k]
    assert set(a["pins"])==set(a["config"])==set(KEYS) and a["tag"]=="pairs1"
    assert cfg["code"]["r44_fillcheck.py"]=="3646f86ce980d7470eebcd1739a979286df232a96358c03c90985380802e40e7"==rec.sha(Path(R.__file__))
    assert cfg["seed"]==list(SEEDS) and cfg["inputs"]==int(k[-1])
    assert cfg["targets"]==V.V.TARGET[k]+V.TARGET[k]
    return pin,a["pins"][k],cfg
def film(k,h):
    master,sig,cfg=book(k)
    p=rec.checked(VROOT/k);v=rec.read(p/"verified.json",h)
    q=rec.read(p/"config.json",v["config"]);assert q==v["request"]
    assert q["key"]==k and q["commit"]==COMMIT and q["code"]["r45_holdend.py"]==CODE
    assert q["master"]==cfg["video"] and q["ancestor"]==cfg["e1"] and q["tag"]=="vcpair1"
    assert q["random_seeds"]==list(SEEDS) and q["pairs"]==PAIRS[k] and q["first"]==FIRST and q["last"]==LAST
    assert set(v["clips"])=={f"{idx}-{s}-Hold" for idx in cfg["targets"] for s in SEEDS}
    past,cur=R.film(k,q["master"]);prev=cur["request"]
    assert all(q[f]==prev[f] for f in ("pin","steps","eta","fs","cfg","prompt","spacing","rescale","weight","torch","key"))
    assert q["steps"]==50 and all(q["code"][f]==a for f,a in prev["code"].items())
    return v,past,cur
def clips(k,v,past,cur,sc):
    l=rec.read(I.dest("tc1",k,"lock")/"verified.json",LOCK)["request"]
    orig=l["config"][k];assert orig["code"]["r44_transfercheck.py"]==rec.sha(Path(I.__file__))
    base,_,_=I.film(k,orig["video"]);old=base["request"]
    for f,val in old["code"].items():assert v["request"]["code"][f]==val
    for f,val in old.items():
        if f not in ("code","commit"):assert v["request"][f]==val
    q=v["request"];items={};early={};late={};logs={};poses={};count=0
    for label,pr in ((0,past),(1,cur)):
        req=pr["request"];root=P.root(sc,req["tag"]);rec.match(root/"verified.json",req["pin"])
        sig=rec.verify(root)["request"]
        assert sig==rec.read(root/"request.json") and sig["targets"]==(V.TARGET[k] if label else V.V.TARGET[k]) and sig["scene"]==sc
        assert sig["inputs"]==N and sig["canvas"]==D4.CANVAS[k] and sig["condition"]==X.PINS[k]
        for name,h in sig["code"].items():rec.match(Path(__file__).parent/name,h)
        for r in H.U.table(root/"selected.csv"):
            idx=int(r["idx"]);assert idx not in items
            z=P.load(root/("guide"+r["index"]+".npz"))
            t=z["rgb"];assert t.shape==(20,576,1024,3)
            assert all(B.sha(w)==r[name] for w,name in ((t,"full"),(t[:16],"prefix"),(t[0],"first"),(t[15],"target")))
            items[idx]=(r,z,label)
    for g,pair in enumerate(q["pairs"]):
        for swap in (0,1):
            i,j=pair[::1-2*swap];r,f,_=items[i];m,y,_=items[j];z=f["rgb"];w=y["rgb"]
            different=r["ref"]!=m["ref"]
            assert different==(not np.array_equal(z[0],w[0]))==(r["src"]!=m["src"])
            expected=np.concatenate((z[FIRST],w[LAST]))
            if different:expected[10]=w[0];count+=1
            assert np.array_equal(expected[7:10],z[14:17]) and np.array_equal(expected[14:17],w[14:17])
            poses[i]=(g,swap,int(different),j)
            for seed in SEEDS:
                stem=f"{i}-{seed}-Hold";p=VROOT/k/stem;lock=v["clips"][stem]
                rec.match(p/"verified.json",lock);doc=rec.verify(p)
                assert set(doc["files"])=={"request.json","all.npy","target.npy","rng.json"}
                assert rec.read(p/"request.json")==dict(**q,pose=r,mate=m,group=g,swap=swap,replace=different,mode="Hold",length=20,seed=seed,guide=B.sha(expected))
                noise=rec.read(p/"rng.json")
                key=f"{i}-{seed}-Transfer";src=I.VROOT/k/key
                before=rec.read(src/"verified.json",base["clips"][key])
                assert rec.read(src/"request.json",before["files"]["request.json"])==dict(**old,pose=r,mate=m,group=g,swap=swap,replace=different,mode="Transfer",length=20,seed=seed,guide=B.sha(expected))
                rng=rec.read(src/"rng.json",before["files"]["rng.json"])
                assert {f1:v1 for f1,v1 in noise.items() if f1!="boundary"}==rng and len(rng["prefix"])==51
                end=noise["boundary"];assert end["hold"]==1 and end["side"]=="end" and end["count"]>=4
                assert end["count"]%4==0 and len(end["modules"])==64
                if not logs:expected_end=end
                assert end==expected_end
                assert all(noise[jj]==rng[jj] for jj in ("extra","tokens","condition","latent"))
                for destid in (i,j):
                    rr,_,new=items[destid]
                    ss=rr["idx" if new else "part"]+"-"+str(seed)+"-Extend"
                    pr=(R.VROOT if new else L.OLD)/k/ss
                    record=rec.read(pr/"verified.json",(cur if new else past)["clips"][ss])
                    seq=rec.read(pr/"rng.json",record["files"]["rng.json"])
                    assert all(noise[f1]==seq[f1] and len(seq[f1])==51 for f1 in ("prefix","extra"))
                    if destid==i:assert noise["tokens"]==seq["tokens"]
                    assert noise["latent"]!=seq["latent"]
                t=np.load(p/"target.npy",allow_pickle=False);clip=np.load(p/"all.npy",allow_pickle=False,mmap_mode="r")
                assert clip.shape==(20,576,1024,3) and clip.dtype==np.uint8 and list(clip.shape)==doc["shape"]
                assert t.shape==(2,576,1024,3) and t.dtype==np.float32 and np.isfinite(t).all() and t.min()>=0. and t.max()<=1.
                assert doc["keep"]==16 and doc["drop"]==4 and doc["index"]==[8,15] and B.sha(t)==doc["target"]
                assert np.array_equal(np.rint(t*255.).astype("u1"),clip[[8,15]])
                assert (i,seed) not in early and (j,seed) not in late
                early[i,seed]=t[0];late[j,seed]=t[1]
                logs[i,seed]=dict(group=k,camera=i,mate=j,other=int(different),order=swap,pair=g,seed=seed,pin=lock,target=doc["target"],
                    source=r["first"],early=B.sha(t[0]),late=B.sha(t[1]),seconds=doc["seconds"],peak=doc["peak"])
    assert count==2 and len(early)==8 and set(early)==set(late)==set(logs)
    return items,early,late,poses,logs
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
        yield variant(method,method,SEEDS[0] if method.endswith("A") else SEEDS[1] if method.endswith("B") else 0,target,d,power,1.)
def data(k,h):
    master,sig,u=book(k);p=R.dest("pairs1",k,"pred");rec.match(p/"verified.json",sig);rec.verify(p,u)
    ref=H.U.table(p/"predictions.csv");assert len(ref)==48
    sc=k[:-1];v,past,cur=film(k,h);s=F.prior(k);cache=X.get(sc)
    items,early,late,pairs,logs=clips(k,v,past,cur,sc)
    for idx in u["targets"]:
        r,guide,new=items[idx];i=int(r["index"])
        cam,hw=cache[3][i];part=cam["part"]
        assert idx==int(cam["idx"]) and part==r["part"]
        x,z,low=X.field(cache,i)
        assert int(r["pixels"])==int(z.sum()) and tuple(hw)==z.shape
        baseline,_=R.clips(k,cur if new else past,r,guide["rgb"],bool(new))
        a=[logs[idx,d] for d in SEEDS];pair,swap,other,mate=pairs[idx]
        hgt,w,l,b,width,height=[int(r[k0]) for k0 in ("H","W","left","top","width","height")]
        def up(img):return cv2.resize(img[b:b+height,l:l+width],(w,hgt),interpolation=cv2.INTER_LINEAR)
        x1,x2=(early[idx,d] for d in SEEDS);z1,z2=(late[idx,d] for d in SEEDS)
        e=.5*(x1+x2);f=.5*(z1+z2)
        sample=[("Smooth",baseline[0]),("Early",up(e)),("Late",up(f)),("EarlyA",up(x1)),("LateA",up(z1)),
               ("EarlyB",up(x2)),("LateB",up(z2)),("Both",up(.5*(e+f)))]
        assert all(value.shape==x.shape and value.dtype==np.float32 for arm,value in sample)
        jack=F.base(k,i,x,z,low,idx,s)
        refs={y["method"]:y for y in ref if int(y["camera"])==idx and y["method"] in NAMES}
        assert set(refs)==set(NAMES[:6])
        meta=dict(group=k,camera=idx,part=part,index=i,pair=pair,order=swap,other=other,mate=mate,angle=float(r["angle"]))
        yield meta,x,z,low,a,readouts(x,z,low,jack,sample,guide,r,refs)
def config(tag,k,h):
    master,sig,cfg=book(k)
    code=dict(cfg["code"]);code[Path(__file__).name]=rec.sha(Path(__file__))
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f18=LOCK,f16=master,prior=sig,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
        modes=list(NAMES),targets=cfg["targets"],seed=list(SEEDS),pairs=PAIRS[k])
def valid(t,k,pin=None):
    p=dest(t,k,"pred")
    if pin:rec.match(p/"verified.json",pin)
    q=rec.verify(p)["request"];assert q==config(t,k,q["video"])==rec.read(p/"request.json")
    doc,_,_=film(k,q["video"])
    a=H.U.table(p/"predictions.csv");b=H.U.table(p/"clips.csv")
    assert len(a)==4*len(NAMES) and len(b)==8
    assert abs(sum(float(x["seconds"]) for x in b)-doc["seconds"])<1.e-6
    assert max(int(x["peak"]) for x in b)==doc["peak"]
    assert all(x["group"]==k for x in a+b)
    for j in q["targets"]:
        r=[x for x in a if int(x["camera"])==j];s=[x for x in b if int(x["camera"])==j]
        assert [x["method"] for x in r]==list(NAMES) and [int(x["seed"]) for x in s]==list(SEEDS)
        for f in ("pair","order","other","mate"):assert len({x[f] for x in r+s})==1
        for f in ("pixels","mask","keep","gate","protected","index","meanWeight","maskwarp","factor"):assert len({x[f] for x in r})==1
        assert [int(x["seed"]) for x in r[-5:]]==[SEEDS[0],SEEDS[0],SEEDS[1],SEEDS[1],0]
        for x in s:assert doc["clips"][str(j)+"-"+x["seed"]+"-Hold"]==x["pin"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_,_ in it)
            print("F23_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F23_PRED",k,rec.sha(p/"verified.json"),flush=True)
def lock(t):
    p=dest(t,KEYS[0],"lock");pins={};cfg={}
    for k in KEYS:
        v,_,_=valid(t,k);pins[k]=rec.sha(dest(t,k,"pred")/"verified.json")
        cfg[k]=v
    for sc in ("bonsai","garden"):
        assert set(cfg[sc+"5"]["targets"])==set(cfg[sc+"3"]["targets"]) and len(set(cfg[sc+"5"]["targets"]+D4.TARGET[sc]))==10
    assert all(x["commit"]==v["commit"] and x["code"]==v["code"] for x in cfg.values())
    assert len({x["f16"] for x in cfg.values()})==1
    q=dict(tag=t,pins=pins,config=cfg);rec.put(p/"request.json",q)
    rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("F23_LOCK",rec.sha(p/"verified.json"),flush=True)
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
            print("F23_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==4*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F23_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
