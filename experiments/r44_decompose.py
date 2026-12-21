"""45F6 / 44G28. Separate the negative starting contrast from the positive video term. Check F4 and F5 seals."""
from . import r44_posecheck as F,r44_residualguard as R5
from scipy.ndimage import label
from .r44_posecheck import (D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,
    VROOT,KEYS,JACK,VIDEO,COMMIT,ROUTE,film,gradient)
ROOT=rec.base(44)/"results/44G28-decompose"
F4="06d52dc75848102190a0e64f1205db0228e831e084e636481740b20429d12947"
F5="1428b2c9462be411b22492602eef2fcf1e33965f52713c821ef32a8ca5dc6d7a"
NAMES=("Low","Jack","Shrink","Smooth","Video","FlipL","FlipV","Shift","Equal","Component","ComponentEq","Coarse","Bias","BiasCoarse")
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)
def replay(k,h):
    d=F.dest("paired1",k,"lock");rec.match(d/"verified.json",F4)
    q=rec.verify(d)["request"]
    p=F.dest("paired1",k,"pred");rec.match(p/"verified.json",q["pins"][k])
    r=rec.verify(p,q["config"][k])["request"]
    assert r["video"]==h and r["targets"]==D4.TARGET[k[:-1]] and r["modes"]==list(F.NAMES)
    for name,v in r["code"].items():
        rec.match(Path(__file__).parent/name,v)
    old=H.U.table(p/"predictions.csv")
    assert len(old)==84
    return old,H.U.table(p/"clips.csv")
def guarded(x,z,low,prior,anchor):
    _,jack,d=prior["Jack"]
    mu=d.mean(0);detail=d-mu
    dist=np.rint(J.distance_transform_edt(z)[z]**2).astype("i8")
    assert np.all(dist>=1)
    g=np.minimum((np.sqrt(dist.astype("f8"))[:,None]-1.)/32.,1.)
    edge=dist==1
    assert np.array_equal(edge,g[:,0]==0.) and edge.any()
    # Both channels use zero exterior extension, then divide by the blurred mask.
    def smooth(a):
        return cv2.GaussianBlur(a,(65,65),8.,borderType=cv2.BORDER_CONSTANT)
    temp=np.zeros_like(x,dtype="f8");temp[z]=detail
    denom=smooth(z.astype("f8"))[z,None];assert np.isfinite(denom).all() and (denom>0).all()
    lo=smooth(temp)[z]/denom;hi=detail-lo
    assert abs(lo+hi-detail).max()<1.e-12 and g.sum()>0.
    L0=low[z].astype("f8");V0=d+L0;bias=jack.astype("f8")-L0
    def center(x):return x-x.mean(0)
    def conv(x):
        temp[z]=center(x)
        return smooth(temp)[z]/denom
    def blur(x):return cv2.GaussianBlur(x,(257,257),32.,borderType=cv2.BORDER_CONSTANT)
    large=blur(z.astype("f8"))[z,None];assert (large>0).all()
    def coarse(x):
        temp[z]=center(x)
        return blur(temp)[z]/large
    lv=conv(V0);ll=conv(L0)
    delta=float(abs(lv-ll-lo).max());assert delta<1.e-10
    source=-g*ll;pos=g*lv
    swap=g*np.roll(lv,len(lv)//2,axis=0)
    # Stable row-order permutation within each 4-connected void component.
    cc,count=label(z)
    ids=cc[z];order=np.argsort(ids,kind="stable");j=ids[order]
    population=np.bincount(ids,minlength=count+1)
    left=(np.cumsum(population)-population)[j];size=population[j]
    perm=order[left+((np.arange(len(j))-left-size//2)%size)]
    ali=np.empty_like(perm);ali[order]=perm
    assert np.array_equal(np.sort(ali),np.arange(len(j))) and np.array_equal(ids,ids[ali])
    component=g*lv[ali]
    def equal(x):
        nx=np.linalg.norm(x);goal=np.linalg.norm(pos)
        if nx==0.:assert goal==0.;return x
        v=x*(goal/nx);assert abs(np.linalg.norm(v)-goal)<=1.e-10*max(1.,goal)
        return v
    parts=dict(Shrink=source,Smooth=g*lo,Video=pos,FlipL=pos-source,FlipV=source-pos,
        Shift=source+swap,Equal=source+equal(swap),Component=source+component,ComponentEq=source+equal(component),
        Coarse=-g*coarse(L0),Bias=-g*conv(bias),BiasCoarse=-g*coarse(bias))
    assert tuple(parts)==NAMES[2:]
    img=x.copy()
    for name in NAMES:
        if name in parts:
            val=parts[name]
            assert not val[edge].any()
            b=np.ascontiguousarray(np.clip(jack+.10*val,0.,1.),dtype="f4")
            assert np.array_equal(b[edge],jack[edge])
        else:
            _,b,_=prior[name];val=detail
        img[z]=b
        assert np.array_equal(img[~z],low[~z]) and np.isfinite(img).all()
        row=dict(method=name,mask=B.sha(z),pixels=len(d),keep=B.sha(img[~z]),out=B.sha(img),
             meanWeight=float(g.mean()),red=mu[0],green=mu[1],blue=mu[2],diff=B.sha(d),detailPower=(detail**2).sum()/3.,
             protected=int(edge.sum()),gate=B.sha(g),lo=B.sha(lo),hi=B.sha(hi))
        row.update(components=int(count),linear=delta,videoPower=float((pos**2).sum()/3.),lowPower=float((source**2).sum()/3.))
        if name in prior:assert prior[name][0]["out"]==row["out"]
        if name in ("Low","Jack","Smooth"):assert row["out"]==anchor[name]["out"] and row["gate"]==anchor[name]["gate"]
        yield row,b,val
def data(k,h):
    old,registered=replay(k,h);j=0;clips=[]
    d=R5.dest("inner1",k,"lock");rec.match(d/"verified.json",F5)
    q=rec.verify(d)["request"];b=R5.dest("inner1",k,"pred")
    rec.match(b/"verified.json",q["pins"][k]);cfg=rec.verify(b,q["config"][k])["request"]
    assert cfg["video"]==h and cfg["f4"]==F4 and cfg["code"]["r44_residualguard.py"]==rec.sha(Path(R5.__file__))
    targets=H.U.table(b/"predictions.csv");assert len(targets)==84
    for m,x,z,low,a,it in F.data(k,h):
        saved={};clips.extend(a)
        for r,b,d in it:
            item=dict(**m,**r)
            assert old[j]=={u:str(v) for u,v in item.items()};j+=1
            if r["method"] in NAMES[:2]:saved[r["method"]]=(r,b,d)
        anchor={u["method"]:u for u in targets if int(u["camera"])==m["camera"]}
        assert len(saved)==2 and len(anchor)==14
        yield m,x,z,low,a,guarded(x,z,low,saved,anchor)
    assert j==len(old) and [{u:str(v) for u,v in r.items()} for r in clips]==registered
def config(tag,k,h):
    code=L.origin(tag,"videos1",k,h)["code"]
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (D4.__file__,L.__file__,J.__file__,F.__file__,R5.__file__,__file__)})
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f4=F4,f5=F5,large=32.,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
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
            print("F6_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F6_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F6_LOCK",rec.sha(p/"verified.json"),flush=True)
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
                if row["method"]=="Smooth":
                    change=b.astype("f8")-start
                    power=float((change**2).sum()/3.);dot=float(((y[z]-start)*change).sum()/3.)
                    assert abs(err0-m["zero"]-2.*dot+power)<1.e-7
                result.append(dict(**row,**m,**metric,videoDot=dot,videoNorm=power))
            print("F6_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==6*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F6_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
