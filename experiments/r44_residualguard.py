"""45F5 / 44G27. Mask-normalized frequency controls with an exact zero correction at shared edges.
Read only the locked F4 predictions and prior clip registry until all four prediction groups are sealed.
"""
from . import r44_posecheck as F
from .r44_posecheck import (D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,
    VROOT,KEYS,JACK,VIDEO,COMMIT,ROUTE,film,gradient)
ROOT=rec.base(44)/"results/44G27-guard"
F4="06d52dc75848102190a0e64f1205db0228e831e084e636481740b20429d12947"
NAMES=("Low","Jack","JackPlus","Guard","Recenter","Step","Shift","Minus","Smooth","SmoothShift","SmoothMinus","Fine","FineShift","FineMinus")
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
def guarded(x,z,low,prior):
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
    recentered=detail-(g*detail).sum(0)/g.sum()
    assert abs((g*recentered).sum(0)).max()/len(g)<1.e-10
    shift=lambda a:np.roll(a,len(g)//2,axis=0)
    parts=dict(Guard=g*detail,Recenter=g*recentered,Step=(~edge)[:,None]*detail,Shift=g*shift(detail),Minus=-g*detail)
    for key,a in (("Smooth",lo),("Fine",hi)):
        parts[key]=g*a;parts[key+"Shift"]=g*shift(a);parts[key+"Minus"]=-g*a
    assert tuple(parts)==NAMES[3:]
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
        if name in prior:assert prior[name][0]["out"]==row["out"]
        yield row,b,val
def data(k,h):
    old,registered=replay(k,h);j=0;clips=[]
    for m,x,z,low,a,it in F.data(k,h):
        saved={};clips.extend(a)
        for r,b,d in it:
            item=dict(**m,**r)
            assert old[j]=={u:str(v) for u,v in item.items()};j+=1
            if r["method"] in NAMES[:3]:saved[r["method"]]=(r,b,d)
        assert len(saved)==3
        yield m,x,z,low,a,guarded(x,z,low,saved)
    assert j==len(old) and [{u:str(v) for u,v in r.items()} for r in clips]==registered
def config(tag,k,h):
    code=L.origin(tag,"videos1",k,h)["code"]
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (D4.__file__,L.__file__,J.__file__,F.__file__,__file__)})
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f4=F4,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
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
            print("F5_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F5_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F5_LOCK",rec.sha(p/"verified.json"),flush=True)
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
                if row["method"] in NAMES[3:]:assert ref==metric["edge"]
                result.append(dict(**row,**m,**metric))
            print("F5_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==6*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F5_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
