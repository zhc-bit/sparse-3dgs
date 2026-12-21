"""45F8 / 44G30. Source-only homographies as a control for low-frequency diffusion in uncovered pixels."""
from . import r44_decompose as D6
from . import r44_posecheck as F,r44_residualguard as R5
from .r44_posecheck import (D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,
    VROOT,KEYS,JACK,VIDEO,COMMIT,ROUTE,film,gradient)
ROOT=rec.base(44)/"results/44G30-warp"
F4="06d52dc75848102190a0e64f1205db0228e831e084e636481740b20429d12947"
F5="1428b2c9462be411b22492602eef2fcf1e33965f52713c821ef32a8ca5dc6d7a"
F6="6423a71ffdeb108f56e0a5afeade50465ad49f92be884a4402bf486a7d6ea3d7"
F7="f5697ca175394f679cf7ba22c8afbc4ed6264023c525c7075beeff995a211cb6"
NAMES=("Low","Jack","Shrink","First","Rotation","Plane","Select","Equal","Hybrid","Smooth","SmoothS1","SmoothS2")
FACTORS=(0.,.5,1.,2.,4.)
def warp(guide,r,z,low):
    h,w,l,b,a,c=[int(r[m]) for m in ("H","W","left","top","width","height")]
    assert (h,w)==z.shape
    first=cv2.resize(guide["rgb"][0,b:b+c,l:l+a].astype("f4")/255.,(w,h),interpolation=cv2.INTER_LINEAR)
    ks,kt=guide["K"][[0,15]].astype("f8")
    es,et=guide["E"][[0,15]].astype("f8")
    assert np.allclose(es[3],[0.,0.,0.,1.]) and np.allclose(et[3],es[3])
    rot=es[:3,:3]@et[:3,:3].T
    trans=es[:3,3]-rot@et[:3,3]
    depth=et[2,3];assert depth>1.e-3
    def mat(f):
        q=rot.copy()
        if f:q[:,2]+=trans/(depth*f)
        return ks@q@np.linalg.inv(kt)
    def coords(y,x,f):
        H=mat(f)
        u=H[0,0]*x+H[0,1]*y+H[0,2]
        v=H[1,0]*x+H[1,1]*y+H[1,2]
        d=H[2,0]*x+H[2,1]*y+H[2,2]
        u/=np.maximum(d,1.e-8);v/=np.maximum(d,1.e-8)
        mask=(d>1.e-8)&(u>=0.)&(u<=w-1)&(v>=0.)&(v<=h-1)
        img=cv2.remap(first,np.where(mask,u,-1.).astype("f4"),np.where(mask,v,-1.).astype("f4"),cv2.INTER_LINEAR)
        return mask,img
    yy,xx=np.mgrid[0:h:8,0:w:8];ok=~z[::8,::8]
    costs=[];assert ok.any()
    for f in FACTORS:
        flag,v=coords(yy,xx,f);diff=abs(v-low[::8,::8]).mean(-1)
        costs.append(float(np.where(flag,diff,.25)[ok].astype("f8").mean()))
        if f:
            uv=np.column_stack([xx.ravel(),yy.ravel(),np.ones(xx.size)])
            world=(uv@np.linalg.inv(kt).T*(f*depth)-et[:3,3])@et[:3,:3]
            dst=(world@es[:3,:3].T+es[:3,3])@ks.T
            assert np.allclose(dst,uv@mat(f).T*(f*depth),rtol=1.e-9,atol=1.e-6)
    best=FACTORS[int(np.argmin(costs))]
    def image(f):
        v=low.copy();mask=np.zeros_like(z)
        for y0 in range(0,h,128):
            yy,xx=np.mgrid[y0:min(h,y0+128),:w];o,d=coords(yy,xx,f)
            rows=slice(y0,y0+len(o));v[rows][o]=d[o];mask[rows]=o
        assert np.array_equal(v[~mask],low[~mask])
        return v,mask[z]
    selected,keep=image(best)
    info=dict(factor=best,plane=depth,mapped=int(keep.sum()),maskwarp=B.sha(keep),first=B.sha(first),
        **{f"cost{i}":x for i,x in enumerate(costs)})
    return first,image,selected,keep,info
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)

def pairs(x,z,low,jack,samples,guide,r,ref):
    first,image,selected,mapped_ok,info=warp(guide,r,z,low)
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
    for meth,f in (("Rotation",0.),("Plane",1.)):
        y,a=image(f)
        if info["factor"]==f:assert np.array_equal(y,selected) and np.array_equal(a,mapped_ok)
        yield emit(meth,y)
    yield emit("Select",selected)
    goal=transform(samples[0]);den=float((goal**2).sum()/3.)
    change=transform(selected);power=float((change**2).sum()/3.)
    assert den>0 and power>0
    eq=variant("Equal","Equal",0,target,change,den,math.sqrt(den/power))
    assert abs(eq[0]["power"]-den)<1.e-8*max(1.,den)
    yield eq
    mix=selected.copy();mix[z]=np.where(mapped_ok[:,None],selected[z],samples[0][z])
    yield emit("Hybrid",mix)
    for seed,suffix,a in zip((0,*E.SEEDS),("","S1","S2"),samples):
        g0=transform(a)
        yield variant("Smooth"+suffix,"Smooth",seed,target,g0,float((g0**2).sum()/3.),1.)
def data(k,h):
    d=D6.dest("terms1",k,"lock");rec.match(d/"verified.json",F6)
    r6=rec.verify(d)["request"];prev=D6.dest("terms1",k,"pred")
    rec.match(prev/"verified.json",r6["pins"][k]);cfg6=rec.verify(prev,r6["config"][k])["request"]
    assert cfg6["video"]==h and cfg6["f4"]==F4 and cfg6["f5"]==F5
    for f,v in cfg6["code"].items():rec.match(Path(__file__).parent/f,v)
    ref=H.U.table(prev/"predictions.csv");reg=H.U.table(prev/"clips.csv")
    assert len(ref)==84 and len(reg)==12
    from . import r44_posecontrols as D7
    prev7=D7.dest("poses2",k,"pred")
    pins7=rec.read(D7.dest("poses2",k,"lock")/"verified.json",F7)["request"]["config"]
    rec.match(prev7/"verified.json",rec.read(D7.dest("poses2",k,"lock")/"verified.json",F7)["request"]["pins"][k])
    rec.verify(prev7,pins7[k]);assert pins7[k]["video"]==h
    rows7=H.U.table(prev7/"predictions.csv");assert len(rows7)==252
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
        refs={u["method"]:u for u in rows7 if int(u["camera"])==idx and u["method"] in NAMES}
        assert set(refs)=={"Low","Jack","Shrink","Smooth","SmoothS1","SmoothS2"}
        for label in ("Low","Jack","Shrink","Smooth"):assert refs[label]["out"]==anchor[label]["out"]
        guide=P.load(p/f"guide{i}.npz")
        assert B.sha(guide["rgb"])==r["full"]
        yield meta,x,z,low,sources[idx],pairs(x,z,low,jack,frames[idx],guide,r,refs)
def config(tag,k,h):
    code=L.origin(tag,"videos1",k,h)["code"]
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (D4.__file__,L.__file__,J.__file__,F.__file__,R5.__file__,D6.__file__,__file__)})
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f7=F7,factors=list(FACTORS),f4=F4,f5=F5,f6=F6,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),video=h,jack=JACK[k],code=code,commit=c,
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
        assert len({x["maskwarp"] for x in r})==1 and len({x["factor"] for x in r})==1
        assert [int(x["seed"]) for x in r[-3:]]==[0,*E.SEEDS]
        for x in s:assert doc["clips"][str(j)+"-"+x["seed"]+"-Extend"]==x["pin"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_,_ in it)
            print("F8_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert valid(t,k)[0]==q
    print("F8_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F8_LOCK",rec.sha(p/"verified.json"),flush=True)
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
            print("F8_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==6*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F8_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
