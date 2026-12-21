"""45F17 / 44G39. All-source colour controls on paired Mip endpoints. No test photos before group seal."""
from . import r44_fillcheck as R
from .r44_fillcheck import G8,V,F,D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,KEYS,JACK,gradient
ROOT=rec.base(44)/"results/44G39-multi"
F8=R.F8
FACTORS=G8.FACTORS
NAMES=("Low","Jack","Shrink","First","Select","Smooth","Mean","Best","Local","Mix")
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)
def check(h,key):
    l=rec.read(R.dest("pairs1",key,"lock")/"verified.json",h)["request"]
    assert set(l["pins"])==set(l["config"])==set(KEYS)
    q=l["config"][key];assert q["code"]["r44_fillcheck.py"]==rec.sha(Path(R.__file__)) and q["f8"]==F8
    d=rec.read(G8.dest("warp3",key,"lock")/"verified.json",F8)["request"]
    a=d["config"][key]
    assert a["code"]["r44_plainwarp.py"]==q["code"]["r44_plainwarp.py"]==rec.sha(Path(G8.__file__))
    assert a["inputs"]==q["inputs"]==int(key[-1])
    assert all(a[f]==q[f] for f in ("weights","sigma","width","jack","seed","modes"))
    return l,d
def previous(h,k):
    l,d=check(h,k)
    p=R.dest("pairs1",k,"pred");rec.match(p/"verified.json",l["pins"][k]);rec.verify(p,l["config"][k])
    x=G8.dest("warp3",k,"pred");rec.match(x/"verified.json",d["pins"][k]);rec.verify(x,d["config"][k])
    rows=H.U.table(p/"predictions.csv")+H.U.table(x/"predictions.csv")
    tab={(int(z["camera"]),z["method"]):z for z in rows}
    assert len(rows)==len(tab)==120
    return l["config"][k]["video"],d["config"][k]["video"],tab
def records(k,h,cache):
    sc=k[:-1];added,orig,tab=previous(h,k);past,cur=R.film(k,added);old=F.film(k,orig)
    ids=set()
    for label,v in (("E1",past),("Add",cur),("F8",old)):
        q=v["request"];p=P.root(sc,q["tag"]);rec.match(p/"verified.json",q["pin"])
        cfg=rec.verify(p)["request"]
        assert cfg==rec.read(p/"request.json") and cfg["scene"]==sc and cfg["inputs"]==N
        assert cfg["canvas"]==V.CANVAS[k] and cfg["condition"]==X.PINS[k]
        for name,sig in cfg["code"].items():rec.match(Path(__file__).parent/name,sig)
        index=H.U.table(p/"selected.csv")
        assert [int(u["idx"]) for u in index]==cfg["targets"]
        for row in index:
            i=int(row["index"]);idx=int(row["idx"]);cam,hw=cache[3][i]
            assert i not in ids and int(cam["idx"])==idx and cam["part"]==row["part"]
            ids.add(i)
            guide=P.load(p/f"guide{i}.npz");t=guide["rgb"]
            assert t.shape==(20,576,1024,3) and guide["grid"][15]==1. and guide["grid"][-1]==1.25
            assert all(B.sha(img)==row[key] for img,key in ((t,"full"),(t[:16],"prefix"),(t[0],"first"),(t[15],"target")))
            if label=="F8":a,log=F.clips(k,v,row,t)
            else:a,log=R.clips(k,v,row,t,label=="Add")
            assert len(log)==2 and all(x.shape[:2]==tuple(hw) for x in a)
            targets={name:tab[idx,name] for name in NAMES[:6]}
            yield i,idx,label,row,guide,a,targets
    assert ids==set(range(10))
def local_warp(guide,r,z,low):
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
    flag,rgb=coords(yy,xx,best)
    penalty=np.where(flag,abs(rgb-low[::8,::8]).mean(-1),.25).astype("f8")
    prior=min(costs)
    assert abs(prior-float(penalty[ok].mean()))<1.e-9
    # Convolve on the 8-pixel camera grid. Zeros outside of the image carry no observation.
    def blur(u):return cv2.GaussianBlur(u,(129,129),16.,borderType=cv2.BORDER_CONSTANT)
    conf=(blur(penalty*ok)+.1*prior)/(blur(ok.astype("f8"))+.1)
    ry,rx=np.nonzero(z);y=ry*.125;x=rx*.125
    sy,sx=conf.shape;iy,ix=ry//8,rx//8;ny,nx=np.minimum(iy+1,sy-1),np.minimum(ix+1,sx-1)
    a,b=y-iy,x-ix
    value=(1.-a)*((1.-b)*conf[iy,ix]+b*conf[iy,nx])+a*((1.-b)*conf[ny,ix]+b*conf[ny,nx])
    assert np.isfinite(value).all() and (value>=0.).all() and (value<=1.0000001).all()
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
    return selected,keep,prior,value,info

def aggregate(guide,r,z,low,inp,kt,et,primary,primary_ok,info):
    cams,e,photos,_=inp;h,w=z.shape
    ks=np.array([Q.cal.resize(ki,img.shape[:2],(h,w)) for ki,img in zip(cams,photos)])
    ref=int(r["ref"]);assert len(photos)==N and ref<N
    assert np.allclose(et,guide["E"][15]) and np.allclose(kt,guide["K"][15])
    base=low[z];count=np.zeros(len(base),"i4");tot=np.zeros(base.shape,"f8")
    weight=tot.copy();weighted=tot.copy();best=base.copy();cost=np.full(len(base),np.inf)
    rows=[]
    for i,img in enumerate(photos):
        source=img.copy() if img.shape[:2]==(h,w) else cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
        canvas,box=V.shrink(source,h,w)
        assert tuple(box)==tuple(int(r[f]) for f in ("left","top","width","height"))
        v=dict(rgb=canvas[None],K=guide["K"].copy(),E=guide["E"].copy())
        v["K"][0]=ks[i];v["E"][0]=e[i]
        y,ok,risk,local,meta=local_warp(v,r,z,low)
        if i==ref:
            assert B.sha(img)==r["source_image"] and B.sha(canvas)==r["first"] and np.array_equal(canvas,guide["rgb"][0])
            assert all(np.array_equal(guide[f][0],v[f][0]) for f in ("K","E"))
            assert np.array_equal(y,primary) and np.array_equal(ok,primary_ok) and meta==info
        raw=y[z].astype("f8")
        count+=ok;tot[ok]+=raw[ok]
        alpha=ok[:,None]/(local[:,None]+.03)**2
        weight+=alpha;weighted+=alpha*raw
        take=ok&(risk<cost);cost[take]=risk;best[take]=raw[take]
        rows.append(dict(source=i,ref=int(i==ref),pixels=len(ok),risk=risk,
            local=float(local.mean()),estimate=B.sha(local),shot=B.sha(y),**meta))
    union=count>0
    assert np.all(union|~primary_ok) and np.array_equal(union,np.isfinite(cost)) and np.array_equal(weight[:,0]>0,union)
    mean=base.copy();avg=base.copy()
    mean[union]=tot[union]/count[union,None];avg[union]=weighted[union]/weight[union]
    result=[]
    for b in (mean,best,avg):
        y=low.copy();y[z]=b
        assert np.isfinite(y).all() and np.array_equal(b[~union],base[~union]) and y.min()>=0. and y.max()<=1.
        result.append(y)
    return result,union,count,rows
def pairs(x,z,low,jack,samples,guide,r,ref,cached,union,counts):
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
        item=dict(**info,valid=int(union.sum()),overlap=int((counts>1).sum()),allwarp=B.sha(union),method=method,kind=kind,seed=seed,donor=donor,scale=scale,power=power,goal=den,
            pixels=len(b),protected=int(edge.sum()),meanWeight=float(g.mean()),gate=gate,
            mask=mask,out=B.sha(img),keep=keep,term=B.sha(video))
        if method in ref:
            assert all(str(item[k])==ref[method][k] for k in ("gate","mask","pixels","protected","out","keep"))
        return item,b,video,union
    zero=np.zeros_like(lowpart)
    for name,b in (("Low",low[z]),("Jack",jack),("Shrink",None)):
        yield variant(name,name,-1,-1,zero,0.,1.,b)
    def emit(name,img):
        change=transform(img);norm=float((change**2).sum()/3.)
        return variant(name,name,0 if name=="Smooth" else -1,target,change,norm,1.)
    yield emit("First",first)
    yield emit("Select",selected)
    yield emit("Smooth",samples[0])
    for name,img in zip(("Mean","Best","Local"),cached):yield emit(name,img)
    mix=cached[2].copy();mix[z]=np.where(union[:,None],mix[z],samples[0][z])
    yield emit("Mix",mix)
def data(k,h):
    sc=k[:-1];s=F.prior(k)
    cache=X.get(sc);src=rec.verify(cache[1][3])["request"]["source"]
    inp,meta=Q.read(sc,src)
    assert len(inp[2])==N and inp[3]==meta["train"]
    for i,idx,label,r,guide,samples,refs in records(k,h,cache):
        cam,hw=cache[3][i]
        x,z,low=X.field(cache,i)
        assert int(r["pixels"])==int(z.sum()) and tuple(hw)==z.shape
        jack=F.base(k,i,x,z,low,idx,s)
        kt,ew=B.camera(cam,hw[1],hw[0]);et=Q.invert_unit(ew,meta["unit"])
        _,_,primary,m,inf=G8.warp(guide,r,z,low)
        stack,union,counts,a=aggregate(guide,r,z,low,inp,kt,et,primary,m,inf)
        info=dict(group=k,camera=idx,part=cam["part"],index=i,origin=label,angle=float(r["angle"]))
        yield info,x,z,low,[dict(**info,**v) for v in a],pairs(x,z,low,jack,samples,guide,r,refs,stack,union,counts)
def config(tag,k,h):
    a,b=check(h,k);cfg=a["config"][k]
    code=dict(cfg["code"]);code[Path(__file__).name]=rec.sha(Path(__file__))
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f8=F8,f16=h,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),jack=JACK[k],code=code,commit=c,
        methods=list(NAMES),targets=cfg["targets"]+b["config"][k]["targets"],factors=list(FACTORS),blur=16.,reserve=.1,floor=.03)
def valid(t,k,pin=None):
    p=dest(t,k,"pred")
    if pin:rec.match(p/"verified.json",pin)
    q=rec.verify(p)["request"];assert q==config(t,k,q["f16"])==rec.read(p/"request.json")
    a=H.U.table(p/"predictions.csv");b=H.U.table(p/"sources.csv")
    assert len(a)==10*len(NAMES) and len(b)==10*q["inputs"]
    assert all(x["group"]==k for x in a+b)
    for j in q["targets"]:
        r=[x for x in a if int(x["camera"])==j];s=[x for x in b if int(x["camera"])==j]
        assert [x["method"] for x in r]==list(NAMES) and [int(x["source"]) for x in s]==list(range(q["inputs"]))
        for f in ("pixels","mask","keep","gate","protected","index","meanWeight","maskwarp","factor","allwarp","valid","overlap"):
            assert len({x[f] for x in r})==1
        assert int(r[0]["valid"])>=int(r[0]["mapped"])
        ref,=[x for x in s if x["ref"]=="1"]
        assert ref["factor"]==r[0]["factor"] and ref["maskwarp"]==r[0]["maskwarp"]
    return q,a,b
def pred(t,k,h):
    p=dest(t,k,"pred");q=config(t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];allclips=[]
        for info,x,z,low,a,it in data(k,h):
            allclips.extend(a)
            rows.extend(dict(**info,**r) for r,_,_,_ in it)
            print("F17_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"sources.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","sources.csv")])
    assert valid(t,k)[0]==q
    print("F17_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F17_LOCK",rec.sha(p/"verified.json"),flush=True)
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
        for info,x,z,low,a,it in data(k,cfg["f16"]):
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
            print("F17_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==10*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F17_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
