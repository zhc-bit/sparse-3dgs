"""45F24 and 44G46. Project video innovations onto directions from independently matched real photographs."""
from unittest.mock import patch
from . import r44_manywarp as Y
from .r44_manywarp import G8,V,F,D4,L,J,E,O,X,W,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,A,KEYS,JACK,gradient
ROOT=rec.base(44)/"results/44G46-realchoice"
SIGN="6812ff837106dfca7e45b5f4c814cc40ab56f9eed459a8ae0ab0c3d6b02a5138"
F8=Y.F8
FACTORS=Y.FACTORS
NAMES=("Low","Jack","Shrink","Select","Smooth","Best","Choose","Shift","Reverse","Base","Equal","Remainder")
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)
def parent(k,h):
    l=rec.read(Y.dest("multi1",k,"lock")/"verified.json",SIGN)["request"]
    p=Y.dest("multi1",k,"pred");rec.match(p/"verified.json",l["pins"][k])
    q=rec.verify(p,l["config"][k])["request"]
    rows=H.U.table(p/"predictions.csv");logs=H.U.table(p/"sources.csv")
    assert q["commit"]=="2a0854fccdeb16ecce94b8bf18254e9e4c3db47a" and len(rows)==100 and len(logs)==10*int(k[-1])
    assert q["f16"]==h and q["code"]["r44_manywarp.py"]==rec.sha(Path(Y.__file__))
    return {(int(r["camera"]),r["method"]):r for r in rows},logs
def blocks(z,step=64):
    y,x=np.nonzero(z);cols=(z.shape[1]+step-1)//step
    index=(y//step)*cols+x//step
    return index,int(index.max())+1
def energy(a,b,cell,L):
    return np.bincount(cell,weights=np.einsum("ij,ij->i",a,b),minlength=L)
def project(signal,basis,cell,L):
    gain=np.zeros(L);coef=np.zeros(L);pick=np.full(L,-1,"i4")
    for j,(v,norm) in enumerate(basis):
        rhs=energy(v,signal,cell,L)
        ans=np.divide(rhs,norm,out=np.zeros_like(rhs),where=norm>1.e-20).clip(0.,1.)
        diff=(2.*rhs-ans*norm)*ans
        ok=diff>gain
        gain[ok]=diff[ok];coef[ok]=ans[ok];pick[ok]=j
    out=np.zeros_like(signal)
    for j,(v,_) in enumerate(basis):
        at=pick[cell]==j
        out[at]=v[at]*coef[cell[at],None]
    rem=signal-out
    before=energy(signal,signal,cell,L);after=energy(rem,rem,cell,L)
    assert np.isfinite(out).all() and np.allclose(before-after,gain,rtol=1.e-7,atol=1.e-7)
    assert np.all(energy(out,out,cell,L)<=before+1.e-7)
    return out,pick,coef,gain
def pairs(x,z,low,jack,samples,guide,r,ref,cached,union,counts,donors):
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
    t=transform(samples[0]);a=transform(samples[1]);b=transform(samples[2])
    assert np.max(abs(.5*(a+b)-t))<1.e-5
    best=transform(cached[1]);real=transform(selected)
    inc=t-best
    cell,L=blocks(z)
    overlap=counts>1
    basis=[]
    base=cached[1][z].astype("f8")
    for donor,valid in donors:
        accept=valid&overlap
        direction=np.zeros_like(inc)
        if accept.any():
            mat=(donor[accept]-base[accept])
            mat-=mat.mean(0)
            temp.fill(0.)
            p=np.zeros_like(z);p[z]=accept;temp[p]=mat
            den=smooth(p.astype("f8"))[p,None]
            assert (den>0.).all()
            direction[accept]=g[accept]*(smooth(temp)[p]/den)
        assert not direction[~overlap].any() and not direction[edge].any()
        basis.append((direction,energy(direction,direction,cell,L)))
    assert len(basis)==N
    # Permute only within equal coverage and boundary-distance strata.
    strata=counts*4+np.searchsorted([1.,16.**2,32.**2],dist)
    shifted=inc.copy()
    for s in np.unique(strata):
        ids=np.flatnonzero(strata==s)
        shifted[ids]=inc[np.roll(ids,len(ids)//2)]
    chosen,pick,coef,gain=project(inc,basis,cell,L)
    old=energy(inc,inc,cell,L);add=energy(chosen,chosen,cell,L)
    matched=inc*np.sqrt(np.divide(add,old,out=np.zeros_like(old),where=old>0.))[cell,None]
    assert np.allclose(energy(matched,matched,cell,L),add,atol=1.e-7)
    assert abs((inc**2).sum()-(shifted**2).sum())<1.e-6
    out=x.copy()
    aux=dict(union=union,overlap=overlap,base=jack+.10*(lowpart+best),cell=cell,size=L,
             basis=basis,pick=pick,chosen=chosen,energy=add)
    meta=dict(**info,valid=int(union.sum()),overlap=int(overlap.sum()),allwarp=B.sha(union),
            pixels=int(z.sum()),protected=int(edge.sum()),meanWeight=float(g.mean()),gate=B.sha(g),mask=B.sha(z),keep=B.sha(low[~z]),
            old=float(old.sum()),add=float(add.sum()),gain=float(gain.sum()),selected=int((pick>=0).sum()),
            options=int((np.bincount(cell,weights=overlap,minlength=L)>0).sum()),decision=B.sha(pick),amplitude=B.sha(coef))
    def variant(name,signal,b=None):
        if b is None:b=np.ascontiguousarray(np.clip(jack+.10*(lowpart+signal),0.,1.),dtype="f4")
        if name!="Low":assert np.array_equal(b[edge],jack[edge])
        out[z]=b
        assert b.dtype==np.float32 and np.isfinite(b).all() and (b>=0.).all() and (b<=1.).all()
        assert np.array_equal(out[~z],low[~z])
        item=dict(**meta,method=name,out=B.sha(out),term=B.sha(signal))
        if name in ref:
            assert all(str(item[k])==ref[name][k] for k in ("gate","mask","pixels","protected","out","keep","valid","allwarp"))
        return item,b,signal,aux
    zero=np.zeros_like(lowpart)
    yield variant("Low",zero,low[z]);yield variant("Jack",zero,jack)
    for name,data in (("Shrink",zero),("Select",real),("Smooth",t),("Best",best),("Choose",best+chosen),
        ("Shift",best+project(shifted,basis,cell,L)[0]),("Reverse",best+project(-inc,basis,cell,L)[0]),
        ("Base",best+project(-lowpart-best,basis,cell,L)[0]),("Equal",best+matched),("Remainder",t-chosen)):
        if name=="Best":refB=np.ascontiguousarray(np.clip(jack+.10*(lowpart+best),0.,1.),dtype="f4")
        entry=variant(name,data)
        if name in ("Choose","Shift","Reverse","Base"):assert np.array_equal(entry[1][~overlap],refB[~overlap])
        yield entry
def data(k,h):
    sc=k[:-1];s=F.prior(k);hist,prior=parent(k,h)
    cache=X.get(sc);src=rec.verify(cache[1][3])["request"]["source"]
    inp,meta=Q.read(sc,src)
    assert len(inp[2])==N and inp[3]==meta["train"]
    for i,idx,label,r,guide,samples,refs in Y.records(k,h,cache):
        cam,hw=cache[3][i]
        x,z,low=X.field(cache,i)
        assert int(r["pixels"])==int(z.sum()) and tuple(hw)==z.shape
        jack=F.base(k,i,x,z,low,idx,s)
        kt,ew=B.camera(cam,hw[1],hw[0]);et=Q.invert_unit(ew,meta["unit"])
        _,_,primary,m,inf=G8.warp(guide,r,z,low)
        donors=[];original=Y.local_warp
        def collect(*args):
            out=original(*args);donors.append((out[0][z].astype("f8"),out[1].copy()))
            return out
        with patch.object(Y,"local_warp",collect):
            stack,union,counts,a=Y.aggregate(guide,r,z,low,inp,kt,et,primary,m,inf)
        assert np.array_equal(counts,np.stack([q[1] for q in donors]).sum(0))
        info=dict(group=k,camera=idx,part=cam["part"],index=i,origin=label,angle=float(r["angle"]))
        entries=[dict(**info,**v) for v in a]
        assert [{k:str(v) for k,v in y.items()} for y in entries]==[q for q in prior if int(q["camera"])==idx]
        refs={rname:hist[idx,rname] for rname in Y.NAMES}
        yield info,x,z,low,entries,pairs(x,z,low,jack,samples,guide,r,refs,stack,union,counts,donors)
def config(tag,k,h):
    a,b=Y.check(h,k);cfg=a["config"][k]
    code=dict(cfg["code"]);code["r44_manywarp.py"]=rec.sha(Path(Y.__file__));code[Path(__file__).name]=rec.sha(Path(__file__))
    c=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip()
    return dict(f17=SIGN,tile=64,sourceDirections=True,f8=F8,f16=h,sigma=8.,width=32.,tag=tag,key=k,weights=.10,inputs=int(k[-1]),jack=JACK[k],code=code,commit=c,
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
            print("F24_VIEW",k,info["camera"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"sources.csv",allclips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","sources.csv")])
    assert valid(t,k)[0]==q
    print("F24_PRED",k,rec.sha(p/"verified.json"),flush=True)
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
    print("F24_LOCK",rec.sha(p/"verified.json"),flush=True)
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
        rec.put(p/"request.json",req);result=[];checks=[];interval=[]
        for info,x,z,low,a,it in data(k,cfg["f16"]):
            checks.extend(a);c,hw=cam[info["index"]]
            assert c["part"]==info["part"] and int(c["idx"])==info["camera"] and tuple(hw)==z.shape
            y=B.imgread(test/c["name"]).astype("f8")/255.;measure=L.region(z,low,y);edge=gradient(z,low,y)
            for r,b,d,aux in it:
                keep=aux["union"]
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
                if row["method"]=="Smooth":errS=err
                if row["method"]=="Best":errB=err
                if row["method"]=="Choose":
                    # A test-image upper reference, computed only after the four prediction locks.
                    v,pick,coef,gain=project(10.*(y[z]-aux["base"]),aux["basis"],aux["cell"],aux["size"])
                    oracle=np.clip(aux["base"]+.1*v,0.,1.).astype("f4")
                    p_oracle=float(measure(oracle,None,d,False)["psnr"])
                    oracleErr=((y[z]-oracle)**2).mean(-1)
                    share=(pick==aux["pick"])&(pick>=0)
                    for j,idx in enumerate((~aux["union"],aux["union"]&~aux["overlap"],aux["overlap"])):
                        if j<2:assert np.array_equal(errB[idx],err[idx]) and np.array_equal(errB[idx],oracleErr[idx])
                        interval.append(dict(**info,bin=j,n=int(idx.sum()),common=int(share.sum()),oracleBlocks=int((pick>=0).sum()),
                            totGain=float(gain.sum()),agreeGain=float(gain[share].sum()),best=errB[idx].sum(),video=errS[idx].sum(),
                            estimate=err[idx].sum(),oracle=oracleErr[idx].sum(),reference=p_oracle))
                assert abs(mapped+other-m["zero"])<1.e-6
                result.append(dict(**row,**m,**metric,videoDot=dot,videoNorm=power,mapSSE=mapped,outSSE=other))
            print("F24_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==10*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        assert len(interval)==30;rec.table(p/"support.csv",interval)
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv",p/"support.csv"])
    rec.verify(p,req);print("F24_SCORE",k,rec.sha(p/"verified.json"),flush=True)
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
