"""46V5. Factor an out-of-frame guard, common attenuation and exactly matched per-source displacement energies."""
from . import r46_ethfactor as F,r46_sourcegate as G
from .r46_ethfactor import P,I,SCENE,SRC,k,rec,sys,Path,torch,cv2,np,ExitStack,patch
ARMS=("Balance","Slow","Protect","Same","Rotate")
V4=rec.checked(rec.base(46)/"results/46V4-gate/g1/pipes")
V4LOCK="89da6127f924cf9a463b43272d31297a9817d746ecc1fb0878ad5964b0611c64"
def build(w,m):
    c=w["center"];u=m["z"]
    f=G.project(w)[0]>0
    assert u.dtype==c.dtype==np.float32 and f.shape==c.shape==u.shape==(3,504,672)
    a=u.astype("f8")-c
    e=lambda t:((t*t).sum((1,2),keepdims=True))
    orig=e(a);value=e(a*f)
    assert np.all(orig>=value) and np.all(value>0)
    alpha=np.sqrt(value/orig)
    beta=.85
    cfg={"Balance":alpha,"Slow":beta,"Protect":f*beta,"Same":alpha*beta,"Rotate":np.roll(f,336,axis=2)*beta}
    assert tuple(cfg)==ARMS
    out={};rows=[]
    for key,t in cfg.items():
        coef=np.broadcast_to(t,c.shape)
        z=out[key]=(c+a*coef).astype("f4")
        assert np.all(z>0.) and np.isfinite(z).all()
        for i in range(3):
            change=z[i].astype("f8")-c[i]
            rows.append(dict(arm=key,source=i,inside=int(f[i].sum()),alpha=float(alpha[i,0,0]),beta=beta,
                mean=float(coef[i].mean()),nonzero=int((coef[i]>0).sum()),different=int((change!=0).sum()),
                l2=float((change*change).sum()),original=float(orig[i,0,0]),frameL2=float(value[i,0,0]),
                start=k.rawsha(z[i]),gate=k.rawsha(coef[i])))
    energy=lambda key:e(out[key].astype("f8")-c)
    for key,expect in (("Balance",value),("Slow",beta**2*orig),("Protect",beta**2*value),("Same",beta**2*value)):
        # A constant plane can round every 0.85*dz in the same direction. Bound the norm via the half-ulp envelope.
        np.testing.assert_allclose(e(a*cfg[key]),expect,rtol=2.e-12,atol=1.e-12)
        budget=np.sqrt(e(np.spacing(out[key]).astype("f8")*.5))
        assert np.all(abs(np.sqrt(energy(key))-np.sqrt(expect))<=budget+1.e-10)
    np.testing.assert_allclose(energy("Protect"),energy("Same"),rtol=2.e-4,atol=1.e-8)
    assert np.array_equal((cfg["Rotate"]>0).sum((1,2)),f.sum((1,2)))
    assert np.array_equal(np.where(f,u,c)[~f],c[~f])
    return out,rows,dict(frame=f,alpha=alpha,baseline=np.where(f,u,c))
FRONT="e2d1cef354638a781d048fc416f18d4a27c1db55c5f804859104dc2cb2ce94c0"
PREV="a8494560df85fb45b92807a35fa186b3b809e94200c89ecf766ec4ecd4fdaa84"
ROOT=rec.checked(rec.base(46)/"results/46V5-protect/g1/pipes")
V2=F.ROOT
def data():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    r,d,v,w,m=F.data(FRONT)
    assert r["code"]["r46_ethfactor.py"]=="ffa80e5c08f8d302d57d6d28fbefeda154ad816b79e0a5e17a1701f11ae7a18b"
    old=rec.read(V2/"lock/verified.json",PREV)["request"]
    rec.verify(V2/"lock",old)
    assert old["front"]==FRONT and old["input"]==SRC and old["scene"]==SCENE
    r["code"].update({Path(f).name:rec.sha(Path(f).resolve()) for f in (G.__file__,__file__)})
    v4=rec.read(V4/"lock/verified.json",V4LOCK)["request"]
    rec.verify(V4/"lock",v4)
    assert v4["front"]==FRONT and v4["base"]==PREV and v4["views"]==old["views"]
    for key in ("pins","controls"):old[key]["Frame"]=v4[key]["Frame"]
    return r,d,v,w,m,old
def prep():
    r,d,v,w,m,old=data()
    t=ROOT/"map";req=dict(front=FRONT,base=PREV,arms=list(ARMS),src=SRC,code=r["code"])
    rec.put(t/"request.json",req)
    starts,rows,maps=build(w,m)
    rec.match(V4/"Frame/verified.json",old["pins"]["Frame"])
    r0=rec.verify(V4/"Frame")
    assert r0["inputs"]==v["inputs"]
    with np.load(V4/"Frame/stages.npz",allow_pickle=False) as f:assert np.array_equal(f["move"],maps["baseline"])
    assert len({k.rawsha(q) for q in starts.values()})==len(ARMS)
    assert all(len(x)==3 for x in starts.values())
    rec.table(t/"gates.csv",rows);P.archive(t/"observed.npz",**maps);P.archive(t/"starts.npz",**starts)
    rec.seal(t,req,[t/f for f in ("request.json","gates.csv","observed.npz","starts.npz")],
        inputs=v["inputs"],initial={key:k.rawsha(t) for key,t in starts.items()})
    rec.verify(t,req)
    for b in rows:
        if b["arm"]=="Protect":print("V5_GATE",b["source"],b["inside"],round(b["alpha"],8),b["nonzero"],round(b["l2"]/b["original"],5))
    print("V5_MAP",I.src(t),flush=True)
def load(pin):
    r,d,v,w,m,old=data()
    t=ROOT/"map"
    rec.match(t/"verified.json",pin)
    q=rec.verify(t,dict(front=FRONT,base=PREV,arms=list(ARMS),src=SRC,code=r["code"]))
    assert v["inputs"]==q["inputs"] and set(q["initial"])==set(ARMS)
    with np.load(t/"starts.npz",allow_pickle=False) as h:starts=dict(h)
    assert {key:k.rawsha(x) for key,x in starts.items()}==q["initial"]
    return r,d,v,w,m,old,starts
def req(r,key,pin):
    return dict(r,variant=key,front=FRONT,apply=True,moved=True,gate=pin)
def one(key,pin):
    assert key in ARMS
    r,d,v,w,m,old,starts=load(pin)
    rec.put(ROOT/key/"request.json",req(r,key,pin))
    new=dict(m,z=starts[key])
    with ExitStack() as ctx:
        for key0,x in [("ROOT",ROOT),("ARMS",ARMS),("data",lambda _: (r,d,v,w,new)),
                       ("fingerprint",lambda r,h,a:req(r,a,pin))]:
            ctx.enter_context(patch.object(F,key0,x))
        F.predict(key,FRONT)
    assert k.rawsha(m["z"])==v["moved"]["z"]
    model=ROOT/key
    result=rec.verify(model,req(r,key,pin));assert result["inputs"]==v["inputs"]
    sub=model/"control";rec.verify(sub,dict(model=I.src(model),variant=key,front=FRONT))
    fact=rec.read(sub/"facts.json")
    assert fact["initial"]==k.rawsha(new["z"]) and fact["solution"]==fact["used"]
    print("V5_MODEL",key,I.src(model),I.src(sub),flush=True)
def lock(pin,args):
    r,d,v,w,m,old,starts=load(pin)
    assert len(args)==len(set(args))==2*len(ARMS)
    keys=["C1","M1","Frame",*ARMS]
    models=dict(zip(ARMS,args[::2]));tests=dict(zip(ARMS,args[1::2]));audit={}
    for a in ("C1","M1","Frame"):
        models[a]=old["pins"][a];tests[a]=old["controls"][a]
    s,_,check=build(w,m)
    for a in ARMS:assert np.array_equal(s[a],starts[a])
    for a in keys:
        state=(ROOT if a in ARMS else V4 if a=="Frame" else V2)/a
        rec.match(state/"verified.json",models[a])
        proof=state/"control"
        rec.match(proof/"verified.json",tests[a])
        meta=rec.verify(state)
        assert meta["inputs"]==v["inputs"] and [t["name"] for t in meta["views"]]==old["views"]
        if a in ARMS:assert meta["request"]==req(r,a,pin)
        else:assert meta["request"]["apply"] and meta["request"]["front"]==FRONT
        rec.verify(proof,dict(model=models[a],variant=a,front=FRONT))
        info=audit[a]=rec.read(proof/"facts.json")
        z=starts[a] if a in ARMS else w["center"] if a=="C1" else m["z"] if a=="M1" else check["baseline"]
        assert info["initial"]==k.rawsha(z) and info["solution"]==info["used"] and info["difference"]>0
        with np.load(state/"stages.npz",allow_pickle=False) as f:
            assert np.array_equal(f["center"],w["center"]) and np.array_equal(f["move"],z)
            assert k.rawsha(f["refined"])==info["used"]
    assert len({x["initial"] for x in audit.values()})==len(keys)
    t=ROOT/"lock";u=dict(scene=SCENE,input=SRC,pins=models,controls=tests,views=old["views"],front=FRONT,base=PREV,v4=V4LOCK,gate=pin)
    rec.put(t/"request.json",u);rec.put(t/"audit.json",audit)
    rec.seal(t,u,[t/"request.json",t/"audit.json"]);rec.verify(t,u)
    print("V5_LOCK",I.src(t),flush=True)
if __name__=="__main__":
    assert __debug__
    job,*args=sys.argv[1:]
    if job=="prep":prep()
    elif job=="lock":lock(args[0],args[1:])
    else:one(job,*args)
