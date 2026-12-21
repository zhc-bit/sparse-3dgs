"""46V2. Factor the movement endpoint and use of rematched displacement, with one shared sensor snapshot."""
from . import r46_ethpredict as P
from .r46_ethpredict import Path,TemporaryDirectory,patch,sys,time,json,os,np,torch,cv2,I,C,D,V,k,rec
from contextlib import ExitStack
ARMS=("C0","C1","M0","M1")
SRC="bda985aa33350a67c45bd65e92d90e4c014123979429c4ba0dc70367aa3bed77"
SCENE="pipes"
ROOT=rec.checked(rec.base(46)/"results/46V2-factor/v1/pipes")
META=P.metadata
def qmeta(q):
    r=META(q,"unit",SRC)
    r["code"]["r46_ethfactor.py"]=rec.sha(Path(__file__))
    assert r["code"]["r46_ethpredict.py"]=="10eb625bd8a3ca4967057495d4858788673ed92cf98336b3b092ce36ba8ed6aa"
    return r
def front():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    d,q,cam,e,names=P.inputs(SCENE,SRC)
    r=qmeta(q)
    a=ROOT/"front";rec.put(a/"request.json",r)
    if not (a/"verified.json").exists():
        s=time.monotonic()
        model,api,_=k.setup();net=k.getnet()
        k.reset39();torch.cuda.reset_peak_memory_stats()
        _,trip,signs=k.read_inputs(d/"unit.json")
        with TemporaryDirectory(prefix="derive-",dir=a) as tmp:
            work=rec.checked(Path(tmp))
            w,stats,peak=V.estimate(trip,api,model,net,None,work)
            motion=k.movement(w,"K",work,r)
            files=[a/"request.json"]
            for f in ("sensors.csv","matches.csv","intrinsics.json"):
                if not (a/f).exists():os.link(work/f,a/f)
                rec.match(a/f,rec.sha(work/f));files.append(a/f)
            for f,bank in (("front.npz",w),("motion.npz",motion)):
                P.archive(a/f,**bank)
                with np.load(a/f,allow_pickle=False) as b:
                    assert set(b)==set(bank) and all(np.array_equal(b[key],v) for key,v in bank.items())
                files.append(a/f)
            rec.seal(a,r,files,summary=stats,peak=peak,inputs=signs,times=time.monotonic()-s,
                raw={key:k.rawsha(v) for key,v in w.items()},moved={key:k.rawsha(v) for key,v in motion.items()})
    rec.verify(a,r)
    print("V2_FRONT",I.src(a),flush=True)
def data(pin):
    d,q,*_=P.inputs(SCENE,SRC)
    r=qmeta(q);a=ROOT/"front";rec.match(a/"verified.json",pin)
    v=rec.verify(a,r)
    with np.load(a/"front.npz",allow_pickle=False) as f:w=dict(f)
    with np.load(a/"motion.npz",allow_pickle=False) as f:m=dict(f)
    assert {key:k.rawsha(x) for key,x in w.items()}==v["raw"]
    assert {key:k.rawsha(x) for key,x in m.items()}==v["moved"]
    return r,a,v,w,m
def fingerprint(r,pin,key):
    return dict(r,variant=key,front=pin,moved=key.startswith("M"),apply=key.endswith("1"))
def predict(key,pin):
    assert key in ARMS
    r,a,v,w,m=data(pin)
    req=fingerprint(r,pin,key)
    info={};solve=k.refine39
    start=m["z"] if req["moved"] else w["center"]
    def use(trip,api,model,net,mask,d):
        assert mask is None and trip[3]==v["inputs"]["rgb"]
        for f in ("intrinsics.json","sensors.csv","matches.csv"):
            os.link(a/f,d/f)
        return w,v["summary"],0
    def movement(*args):
        k.precise();k.reset39()
        return dict(m,z=start)
    def handle(*args):
        new,y,mask,counts=solve(*args)
        raw=k.T(start)
        assert torch.equal(raw,k.T(args[2]["z"])) and not info
        take=new if req["apply"] else raw
        info.update(y=k.rawsha(k.arr(y)),mask=k.rawsha(k.arr(mask)),solution=k.rawsha(k.arr(new)),initial=k.rawsha(start),
            used=k.rawsha(k.arr(take)),difference=float((new-raw).abs().max()))
        return take,y,mask,counts
    scene=ROOT/key
    with ExitStack() as ctx:
        for mod,method,fx in [(P,"path",lambda *a:scene),(P,"metadata",lambda *a:req),
          (k,"setup",lambda:(None,None,None)),(k,"getnet",lambda:None),
          (V,"estimate",use),(k,"movement",movement),(k,"refine39",handle)]:
            ctx.enter_context(patch.object(mod,method,fx))
        P.infer(SCENE,"unit",SRC)
    result=rec.verify(scene,req)
    assert result["inputs"]==v["inputs"] and {key:k.rawsha(x) for key,x in w.items()}==v["raw"]
    audit=scene/"control"
    if info:
        assert info["used"]==info["solution" if req["apply"] else "initial"]
        rec.put(audit/"facts.json",info)
        rec.seal(audit,dict(model=I.src(scene),variant=key,front=pin),[audit/"facts.json"])
    rec.verify(audit,dict(model=I.src(scene),variant=key,front=pin))
    print("V2_MODEL",key,I.src(scene),I.src(audit),flush=True)
def lock(pin,pins):
    assert len(pins)==8 and len(set(pins))==8
    r,a,v,w,m=data(pin);d,q,_,_,names=P.inputs(SCENE,SRC)
    sigs=dict(zip(ARMS,pins[::2]));controls=dict(zip(ARMS,pins[1::2]));facts={}
    for key in ARMS:
        p=ROOT/key;proof=p/"control"
        rec.match(p/"verified.json",sigs[key]);rec.match(proof/"verified.json",controls[key])
        req=fingerprint(r,pin,key)
        state=rec.verify(p,req)
        assert state["inputs"]==v["inputs"] and [x["name"] for x in state["views"]]==names
        rec.verify(proof,dict(model=sigs[key],variant=key,front=pin))
        f=facts[key]=rec.read(proof/"facts.json")
        assert f["initial"]==k.rawsha(m["z"] if req["moved"] else w["center"])
        assert f["difference"]>0. and f["used"]==f["solution" if req["apply"] else "initial"]
        with np.load(p/"stages.npz",allow_pickle=False) as z:
            assert k.rawsha(z["move"])==f["initial"] and k.rawsha(z["refined"])==f["used"]
    for k0,k1 in [("C0","C1"),("M0","M1")]:
        for val in ("initial","mask","y"):
            assert facts[k0][val]==facts[k1][val],(k0,k1,val)
        print("V2_CHECK",k0,k1,facts[k0]["solution"]==facts[k1]["solution"],flush=True)
    assert facts["C0"]["initial"]!=facts["M0"]["initial"]
    out=ROOT/"lock";req=dict(scene=SCENE,input=SRC,front=pin,pins=sigs,controls=controls,views=names)
    rec.put(out/"request.json",req);rec.put(out/"audit.json",facts)
    rec.seal(out,req,[out/"request.json",out/"audit.json"]);rec.verify(out,req)
    print("V2_LOCK",I.src(out),flush=True)
if __name__=="__main__":
    assert __debug__
    what,*args=sys.argv[1:]
    if what=="front":front()
    elif what=="lock":lock(args[0],args[1:])
    else:predict(what,*args)
