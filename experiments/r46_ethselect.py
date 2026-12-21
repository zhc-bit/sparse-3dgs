"""46V4. The same V2 source controls and post-movement rematching with source-only selection."""
from . import r46_ethfactor as F,r46_sourcegate as G
from .r46_ethfactor import P,I,SCENE,SRC,k,rec,sys,Path,torch,cv2,np,ExitStack,patch
from .r46_sourcegate import ARMS
FRONT="e2d1cef354638a781d048fc416f18d4a27c1db55c5f804859104dc2cb2ce94c0"
PREV="a8494560df85fb45b92807a35fa186b3b809e94200c89ecf766ec4ecd4fdaa84"
ROOT=rec.checked(rec.base(46)/"results/46V4-gate/g1/pipes")
V2=F.ROOT
def data():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    r,d,v,w,m=F.data(FRONT)
    assert r["code"]["r46_ethfactor.py"]=="ffa80e5c08f8d302d57d6d28fbefeda154ad816b79e0a5e17a1701f11ae7a18b"
    old=rec.read(V2/"lock/verified.json",PREV)["request"]
    rec.verify(V2/"lock",old)
    assert old["front"]==FRONT and old["input"]==SRC and old["scene"]==SCENE
    r["code"].update({Path(f).name:rec.sha(Path(f).resolve()) for f in (G.__file__,__file__)})
    return r,d,v,w,m,old
def prep():
    r,d,v,w,m,old=data()
    t=ROOT/"map";req=dict(front=FRONT,base=PREV,arms=list(ARMS),src=SRC,code=r["code"])
    rec.put(t/"request.json",req)
    starts,rows,maps=G.make(w,m)
    assert len({k.rawsha(q) for q in starts.values()})==len(ARMS)
    assert all(len(x)==3 for x in starts.values())
    rec.table(t/"gates.csv",rows);P.archive(t/"observed.npz",**maps);P.archive(t/"starts.npz",**starts)
    rec.seal(t,req,[t/f for f in ("request.json","gates.csv","observed.npz","starts.npz")],
        inputs=v["inputs"],initial={key:k.rawsha(t) for key,t in starts.items()})
    rec.verify(t,req)
    for b in rows:
        if b["arm"]=="Support":print("V4_GATE",b["source"],b["inside"],b["agree"],b["kept"],round(b["l2"]/b["original"],5))
    print("V4_MAP",I.src(t),flush=True)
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
    print("V4_MODEL",key,I.src(model),I.src(sub),flush=True)
def lock(pin,args):
    r,d,v,w,m,old,starts=load(pin)
    assert len(args)==len(set(args))==2*len(ARMS)
    keys=["C1","M1",*ARMS]
    models=dict(zip(ARMS,args[::2]));tests=dict(zip(ARMS,args[1::2]));audit={}
    for a in ("C1","M1"):
        models[a]=old["pins"][a];tests[a]=old["controls"][a]
    s,_,_=G.make(w,m)
    for a in ARMS:assert np.array_equal(s[a],starts[a])
    for a in keys:
        state=(ROOT if a in ARMS else V2)/a
        rec.match(state/"verified.json",models[a])
        proof=state/"control"
        rec.match(proof/"verified.json",tests[a])
        meta=rec.verify(state)
        assert meta["inputs"]==v["inputs"] and [t["name"] for t in meta["views"]]==old["views"]
        if a in ARMS:assert meta["request"]==req(r,a,pin)
        else:assert meta["request"]["apply"] and meta["request"]["front"]==FRONT
        rec.verify(proof,dict(model=models[a],variant=a,front=FRONT))
        info=audit[a]=rec.read(proof/"facts.json")
        z=starts[a] if a in ARMS else w["center"] if a=="C1" else m["z"]
        assert info["initial"]==k.rawsha(z) and info["solution"]==info["used"] and info["difference"]>0
        with np.load(state/"stages.npz",allow_pickle=False) as f:
            assert np.array_equal(f["center"],w["center"]) and np.array_equal(f["move"],z)
            assert k.rawsha(f["refined"])==info["used"]
    assert len({x["initial"] for x in audit.values()})==len(keys)
    t=ROOT/"lock";u=dict(scene=SCENE,input=SRC,pins=models,controls=tests,views=old["views"],front=FRONT,base=PREV,gate=pin)
    rec.put(t/"request.json",u);rec.put(t/"audit.json",audit)
    rec.seal(t,u,[t/"request.json",t/"audit.json"]);rec.verify(t,u)
    print("V4_LOCK",I.src(t),flush=True)
if __name__=="__main__":
    assert __debug__
    job,*args=sys.argv[1:]
    if job=="prep":prep()
    elif job=="lock":lock(args[0],args[1:])
    else:one(job,*args)
