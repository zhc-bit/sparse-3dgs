"""45B3b. Withhold both C and T before any K inference, then recover only the reference chart."""
from . import r45_pilotpick as S,r42_native as G
from .r45_pilotpick import A,P,rec,rk,L,np,argparse,SOURCES,PILOT,Path
from .r42_native import k,mask,cal,arr,cv2,torch,time
import gc
LOCK="0072a5a4cfe7370b6cef1f6f4fba5a121481c5a0c4ed2bba8a0b0aa39465a728"
def target(t,n,rad):
    assert n in PILOT and rad in (64,96)
    return S.root(t)/"blind"/f"scan{n}"/f"r{rad}"
def make(n,t,d,rad):
    sel,tr=S.load(t,LOCK,n);ref=SOURCES.index(int(sel["ref"]))
    name,(K,E,rgb,ids),m0,_,_=cal.input42(n,"Native",d)
    assert name==f"scan{n}" and len(tr["ct"])>0
    ok=m0["full"].copy();traces=[]
    for i in range(3):
        if i==ref:continue
        uv,z=P.project(tr["ct"],K[i],E[i])
        assert z.min()>.05
        for j,(u,v) in enumerate(np.rint(uv).astype(int)):
            assert 0<=u<1600 and 0<=v<1200
            ok[i,max(0,v-rad):v+rad+1,max(0,u-rad):u+rad+1]=False
            traces.append(dict(source=SOURCES[i],role="CT"[j%2],index=j,u=u,v=v,radius=rad))
    assert ok[ref].all() and len(traces)==2*len(tr["ct"])
    a=np.stack(rgb);b=a.copy();rng=np.random.default_rng(450911)
    b[~ok]=rng.integers(0,256,(int((~ok).sum()),3),dtype=np.uint8)
    assert np.count_nonzero(a!=b)>0
    def blank(x):return np.where(ok[...,None],x,np.uint8(128))
    x,y=blank(a),blank(b);assert np.array_equal(x,y)
    for side in (672,1008):
        for v0,w0 in zip(x,y):assert np.array_equal(cv2.resize(v0,(side,side*3//4),interpolation=3),cv2.resize(w0,(side,side*3//4),interpolation=3))
    valid=lambda r:np.stack([cv2.resize(o.astype("f4"),(r,r*3//4),interpolation=cv2.INTER_AREA)>.99999 for o in ok])
    maps=mask.valid_map(dict(full=ok,std=valid(672),fine=valid(1008)))
    hashes=[k.rawsha(s) for s in x];identity=dict(scene=n,ref=ref,source=ids,lock=LOCK,masked=hashes,
         replaced=k.rawsha(b),alter=int(np.count_nonzero(a!=b)),post=k.rawsha(y),count=[int((~q).sum()) for q in ok],
         radius=rad,mask=k.rawsha(ok),arm="Masked",steps=[180],da3=k.base.UPSTREAM_SHA,raft=k.SHA,
         **A.meta(__file__,S.__file__,G.__file__,k.__file__,mask.__file__,cal.__file__))
    assert identity["post"]==k.rawsha(x)
    return (K,E,list(x),hashes),maps,traces,identity
def run(n,t,rad,model,api,net):
    base=target(t,n,rad);d=base/"k";d.mkdir(parents=True,exist_ok=True);k.reset39()
    torch.cuda.reset_peak_memory_stats();st=G.sync()
    trip,m,traces,req=make(n,t,d,rad);ref=req["ref"]
    if (base/"verified.json").exists():rec.verify(base,req);return
    rec.put(base/"request.json",req);rec.table(base/"withheld.csv",traces)
    w,_,_=G.estimate(trip,api,model,net,m,d)
    print("BLIND_FLOW",n,rad,req["count"],int(w["keep"].sum()),flush=True)
    a=mask.movement(w,m["std"],d,req)
    refz=np.asarray(a["z"][ref]);assert refz.shape==(504,672) and np.isfinite(refz).all() and refz.min()>.01
    assert np.array_equal(w["E"],trip[1]) and bool(m["std"][ref].all())
    z=dict(z=refz,k=w["K"][ref],e=w["E"][ref],sensor=trip[0][ref],rgb=trip[2][ref],center=w["center"][ref],
        keep=w["keep"][ref],valid=arr(m["std"]),depth=w["z"][ref])
    f=base/"reference.npz";rk.pack(f,**z);assert L.digest(rk.arr(f))==L.digest(z)
    files=[base/"request.json",base/"withheld.csv",f]+[x for x in sorted(d.rglob("*")) if x.is_file()]
    elapsed=G.sync()-st
    rec.seal(base,req,files,identity=L.digest(z),seconds=elapsed,peak=torch.cuda.max_memory_allocated())
    rec.verify(base,req);print("BLIND",n,rad,rec.sha(base/"verified.json"),round(elapsed,2),flush=True)
def seal(t):
    pins={}
    for n in PILOT:
        for rad in (64,96):
            d=target(t,n,rad);r=rec.verify(d)["request"];assert r["lock"]==LOCK and r["radius"]==rad and r["scene"]==n
            assert r["code"]["r45_withhold.py"]==rec.sha(Path(__file__).resolve())
            pins[f"{n}_{rad}"]=rec.sha(d/"verified.json")
    d=S.root(t)/"blind"/"sealed";req=dict(tag=t,lock=LOCK,pins=pins,**A.meta(__file__))
    rec.put(d/"book.json",req);rec.seal(d,req,[d/"book.json"]);rec.verify(d,req)
    print("WITHHELD",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--tag",default="trial1");a.add_argument("--scan",type=int,choices=PILOT);a.add_argument("--seal",action="store_true")
    v=a.parse_args();assert __debug__
    if v.seal:seal(v.tag)
    else:
        assert v.scan;A.R.setup();cv2.setNumThreads(1);model,api,_=k.setup();net=k.getnet()
        for rad in (64,96):run(v.scan,v.tag,rad,model,api,net);gc.collect();torch.cuda.empty_cache()
