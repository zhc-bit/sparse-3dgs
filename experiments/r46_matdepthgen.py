"""45G4. Seal physical-camera depth and color estimates before loading evaluation data."""
from . import r46_matsource as S
from .r46_matsource import L,G,R,Q,P,D,B,M,V,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time
from scipy.ndimage import distance_transform_edt
SOURCE="91df93e19884596db0d871db11106a4e5645f37eef03950e95ecc39ca63d8e8b"
GEN="e42be0a36ee2ddfc1ad4b5bc7f30637c029f866badeccae69ebd31098e2f4cfa"
G2="fa52582ad8767d2fba3a46539f4ee2cbaf12229e9934eaa654fb76701b0a03b4"
BRANCH=("Base",)+S.ARMS
SETS=("All","Seed1","Seed2","Wrong")
def alg():
    rec.match(Path(S.__file__),SOURCE)
    return dict(phase=S.T,inputs=S.proof(),G2=G2,gen=GEN,branches=list(BRANCH),estimates=list(SETS),program=rec.sha(Path(__file__)))
def inputs(n,g,h):
    root=S.folder("input");rec.match(root/"verified.json",h);q=rec.verify(root)["request"]
    assert q==dict(pins=q["pins"],**S.proof()) and set(q["pins"])==set(map(str,DEV))
    assert q["pins"][str(n)]==S.validate(n,g)
    orig,pin,data=G.inp(n,"ctrl1",L.SEAL)
    cfg,k,e,kdir,v,book,base=data
    t=L.folder("local1","lock");rec.match(t/"verified.json",G2);old=rec.verify(t)["request"]
    oldp=L.folder("local1","pred",n);rec.match(oldp/"verified.json",old["pins"][str(n)])
    assert rec.verify(oldp)["request"]["g1"]==L.SEAL
    oldrows={int(x["camera"]):x for x in table(oldp/"predictions.csv")}
    v2=S.folder("sample",n)
    result=rec.verify(v2);meta=result["request"]
    assert meta["scan"]==n and meta["tag"]==S.T and meta["source"]==rec.sha(U.S.path("ctrl1",n,"sources")/"verified.json")
    assert meta["base"]==rec.sha(v/"verified.json") and meta["anchor"]==q["pins"][str(n)] and meta["lock"]==h
    assert meta["backbone"]==U.BACK and meta["code"]["r45_matsrc.py"]==GEN and meta["code"]["r45_matpairs.py"]==U.NET
    assert meta["seeds"]==list(U.SEEDS) and meta["enc"]==451099 and meta["steps"]==50 and meta["cfg"]==1.5
    assert meta["arms"]==list(S.ARMS) and meta["gpu"]==g and meta["pairs"]==cfg["pairs"]
    assert rec.verify(v)["features"]==result["features"]
    calls=table(v2/"calls.csv");by={a:{} for a in S.ARMS}
    assert len(calls)==24
    for r in calls:
        key=tuple(int(r[x]) for x in ["pair","seed","swap"]);old=book[key];a=r["arm"]
        assert all(old[y]==r[y] for y in ("scan","D","first","second","rng","finish"))
        assert old["pin"]==r["baseline"]!=r["pin"]
        j,seed,swap=key
        assert r["directory"]==f"{a}-p{j}-s{seed}-x{swap}" and key not in by[a]
        u=rec.verify(v2/r["directory"]);request=u["request"]
        assert request==dict(scan=n,arm=a,pair=j,seed=seed,swap=swap,feature=result["features"],
             input=r["pin"],old=old["pin"],new=r["condition"],D=float(r["D"]),lock=h,code=meta["code"])
        assert all(str(x)==r[k] for k,x in u["result"].items())
        by[a][key]=r
    assert len(result["replay"])==int(n==D.W.PART[g][0])
    for replay in result["replay"]:
        assert all(replay[k]==book[0,U.SEEDS[0],0][k] for k in ("pin","rng","finish","rgb","disp"))
    for a,t in by.items():
        assert set(t)==set(book)
        for j in [0,1]:
            for seed in U.SEEDS:
                l,b=t[j,seed,0],t[j,seed,1]
                assert l["condition"]==b["condition"] and l["neutral"]==l["pin"]==b["neutral"]!=b["pin"]
    groups=dict(Base=(v,book),**{a:(v2,u) for a,u in by.items()})
    reg=dict(scan=n,gpu=g,root=h,parent=pin,samples=rec.sha(v2/"verified.json"),**alg())
    return reg,data,groups,oldrows
def assemble(dep,idx,loc,ext,logbase):
    good=np.isfinite(dep)&(dep>0.)
    logs=np.log(np.where(good,dep,1.))
    mid=np.median(logs,axis=0)
    have=np.all(good,axis=0)
    pred=np.where(have,np.exp(mid),0.)
    pred[loc]=np.where(have[loc],np.exp(mid[loc]),0.)
    held=have[loc]&have[ext]
    relay=np.where(held,np.exp(logbase+(mid[loc]-mid[ext])),0.)
    assert np.isfinite(pred).all() and np.isfinite(relay).all() and pred.ndim==2 and relay.shape==(len(idx),)
    return pred,relay
def candidate(i,j,v,book,correct=True):
    pair,order=divmod(j,2)
    depth=[];color=None
    for seed in U.SEEDS:
        for slot in (0,1):
            c=book[pair,seed,slot^order^int(not correct)]
            assert (int(c[("first","second")[slot]])==i)==correct
            rgb,inv,z=U.decode(v,c,slot)
            if color is None:color=rgb.astype("f8")
            else:color+=rgb
            depth.append(z)
    return np.stack(depth),(color*.25).astype("f4")
@torch.no_grad()
def scene(n,g,h):
    req,data,groups,old=inputs(n,g,h)
    q,k,e,kdir,v,book,base=data
    model,seal=B.get(n,g,"time1",P.SRC,"K");assert seal["files"]["field.json"]["sha"]==q["field"]
    for j,i in enumerate(sum(q["pairs"],[])):
        view=R.P.View("score",k[j+3],e[j+3],1200,1600,"readout",-1)
        with M.strict():u=R.render(Q.uniform(model.geo,model.run(Q.center(view))),view)
        assert all(V.msha(u[a])==base[j][a] for a in ("alpha","z","rgb","id"))
        alpha=u["alpha"].squeeze().double().cpu().numpy();kz=u["z"].squeeze().double().cpu().numpy()
        z,_=U.mask(kdir,base[j]);assert np.array_equal(z,alpha==0.)
        known=L.select(alpha,kz);assert known.any()
        iy,ix=distance_transform_edt(~known,return_indices=True,return_distances=False)
        ext=(iy[z],ix[z]);idx=np.flatnonzero(z);logbase=np.log(kz[ext]);near=np.exp(logbase)
        assert U.tag(near)==old[i]["Nearest"] and old[i]["ix"]==U.tag(np.stack(ext))
        assert old[i]["pixelsHash"]==U.tag(idx) and old[i]["field"]==q["field"]
        assert all(old[i][v0]==base[j][v0] for v0 in ("alpha","z"))
        for a,(path,calls) in groups.items():
            for correct in (True,False):
                dep,rgb=candidate(i,j,path,calls,correct)
                for label,subset in ([("All",dep),("Seed1",dep[:2]),("Seed2",dep[2:])] if correct else [("Wrong",dep)]):
                    out,relay=assemble(subset,idx,z,ext,logbase)
                    if a=="Base" and label=="All":
                        assert U.tag(out[z])==old[i]["Raw"]
                        assert U.tag(relay)==old[i]["Relay"]
                    if a=="Base" and label=="Wrong":assert U.tag(relay)==old[i]["Wrong"]
                    col=None if label.startswith("Seed") else rgb
                    row=dict(scan=n,camera=i,arm=a,set=label,pixels=len(idx),raw=U.tag(out),relay=U.tag(relay),
                        nearest=U.tag(near),color=U.tag(col) if col is not None else "",alpha=base[j]["alpha"],z=base[j]["z"])
                    yield row,out,relay,col,near,z,k[j+3],e[j+3]
def predict(g,h):
    R.setup()
    for n in D.W.PART[g]:
        req,*_=inputs(n,g,h)
        p=S.folder("pred",n)
        if not (p/"verified.json").exists():
            rec.put(p/"request.json",req);rows=[];start=time.monotonic()
            for row,*_ in scene(n,g,h):
                rows.append(row)
                if row["set"]=="All":print("DGEN_HASH",n,row["camera"],row["arm"],row["pixels"],flush=True)
            assert len(rows)==64
            rec.table(p/"digest.csv",rows);rec.seal(p,req,[p/"request.json",p/"digest.csv"],seconds=time.monotonic()-start)
        rec.verify(p,req);print("DGEN_PRED",n,rec.sha(p/"verified.json"),flush=True)
        gc.collect();torch.cuda.empty_cache()
def lock(h):
    pins={}
    for g,scans in D.W.PART.items():
        for n in scans:
            req,*_=inputs(n,g,h)
            p=S.folder("pred",n);rec.verify(p,req);pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=S.folder("lock");q=dict(root=h,pins=pins,**alg())
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("DGEN_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("action",choices=("pred","lock"));a.add_argument("--gpu",choices=D.W.PART);a.add_argument("--root")
    q=a.parse_args();assert __debug__;cv2.setNumThreads(1)
    if q.action=="lock":lock(q.root)
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==q.gpu;predict(q.gpu,q.root)
