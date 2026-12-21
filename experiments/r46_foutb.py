"""F1. Validate all locked videos before projecting the fixed target. Inputs only."""
from . import r46_fguide as F
from .r46_fguide import np,torch,rec,R,sh,P,Path,table,cv2,argparse,os,gc,hashlib
import math
import torch.nn.functional as fn
ROOT=rec.checked(rec.base(46)/"results/45F1-mixed2")
VIDEO=rec.checked(rec.ROOT/"sparse-round45/job-18193332/results/45F1-dual")
PINS={"37":"0f1769041a7f4d55afffd2f6eb2f9199c3b6d44c2ac0a58c85de9b4528153a2f","40":"ca3e852cfec2155e68d7f897076a9b925061f6bb2858467c67afefee5a8061f1"}
SCRIPT="d1d74c5bf6f34eb29152388add2558d95a0cb8810167bf22333ade319749c761"
GUIDE="1665d334512e8ae0aeb7a4830a06e42187bbf06f2fad7084a318d047aaf2c2d1"
SEEDS=[455101,455107]
MODES=["A","B","Time","Local","Swap"]
ADDED=["Post","PostTime","PostLocal","PostSwap"]
METHODS=["Low"]+MODES+ADDED
LEVELS=[4,8,16,32,64,128,256,512]
def low(x,z,mu):
    h,w=z.shape
    y=torch.as_tensor(x,dtype=torch.float32,device='cuda')
    avg=torch.as_tensor(mu,device='cuda');mask=torch.as_tensor(z,device='cuda')
    q=torch.cat([y,y.square(),(~mask).float()[...,None]],-1).permute(2,0,1).contiguous()[None]
    a,b=avg.expand(int(mask.sum()),3).clone(),avg.expand(int(mask.sum()),3).clone()
    rest=a.new_ones((len(a),1));material=a.new_zeros((len(a),1))
    for level in LEVELS:
        # Area means of known intensities, second moments and occupancy at matched sample locations.
        y0=fn.interpolate(q,size=(math.ceil(h/level),math.ceil(w/level)),mode='area')
        val=fn.interpolate(y0,size=(h,w),mode='bilinear',align_corners=False)[0].permute(1,2,0)[mask]
        mass=val[:,6:7].clamp(0.,1.);x0=val[:,:3]/mass.clamp_min(1.e-8)
        var=(val[:,3:6]/mass.clamp_min(1.e-8)-x0.square()).clamp_min(0.).mean(1,keepdim=True)
        weight=rest*mass
        scale=1./((1.+level/64.)*(1.+var/.04))
        a.add_(weight*(x0-avg));b.add_(scale*weight*(x0-avg))
        material+=scale*weight;rest*=1.-mass
    assert (material<=1.00001).all() and torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(smooth=sh.numpy(a.clamp(0.,1.)),shrink=sh.numpy(b.clamp(0.,1.)),weight=sh.numpy(material))
def folder(t,k,n=None):
    assert t.isalnum() and k in ("pred","lock","score")
    p=rec.checked(ROOT/t/k)
    if n is None:
        assert k=="lock";return p
    assert n in F.SCANS
    return rec.checked(p/f"scan{n}")
def film(n,t,h):
    assert t.isalnum() and n in F.SCANS
    p=rec.checked(VIDEO/t/f"scan{n}");rec.match(p/"verified.json",h);v=rec.read(p/"verified.json")
    m=rec.read(p/"config.json",v["config"])
    assert v["request"]==m and m["pins"]==PINS and m["scan"]==n and m["tag"]==t and m["modes"]==MODES
    assert m["steps"]==50 and m["eta"]==1 and m["fs"]==10 and m["cfg"]==7.5 and m["rescale"]==.7
    assert len(v["clips"])==20 and m["code"]["r45_fvideo.py"]==SCRIPT and m["seeds"]==SEEDS
    assert m["paths"]==list(F.PAIRS) and m["commit"]=="0907cb377f6854235ab89c9e4c70eb14cabccc1b"
    return p,v,m
def guides(n):
    p=F.dst("cam1",n)
    rec.match(p/"verified.json",PINS[str(n)])
    v=rec.verify(p);assert v["allow"] and v["stats"]["different"]==0
    assert v["request"]["code"]["r46_fguide.py"]==GUIDE and rec.sha(Path(F.__file__).resolve())==GUIDE
    return p,v
def proof(n,g,t,videos):
    p,v,m=film(n,t,videos[str(n)])
    assert m["gpu"]==g
    loc,q=guides(n)
    assert q["request"]["gpu"]==g and n in F.D.W.PART[g]
    return dict(tag=t,scan=n,gpu=g,video=videos,guide=PINS,source=F.P.SRC,methods=METHODS,seeds=SEEDS,
       script=rec.sha(Path(__file__).resolve()),model=m["weight"],geometry=q["request"]["geometry"])
def clips(n,t,pins,r):
    p,v,m=film(n,t,pins[str(n)])
    alltargets={};audit=[]
    for j in SEEDS:
        ref={}
        for mode in MODES:
            key=r["part"]+"-"+str(j)+"-"+mode
            x=p/key;rec.match(x/"verified.json",v["clips"][key])
            w=rec.verify(x);a=rec.read(x/"rng.json")
            assert set(w["files"])=={"request.json","rng.json","target.npy","all.npy"}
            assert rec.read(x/"request.json")==dict(**m,part=r["part"],seed=j,mode=mode,row=r)
            assert w["index"]==7 and w["shape"]==[16,576,1024,3]
            assert a["count"]==100 and a["passes"]==(100 if mode in ("A","B") else 200)
            assert len(a["prefix"])==len(set(a["prefix"]))==51 and len(a["step"])==50
            assert (a["weight"] is None)==(mode in ("A","B"))
            if mode=="A":ref={k:a[k] for k in ("step","conditions","prefix")};first={}
            else:assert all(a[k]==ref[k] for k in ref)
            for name,l in a["first"].items():
                assert set(l)==({mode} if mode in ("A","B") else {"A","B"})
                for arm,h in l.items():assert first.setdefault((name,arm),h)==h
            vid=np.load(x/"all.npy",mmap_mode="r",allow_pickle=False)
            target=np.load(x/"target.npy",allow_pickle=False)
            assert R.digest(target)==w["target"] and target.dtype==np.float32 and target.shape==(576,1024,3)
            assert target.min()>=0. and target.max()<=1. and np.array_equal(np.rint(target*255.).astype("u1"),vid[7])
            alltargets[j,mode]=target
            audit.append(dict(scan=n,camera=r["camera"],part=r["part"],seed=j,mode=mode,pin=v["clips"][key],
                    target=w["target"],latent=a["latent"],weight=a["weight"] or "",passes=a["passes"],
                    seconds=w["seconds"],clipped=w["clipped"],peak=w["peak"]))
        assert len(first)==4 and len(set(y["weight"] for y in audit[-3:]))==3
    return alltargets,audit
def blend(a,delta):
    x=a["A"];y=a["B"];p=np.float32(8./15.)
    def mix(w):return w*x+(np.float32(1.)-w)*y
    a.update(Post=.5*(x+y),PostTime=mix(p),PostLocal=mix(p+delta),PostSwap=mix(p-delta))
    assert np.max(abs(a["PostLocal"]+a["PostSwap"]-2*a["PostTime"]))<4.e-7
    return a
def up(y):
    return cv2.resize(y[:,128:896],(1600,1200),interpolation=cv2.INTER_LINEAR)
def maps(n,g,t,pins):
    field,poses,photos,desc,_=F.sources(n,g)
    loc,q=guides(n);assert q["request"]==dict(desc,tag="cam1")
    mu=np.mean([v.mean(axis=(0,1),dtype="f8")/255. for v in photos],axis=0).astype("f4")
    for row in q["selected"]:
        roi=row["camera"];a=F.render(field,poses[roi])
        assert R.digest(a["alpha"])==row["alpha"] and R.digest(a["rgb"])==row["rgb"]
        x,z=F.clean(a);assert int(z.sum())==row["zero"] and not x[z].any()
        guide=loc/(row["part"]+".npz")
        with np.load(guide,allow_pickle=False) as data:
            assert np.array_equal(data["K"][7],poses[roi][0]) and np.array_equal(data["E"][7],poses[roi][1])
            assert np.array_equal(data["rgb"][7],np.rint(F.pad(x)*255.).clip(0,255).astype("u1"))
            assert R.digest(data["delta"])==row["evidence"]
            d=cv2.resize(data["delta"][7],(1024,576),interpolation=cv2.INTER_LINEAR)[...,None]
        assert np.abs(d).max()<=7./15.+1.e-7
        target,audit=clips(n,t,pins,row)
        low0=x.copy();low0[z]=low(x,z,mu)["smooth"]
        masks=dict(x=x,z=z,base=low0,d=d,pose=poses[roi],raw=R.digest(a["rgb"]),alpha=R.digest(a["alpha"]))
        epochs={j:blend({m:target[j,m] for m in MODES},d) for j in SEEDS}
        epochs[0]=blend({m:.5*(target[SEEDS[0],m]+target[SEEDS[1],m]) for m in MODES},d)
        def items():
            for j in (0,*SEEDS):
                for name in METHODS:
                    if name=="Low":
                        if j:continue
                        raw=low0
                    else:
                        raw=up(epochs[j][name])
                        if not j:assert np.abs(.5*(epochs[SEEDS[0]][name]+epochs[SEEDS[1]][name])-epochs[0][name]).max()<3.e-7
                    assert raw.dtype==np.float32 and raw.min()>=-2.e-6 and raw.max()<=1.+2.e-6 and np.isfinite(raw).all()
                    full=low0.copy();full[z]=raw[z];assert np.array_equal(full[~z],x[~z])
                    yield dict(scan=n,camera=roi,part=row["part"],seed=j,method=name,pixels=row["zero"],
                          before=R.digest(raw),final=R.digest(full),mask=R.digest(z),known=R.digest(x[~z])),raw,full
        yield row,audit,masks,items()
def prooflist(tag,pins):
    return {str(n):proof(n,g,tag,pins) for g,ns in F.D.W.PART.items() for n in ns if n in F.SCANS}
@torch.no_grad()
def seal(n,g,t,pins):
    info=prooflist(t,pins);p=folder(t,"pred",n);req=info[str(n)]
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);a=[];z=[]
        for r,au,mask,s in maps(n,g,t,pins):
            a.extend(au);z.extend(q for q,_,_ in s)
            print("F1_SEAL_VIEW",n,r["part"],r["camera"],r["zero"],flush=True)
        assert len(a)==20 and len(z)==56
        rec.table(p/"audit.csv",a);rec.table(p/"forecast.csv",z)
        rec.seal(p,req,[p/name for name in ("request.json","forecast.csv","audit.csv")])
    rec.verify(p,req);print("F1_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,pins):
    goals=prooflist(t,pins);out=folder(t,"lock");pairs={}
    for n in F.SCANS:
        p=folder(t,"pred",n);rec.verify(p,goals[str(n)]);pairs[str(n)]=rec.sha(p/"verified.json")
        assert len(table(p/"forecast.csv"))==56 and len(table(p/"audit.csv"))==20
    assert len({v["model"] for v in goals.values()})==1
    req=dict(tag=t,preds=pairs,goals=goals,pins=pins)
    rec.put(out/"request.json",req);rec.seal(out,req,[out/"request.json"]);rec.verify(out,req)
    print("F1_LOCK",rec.sha(out/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=["0","1","lock"]);p.add_argument("p37");p.add_argument("p40")
    a=p.parse_args();assert __debug__;ids={"37":a.p37,"40":a.p40}
    if a.gpu=="lock":lock(a.tag,ids)
    else:
        R.setup();cv2.setNumThreads(1);assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
        n,=[x for x in F.D.W.PART[a.gpu] if x in F.SCANS];seal(n,a.gpu,a.tag,ids)
