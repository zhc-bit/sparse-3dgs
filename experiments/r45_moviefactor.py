"""45F3. Controlled target/other-frame interventions. Use the two preceding black runs as hardware sentinels."""
from . import r45_mipvideo as U
from .r45_mipvideo import L,M,B,Path,sha,np,time,gc,traceback,hashlib,json,argparse,torch,raw,SEEDS,W44,hash44
import csv
ROOT=B.HOME/"results/45F3-mip"
PRIOR={"bonsai3":"253c5d9cf20fae47ee31957beaa240370faf81476ce2b67e93c7f3625f4c470f","garden3":"52a41a8fb74987b4d79ebf6a312e84c0f4ef550ca56dd212b8093d0bbc058e70","bonsai5":"758abbc3887b6fe14a56a4d01c10d5fac07953ecb5b552b5ca1a1905c388193b","garden5":"5580ae4ec0f2d96aef9386ccef7d0080ebea4ef900696a6359e5b24db93e2ad9"}
MASK={"bonsai5":"35e0bb8d93d30cfe5664020f5bd49dcc237f143b13c4aba8157289e8e2e0568c","garden5":"0172b61fef9a27656e20b819810f90ed8cdd8ed16c89b389c8941ff0b9b98bce","bonsai3":"356749ed9b633467e65f466004d4f11b9b2e77aae0a1f976258bc0a4c36ae9bc","garden3":"47c1db321bbe044c0a748a09b1de23846781a60aabf929554e01467fb73f42cb"}
GCODE="e26de49f1a800daff26ab868cdcd757d77d7209bc952fd0fe594cc383a44eb5b"
PROBES=("bonsai5","garden5")
MODES=("Black","Target","Other","All")
def put(p,q):
    assert ROOT in p.parents and p.resolve()==p
    if p.exists():assert json.loads(p.read_bytes())==q
    else:
        with p.open("x",encoding="utf8") as f:json.dump(q,f,sort_keys=True,indent=2,allow_nan=False)
def release(d,y,a,dt,peak):
    assert tuple(y.shape) in ((20,576,1024,3),(16,576,1024,3)) and torch.isfinite(y).all()
    clip=(y.detach().float().clamp(-1.,1.)+1.)*.5
    seq=(clip*255.).round().byte().cpu().numpy()
    target=clip[15].cpu().numpy()
    assert np.array_equal(np.rint(target*255.).astype("u1"),seq[15])
    for key,v in (("all",seq),("target",target)):
        f=d/(key+".npy")
        with f.open("xb") as z:np.save(z,v,allow_pickle=False)
        assert np.array_equal(v,np.load(f,allow_pickle=False))
    put(d/"rng.json",a)
    put(d/"verified.json",dict(files={f.name:sha(f) for f in d.iterdir()},seconds=dt,peak=peak,shape=list(seq.shape),
                  keep=16,drop=len(seq)-16,index=15,target=raw(target),low=float(y.min()),high=float(y.max()),outside=float((y.abs()>1).float().mean())))
def inputs(key,tag,h):
    assert key in PRIOR and tag.isalnum()
    old=U.ROOT/key;prior=B.read(old/"verified.json",PRIOR[key]);ref=prior["request"]
    assert ref["key"]==key and ref["tag"]=="vcroute1" and ref["steps"]==50
    assert sha(old/"config.json")==prior["config"] and json.loads((old/"config.json").read_bytes())==ref
    assert sha(Path(L.__file__))==ref["code"]["r45_longvideo.py"]
    assert sha(Path(M.__file__))==ref["code"]["r45_vcmodel.py"]
    d=W44/("mip"+key[-1])/"proposals"/key[:-1]/tag
    assert hash44(d/"verified.json")==h
    v=json.loads((d/"verified.json").read_bytes());q=v["request"]
    for k,z in v["files"].items():assert hash44(d/k)==z
    assert q["tag"]==tag and q["key"]==key and q["route"]==ref["pin"] and q["seal"]==MASK[key]
    assert q["code"]["r44_counterguide.py"]==GCODE
    rows=list(csv.DictReader((d/"sequences.csv").open()))
    shots=[]
    for j,(r,a,_) in enumerate(U.sources(key,ref["pin"],"vcroute1")):
        f=rows[j];assert all(f[k]==r[k] for k in ("index","idx","part"))
        with np.load(d/("all"+r["index"]+".npz"),allow_pickle=False) as fd:b=fd["rgb"]
        x=a.copy();x[15]=b[15];y=b.copy();y[15]=a[15]
        assert np.array_equal(a[0],b[0]) and np.array_equal(b.astype("i2")-x,y.astype("i2")-a)
        seq=dict(Black=a,Target=x,Other=y,All=b)
        assert all(raw(m)==f[k] and m.dtype==np.uint8 and m.shape==(20,576,1024,3) for k,m in seq.items())
        assert len(set(f[k] for k in MODES))==4
        shots.append((r,seq))
    return ref,prior,shots
def past(key,doc,part,seed):
    stem=part+"-"+str(seed)+"-Extend";d=U.ROOT/key/stem
    v=B.read(d/"verified.json",doc["clips"][stem])
    for k,h in v["files"].items():assert sha(d/k)==h
    assert v["index"]==15 and v["keep"]==16 and v["drop"]==4
    return d,v,json.loads((d/"rng.json").read_bytes())
def checkclip(d,q):
    h=sha(d/"verified.json");v=B.read(d/"verified.json",h)
    assert set(v["files"])=={"rng.json","request.json","all.npy","target.npy"}
    for k,z in v["files"].items():assert sha(d/k)==z
    assert v["index"]==15 and v["keep"]==16 and v["drop"]==4
    assert json.loads((d/"request.json").read_bytes())==q
    x=np.load(d/"target.npy",allow_pickle=False)
    seq=np.load(d/"all.npy",allow_pickle=False,mmap_mode="r")
    assert raw(x)==v["target"] and np.array_equal(np.rint(x*255.).astype("u1"),seq[15])
    return v,h,json.loads((d/"rng.json").read_bytes())
def probe(key,tag,pin):
    d=ROOT/tag/"probe"/key
    v=B.read(d/"control.json",pin)
    assert v["key"]==key and v["tag"]==tag and v["code"]==sha(Path(__file__))
    assert v["clip"]==sha(d/"verified.json")
    return v
@torch.no_grad()
def run(key,tag,guidetag,guide,trial,pins):
    assert __debug__ and tag.isalnum() and ROOT.resolve()==ROOT
    ref,prior,shots=inputs(key,guidetag,guide)
    sentinels={} if trial else {k:probe(k,tag,pins[i]) for i,k in enumerate(PROBES)}
    repeat=not trial and not all(r["exact"] for r in sentinels.values())
    assert len(shots)==2
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    assert h==ref["weight"] and M.PROMPT==ref["prompt"] and str(torch.__version__)==ref["torch"]
    req=dict(key=key,tag=tag,guide=guide,guidetag=guidetag,old=PRIOR[key],repeat=repeat,seed=list(SEEDS),
             weight=h,code=sha(Path(__file__)),upstream=sha(Path(U.__file__)),sampler=sha(Path(L.__file__)),
             commit=Path("source-commit.txt").read_text().strip(),probes=list(pins) if not trial else [])
    pdir=ROOT/tag/"probe"/key
    dst=ROOT/tag/key
    if not trial:
        dst.mkdir(exist_ok=True,parents=True);put(dst/"config.json",req)
    seals={};seconds=0.;peak=0
    for seed in SEEDS:
        for r,seq in shots:
            part=r["part"];refdir,old,oldrng=past(key,prior,part,seed)
            if trial and (part!="near" or seed!=SEEDS[0]):continue
            if not trial:
                _,reftrial=L.synth(model,seq["Black"],seed,20,True)
                assert reftrial==oldrng
            sentinel=key in PROBES and part=="near" and seed==SEEDS[0]
            for m in MODES:
                stem=part+"-"+str(seed)+"-"+m
                if trial and m!="Black":continue
                if not trial and m=="Black":
                    if not repeat:
                        seals[stem]=dict(origin="E1",pin=prior["clips"][part+"-"+str(seed)+"-Extend"]);continue
                    if sentinel:
                        seals[stem]=dict(origin="control",pin=sentinels[key]["clip"]);continue
                d=pdir if trial else dst/stem
                z=seq[m];_,rng=L.synth(model,z,seed,20,True)
                assert all(rng[k]==oldrng[k] for k in ("tokens","prefix","extra"))
                assert (rng["latent"]==oldrng["latent"])==(m=="Black")
                assert (rng["condition"]==oldrng["condition"])==(m=="Black")
                q=dict(**req,mode=m,part=part,idx=r["idx"],sequence=raw(z),noise=seed)
                if not (d/"verified.json").exists():
                    d.mkdir(parents=True,exist_ok=False);put(d/"request.json",q)
                    print("C3_BEGIN",key,stem,flush=True)
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();st=time.monotonic()
                    try:
                        y,a=L.synth(model,z,seed,20);torch.cuda.synchronize();dt=time.monotonic()-st
                        assert a==rng and len(y)==20
                        release(d,y,a,dt,int(torch.cuda.max_memory_allocated()));del y
                    except BaseException:
                        put(d/"failed.json",dict(details=traceback.format_exc(),seconds=time.monotonic()-st));raise
                    gc.collect();torch.cuda.empty_cache()
                v,s,real=checkclip(d,q);assert real==rng
                if trial:
                    assert sentinel and real==oldrng
                    err=np.abs(np.load(d/"target.npy")-np.load(refdir/"target.npy"))
                    ctrl=dict(key=key,tag=tag,code=req["code"],clip=s,prior=prior["clips"][part+"-"+str(seed)+"-Extend"],
                           exact=all(v["files"][k]==old["files"][k] for k in ("all.npy","target.npy","rng.json")),
                           equalFrames=v["files"]["all.npy"]==old["files"]["all.npy"],maximum=float(err.max()),mae=float(err.mean()))
                    put(d/"control.json",ctrl)
                    print("C3_CONTROL",key,sha(d/"control.json"),int(ctrl["exact"]),ctrl["maximum"],flush=True)
                    return
                seals[stem]=dict(origin="new",pin=s)
                seconds+=v["seconds"];peak=max(peak,v["peak"])
                print("C3_READY",key,stem,v["seconds"],s,flush=True)
    assert len(seals)==16 and not trial
    put(dst/"verified.json",dict(request=req,config=sha(dst/"config.json"),clips=seals,seconds=seconds,peak=peak))
    print("C3_VIDEO",key,sha(dst/"verified.json"),round(seconds,3),peak,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["check","run"]);p.add_argument("key",choices=PRIOR)
    p.add_argument("tag");p.add_argument("guidetag");p.add_argument("guide");p.add_argument("--pins",nargs=2)
    a=p.parse_args();trial=a.phase=="check";assert (a.key in PROBES and not a.pins) if trial else a.pins
    run(a.key,a.tag,a.guidetag,a.guide,trial,a.pins)
