"""45E1. Strictly conditioned ViewCrafter on the G13 Mip-NeRF 360 targets. No target photographs."""
from . import r45_longvideo as L
from .r45_longvideo import B,M,torch,Path,sha,np,time,hashlib,json,gc,traceback,argparse
import csv
W44=B.HOME.parents[1]/"sparse-round44/job-18193332"
ROOT=B.HOME/"results/45E1-mip/video1"
TARGET={"bonsai5":[74,45],"garden5":[80,6],"bonsai3":[290,32],"garden3":[61,116]}
ORDER=("Native","Extend","Still20")
SEEDS=(452101,452107)
def put(p,q):
    assert ROOT in p.parents and p.resolve()==p
    with p.open("x",encoding="utf8") as f:json.dump(q,f,sort_keys=True,indent=2,allow_nan=False)
def hash44(f):
    assert W44 in f.parents and f==f.resolve(strict=True) and f.is_file()
    h=hashlib.sha256()
    with f.open("rb") as p:
        for block in iter(lambda:p.read(2**20),b""):h.update(block)
    return h.hexdigest()
def raw(v):return hashlib.sha256(v.tobytes()).hexdigest()
def sources(key,pin,tag):
    n=int(key[-1]);sc=key[:-1];assert tag.isalnum()
    d=W44/f"mip{n}/proposals"/sc/tag
    assert hash44(d/"verified.json")==pin
    v=json.loads((d/"verified.json").read_bytes())
    for k,h in v["files"].items():assert hash44(d/k)==h
    q=json.loads((d/"request.json").read_bytes())
    assert q==v["request"] and q["scene"]==sc and q["inputs"]==n and q["tag"]==tag
    assert q["targets"]==TARGET[key]
    a=list(csv.DictReader((d/"selected.csv").open()))
    assert [int(r["idx"]) for r in a]==TARGET[key] and [r["part"] for r in a]==["near","wide"]
    guides=[]
    for r in a:
        with np.load(d/("guide"+r["index"]+".npz")) as data:z=data["rgb"];ts=data["grid"]
        assert z.shape==(20,576,1024,3) and z.dtype==np.uint8 and len(ts)==20 and ts[15]==1. and ts[-1]==1.25
        assert raw(z)==r["full"] and raw(z[:16])==r["prefix"] and raw(z[15])==r["target"] and raw(z[0])==r["first"]
        still=z.copy();still[1:]=z[15]
        assert np.array_equal(z[[0,15]],still[[0,15]]) and not np.array_equal(z,still)
        guides.append((r,z,still))
    return guides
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
def proposals(key,pin,tag,model,h,req,go):
    for seed in SEEDS:
        for r,z,still in sources(key,pin,tag):
            st=time.monotonic()
            _,native=L.synth(model,z,seed,16,True)
            _,ext=L.synth(model,z,seed,20,True)
            _,flat=L.synth(model,still,seed,20,True)
            L.same(native,ext)
            for name in ("prefix","extra","tokens"):assert flat[name]==ext[name]
            assert flat["condition"]!=ext["condition"] and flat["latent"]!=ext["latent"]
            print("E1_PREFLIGHT",key,seed,r["idx"],round(time.monotonic()-st,3),flush=True)
            if not go:continue
            for mode,t,seq,trial in zip(ORDER,(16,20,20),(z,z,still),(native,ext,flat)):
                yield mode,t,seq,trial,dict(**req,pose=r,mode=mode,length=t,seed=seed,guide=raw(seq[:t]))
@torch.no_grad()
def run(key,pin,tag,dry):
    assert __debug__ and ROOT.resolve()==ROOT and W44.resolve()==W44
    assert len(sources(key,pin,tag))==2
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    assert sha(Path(L.__file__).resolve())=="7ea9aca785eb7140e7b24cb81d3a66ded1386c111f533213fa5cd1bf2fe3c203"
    d=ROOT/key
    req=dict(key=key,pin=pin,tag=tag,weight=h,steps=50,eta=1.,fs=10,cfg=7.5,prompt=M.PROMPT,spacing="uniform_trailing",rescale=.7,
             code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,M.__file__,L.__file__,B.__file__)},
             commit=Path("source-commit.txt").read_text().strip(),torch=str(torch.__version__))
    if not dry:
        d.mkdir(parents=True,exist_ok=True)
        if (d/"config.json").exists():assert json.loads((d/"config.json").read_bytes())==req
        else:put(d/"config.json",req)
    seals={};spent=0;peak=0
    for mode,t,z,trial,meta in proposals(key,pin,tag,model,h,req,not dry):
        stem=meta["pose"]["part"]+"-"+str(meta["seed"])+"-"+mode
        p=d/stem
        if not (p/"verified.json").exists():
            p.mkdir(exist_ok=False);put(p/"request.json",meta)
            print("E1_START",key,stem,flush=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
            st=time.monotonic()
            try:
                y,a=L.synth(model,z,meta["seed"],t);torch.cuda.synchronize();dt=time.monotonic()-st
                assert a==trial and len(y)==t
                release(p,y,a,dt,int(torch.cuda.max_memory_allocated()))
                del y
            except BaseException:
                put(p/"failed.json",dict(details=traceback.format_exc(),seconds=time.monotonic()-st))
                raise
            gc.collect();torch.cuda.empty_cache()
        s=sha(p/"verified.json");v=B.read(p/"verified.json",s)
        assert json.loads((p/"request.json").read_bytes())==meta and json.loads((p/"rng.json").read_bytes())==trial
        for name,h2 in v["files"].items():assert sha(p/name)==h2
        assert v["keep"]==16 and v["drop"]==t-16 and stem not in seals
        spent+=v["seconds"];peak=max(peak,v["peak"]);seals[stem]=s
        print("E1_DONE",key,stem,v["drop"],round(v["seconds"],3),s,flush=True)
    if not dry:
        assert len(seals)==12
        receipt=dict(request=req,config=sha(d/"config.json"),clips=seals,seconds=spent,peak=peak)
        if not (d/"verified.json").exists():put(d/"verified.json",receipt)
        assert json.loads((d/"verified.json").read_bytes())==receipt
        print("E1_FILM",key,sha(d/"verified.json"),round(spent,3),peak,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("key",choices=TARGET);p.add_argument("pin");p.add_argument("--tag",default="vcroute1")
    p.add_argument("--dry",action="store_true");a=p.parse_args();run(a.key,a.pin,a.tag,a.dry)
