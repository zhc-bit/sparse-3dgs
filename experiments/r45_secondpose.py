"""45F14. Intervene on the measured first photo and continuous path. Hold original C noise and target fixed."""
from . import r45_mipvideo as U, r45_longvideo as L
from .r45_mipvideo import B,M,W44,hash44,raw,torch,Path,sha,np,time,hashlib,json,gc,traceback,argparse,csv
ROOT=B.HOME/"results/45F14-start/second1"
PRIOR={"bonsai3":"253c5d9cf20fae47ee31957beaa240370faf81476ce2b67e93c7f3625f4c470f","garden3":"52a41a8fb74987b4d79ebf6a312e84c0f4ef550ca56dd212b8093d0bbc058e70","bonsai5":"758abbc3887b6fe14a56a4d01c10d5fac07953ecb5b552b5ca1a1905c388193b","garden5":"5580ae4ec0f2d96aef9386ccef7d0080ebea4ef900696a6359e5b24db93e2ad9"}
TARGET={"bonsai5":[1,147,218,178,109,281],"bonsai3":[1,147,218,178,109,281],"garden5":[33,167,158,16,29,89],"garden3":[33,167,158,16,29,89]}
OLD={"bonsai5":"bacd6dd81dc714ed1cfd63a99e057113f04e77edac6a3884bbeea0c7a83a8d5c","garden5":"0568aca0385ece17d85577c6541f644f9a1b0b4c382775d0e16976a942268595","bonsai3":"9c42fd07019fb37c0ed05def37242180c2f4ea17d7b729e3d78e71d8f51f27cc","garden3":"067bac84284488fff94136681b9725688c0c0ef23800dfc30dca9b0777743ec9"}
SEEDS=(453019,)
assert not set(SEEDS)&set(U.SEEDS)
def put(p,q):
    assert ROOT in p.parents and p.resolve()==p
    with p.open("x",encoding="utf8") as f:json.dump(q,f,sort_keys=True,indent=2,allow_nan=False)
def release(d,y,a,dt,peak):
    assert ROOT in d.parents and d.resolve(strict=True)==d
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
CODE="122bfe2bfb2adbe15ffcb9f1abe1c9b182f759f6c14445140170e8c1f4f0fa02"
def sources(key,pin,tag):
    n=int(key[-1]);sc=key[:-1];assert tag.isalnum()
    d=W44/f"mip{n}/proposals"/sc/tag
    assert hash44(d/"verified.json")==pin
    v=json.loads((d/"verified.json").read_bytes())
    for k,h in v["files"].items():assert hash44(d/k)==h
    q=json.loads((d/"request.json").read_bytes())
    assert q==v["request"] and q["scene"]==sc and q["inputs"]==n and q["tag"]==tag
    assert q["targets"]==TARGET[key] and q["code"]["r44_secondpath.py"]==CODE
    assert q["rank"]==2 and q["ancestor"]==OLD[key]
    assert q["excluded"]==sorted(set(U.TARGET[sc+"3"]+U.TARGET[sc+"5"]))
    assert not set(q["excluded"])&set(TARGET[key]) and len(set(TARGET[key]))==6
    a=list(csv.DictReader((d/"selected.csv").open()))
    assert [int(r["idx"]) for r in a]==TARGET[key] and [r["part"] for r in a]==["near"]*3+["wide"]*3
    guides=[]
    for r in a:
        with np.load(d/("guide"+r["index"]+".npz")) as data:z=data["rgb"];ts=data["grid"]
        assert z.shape==(20,576,1024,3) and z.dtype==np.uint8 and len(ts)==20 and ts[15]==1. and ts[-1]==1.25
        assert raw(z)==r["full"] and raw(z[:16])==r["prefix"] and raw(z[15])==r["target"] and raw(z[0])==r["first"]
        guides.append((r,z))
    return guides
def paired(key,master,req,z,r,ext):
    f=B.HOME/"results/45F10-single/draw1"/key
    prior=B.read(f/"verified.json",master)
    c=prior["request"];assert c==B.read(f/"config.json",prior["config"])
    assert c["commit"]=="c6e2bdf05d1a912a8b0522be40fd2c66ce05e58e" and c["code"]["r45_singlepose.py"]=="699ac7b4f616c7208271a4196e0f360c850c625642fd545d0c0eae276075e16e"
    assert c["steps"]==50 and c["random_seeds"]==list(SEEDS)
    assert all(req[k]==v for k,v in c.items() if k not in ("steps","code","commit","tag","pin"))
    assert all(req["code"][k]==v for k,v in c["code"].items() if k!="r45_singlepose.py")
    seed,=SEEDS
    name=r["idx"]+"-"+str(seed)+"-Extend";p=f/name
    doc=B.read(p/"verified.json",prior["clips"][name])
    pose=B.read(p/"request.json",doc["files"]["request.json"])
    base=pose["pose"]
    assert pose==dict(**c,pose=base,mode="Extend",length=20,seed=seed,guide=base["full"])
    assert c["pin"]==OLD[key] and c["tag"]=="vcnew2" and req["tag"]=="vcsecond1"
    assert all(r[k]==base[k] for k in ("idx","index","target","part","H","W","left","top","width","height","pixels"))
    assert r["nearest"]==base["ref"] and float(r["metric"])>=float(base["metric"])
    assert all(r[k]!=base[k] for k in ("ref","first","full","source_image"))
    assert raw(z[15])==r["target"] and raw(z)==r["full"]
    rng=B.read(p/"rng.json",doc["files"]["rng.json"])
    assert ext["tokens"]!=rng["tokens"] and ext["condition"]!=rng["condition"]
    for k in ("prefix","extra"):
        assert ext[k]==rng[k],k
    assert ext["latent"]!=rng["latent"]
def proposals(key,pin,tag,model,h,req,go):
    for seed in SEEDS:
        for r,z in sources(key,pin,tag):
            _,native=L.synth(model,z,seed,16,True)
            _,ext=L.synth(model,z,seed,20,True)
            L.same(native,ext)
            assert len(ext["extra"])==51
            paired(key,req["master"],req,z,r,ext)
            if go:
                yield "Extend",20,z,ext,dict(**req,pose=r,mode="Extend",length=20,seed=seed,guide=raw(z))
@torch.no_grad()
def run(key,pin,tag,dry,master):
    start=time.monotonic()
    assert __debug__ and ROOT.resolve()==ROOT and W44.resolve()==W44
    assert len(sources(key,pin,tag))==6
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    assert sha(Path(L.__file__).resolve())=="7ea9aca785eb7140e7b24cb81d3a66ded1386c111f533213fa5cd1bf2fe3c203"
    d=ROOT/key
    req=dict(key=key,master=master,rank=2,ancestor=OLD[key],pin=pin,tag=tag,random_seeds=list(SEEDS),weight=h,steps=50,eta=1.,fs=10,cfg=7.5,prompt=M.PROMPT,spacing="uniform_trailing",rescale=.7,
             code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,U.__file__,M.__file__,L.__file__,B.__file__)},
             commit=Path("source-commit.txt").read_text().strip(),torch=str(torch.__version__))
    old=B.read(U.ROOT/key/"verified.json",PRIOR[key])["request"]
    assert req["steps"]==old["steps"]==50
    for k in ("eta","fs","cfg","prompt","spacing","rescale","weight","torch"):
        assert req[k]==old[k]
    assert all(req["code"][f]==v for f,v in old["code"].items())
    if not dry:
        d.mkdir(parents=True,exist_ok=True)
        if (d/"config.json").exists():assert json.loads((d/"config.json").read_bytes())==req
        else:put(d/"config.json",req)
    seals={};spent=0;peak=0
    for mode,t,z,trial,meta in proposals(key,pin,tag,model,h,req,not dry):
        stem=meta["pose"]["idx"]+"-"+str(meta["seed"])+"-"+mode
        p=d/stem
        if not (p/"verified.json").exists():
            p.mkdir(exist_ok=False);put(p/"request.json",meta)
            print("F14_START",key,stem,flush=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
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
        print("F14_DONE",key,stem,v["drop"],round(v["seconds"],3),s,flush=True)
    if not dry:
        assert len(seals)==6
        receipt=dict(request=req,config=sha(d/"config.json"),clips=seals,seconds=spent,peak=peak)
        if not (d/"verified.json").exists():put(d/"verified.json",receipt)
        assert json.loads((d/"verified.json").read_bytes())==receipt
        print("F14_FILM",key,sha(d/"verified.json"),round(spent,3),peak,round(time.monotonic()-start,3),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("key",choices=TARGET);p.add_argument("pin");p.add_argument("--tag",default="vcsecond1")
    p.add_argument("--master",required=True);p.add_argument("--dry",action="store_true");a=p.parse_args();run(a.key,a.pin,a.tag,a.dry,a.master)
