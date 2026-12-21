"""45F15. Two pose queries in one 20-frame sample, paired by source, with swapped-order replication."""
from . import r45_singlepose as C, r45_secondpose as X
from . import r45_mipvideo as U, r45_longvideo as L
from .r45_mipvideo import B,M,W44,hash44,raw,torch,Path,sha,np,time,hashlib,json,gc,traceback,argparse,csv
ROOT=B.HOME/"results/45F15-dual/double1"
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
    target=clip[[8,15]].cpu().numpy()
    assert np.array_equal(np.rint(target*255.).astype("u1"),seq[[8,15]])
    for key,v in (("all",seq),("target",target)):
        f=d/(key+".npy")
        with f.open("xb") as z:np.save(z,v,allow_pickle=False)
        assert np.array_equal(v,np.load(f,allow_pickle=False))
    put(d/"rng.json",a)
    put(d/"verified.json",dict(files={f.name:sha(f) for f in d.iterdir()},seconds=dt,peak=peak,shape=list(seq.shape),
                  keep=16,drop=len(seq)-16,index=[8,15],target=raw(target),low=float(y.min()),high=float(y.max()),outside=float((y.abs()>1).float().mean())))
ALT={"bonsai5":"c05ff1e44b8e4c809707f4e67a72a9556c033832051ea93ffd7d91c1b1a7d589","garden5":"ca2644cd5c8545d7adae5fe3836c35480529a08e30fbd2e3d355b8a2d4ee9bb5","bonsai3":"c8b5380a16cb63be5af43c684a19c28c9e6811111b689341d4151fcc7353b298","garden3":"8d0451653b2e0a347a2d101b218a7bab452643001ec54eba1a3330862b1a563c"}
PAIRS={"bonsai5":[[[1,0],[281,0]],[[147,0],[109,0]],[[218,1],[178,0]]],"bonsai3":[[[1,0],[281,0]],[[147,0],[109,0]],[[218,0],[178,0]]],"garden5":[[[33,1],[158,0]],[[167,0],[16,1]],[[29,0],[89,0]]],"garden3":[[[33,1],[158,0]],[[167,0],[16,1]],[[29,0],[89,0]]]}
FIRST=[0,2,4,6,8,10,12,14,15,16]
LAST=list(range(10,20))
def sources(key,pin,tag):
    assert pin==ALT[key] and tag=="vcsecond1"
    bank={}
    for a,traces in enumerate((C.sources(key,OLD[key],"vcnew2"),X.sources(key,pin,tag))):
        for r,z in traces:
            i=int(r["idx"]);bank[i,a]=(r,z)
            if a==1:
                base,w=bank[i,0]
                assert base["ref"]==r["nearest"] and base["first"]!=r["first"]
                assert base["target"]==r["target"] and np.array_equal(z[15],w[15])
    assert len(bank)==12 and sorted(x[0] for p in PAIRS[key] for x in p)==sorted(TARGET[key])
    for group,pair in enumerate(PAIRS[key]):
        for swap in (0,1):
            (i,a),(j,b)=pair[::1-2*swap]
            r,v=bank[i,a];q,u=bank[j,b]
            assert r["ref"]==q["ref"] and r["src"]==q["src"] and np.array_equal(v[0],u[0])
            assert all(r[o]==q[o] for o in ("H","W","left","top","width","height","first","source_image"))
            assert i!=j and i==int(r["idx"]) and j==int(q["idx"])
            timepath=np.concatenate((v[FIRST],u[LAST]))
            assert timepath.shape==(20,576,1024,3)
            assert np.array_equal(timepath[7:10],v[14:17]) and np.array_equal(timepath[14:17],u[14:17])
            yield r,q,timepath,group,swap
def proposals(key,pin,tag,model,h,req,go):
    f=C.ROOT/key;prior=B.read(f/"verified.json",req["master"])
    cfg=B.read(f/"config.json",prior["config"]);assert prior["request"]==cfg
    assert cfg["key"]==key and cfg["pin"]==OLD[key] and cfg["steps"]==50 and cfg["random_seeds"]==list(SEEDS)
    assert all(cfg[k]==req[k] for k in ("weight","eta","fs","cfg","prompt","spacing","rescale","torch"))
    seed,=SEEDS
    for r,q,z,group,swap in sources(key,pin,tag):
        _,native=L.synth(model,z,seed,16,True)
        _,ext=L.synth(model,z,seed,20,True)
        L.same(native,ext)
        for tx in (r,q):
            name=tx["idx"]+"-"+str(seed)+"-Extend"
            doc=B.read(f/name/"verified.json",prior["clips"][name])
            old=B.read(f/name/"rng.json",doc["files"]["rng.json"])
            assert all(ext[k]==old[k] and len(ext[k])==51 for k in ("prefix","extra"))
            assert ext["latent"]!=old["latent"]
        if go:
            yield "Dual",20,z,ext,dict(**req,pose=r,mate=q,group=group,swap=swap,mode="Dual",length=20,seed=seed,guide=raw(z))
@torch.no_grad()
def run(key,pin,tag,dry,master):
    start=time.monotonic()
    assert __debug__ and ROOT.resolve()==ROOT and W44.resolve()==W44
    assert pin==ALT[key] and OLD==X.OLD and len(PAIRS[key])==3
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    assert sha(Path(L.__file__).resolve())=="7ea9aca785eb7140e7b24cb81d3a66ded1386c111f533213fa5cd1bf2fe3c203"
    d=ROOT/key
    req=dict(key=key,master=master,pairs=PAIRS[key],first=FIRST,last=LAST,ancestor=OLD[key],pin=pin,tag=tag,random_seeds=list(SEEDS),weight=h,steps=50,eta=1.,fs=10,cfg=7.5,prompt=M.PROMPT,spacing="uniform_trailing",rescale=.7,
             code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,U.__file__,M.__file__,L.__file__,B.__file__,C.__file__,X.__file__)},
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
            print("F15_START",key,stem,flush=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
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
        print("F15_DONE",key,stem,v["drop"],round(v["seconds"],3),s,flush=True)
    if not dry:
        assert len(seals)==6
        receipt=dict(request=req,config=sha(d/"config.json"),clips=seals,seconds=spent,peak=peak)
        if not (d/"verified.json").exists():put(d/"verified.json",receipt)
        assert json.loads((d/"verified.json").read_bytes())==receipt
        print("F15_FILM",key,sha(d/"verified.json"),round(spent,3),peak,round(time.monotonic()-start,3),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("key",choices=TARGET);p.add_argument("pin");p.add_argument("--tag",default="vcsecond1")
    p.add_argument("--master",required=True);p.add_argument("--dry",action="store_true");a=p.parse_args();run(a.key,a.pin,a.tag,a.dry,a.master)
