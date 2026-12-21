"""45F20. Hold targets, timing, noise and context fixed while removing the extra real view at frame 11."""
from . import r45_fillpose as C
from . import r45_mipvideo as U, r45_longvideo as L
from .r45_mipvideo import B,M,W44,hash44,raw,torch,Path,sha,np,time,hashlib,json,gc,traceback,argparse,csv
ROOT=B.HOME/"results/45F20-context/switch1"
PRIOR={"bonsai3":"253c5d9cf20fae47ee31957beaa240370faf81476ce2b67e93c7f3625f4c470f","garden3":"52a41a8fb74987b4d79ebf6a312e84c0f4ef550ca56dd212b8093d0bbc058e70","bonsai5":"758abbc3887b6fe14a56a4d01c10d5fac07953ecb5b552b5ca1a1905c388193b","garden5":"5580ae4ec0f2d96aef9386ccef7d0080ebea4ef900696a6359e5b24db93e2ad9"}
PAIRS={"bonsai5":[[45,32],[74,290]],"garden5":[[80,6],[61,116]],"bonsai3":[[45,32],[74,290]],"garden3":[[80,6],[61,116]]}
TARGET={k:U.TARGET[k]+C.TARGET[k] for k in U.TARGET}
SEEDS=U.SEEDS
assert SEEDS==(452101,452107)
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
ALT={"bonsai5":"4e47eccaa2f0f18bc1a8a2bb35a2dcb50adc7ccda3502627f4c7a4f000cf376c","garden5":"37d089a8c844eae83cab62c8e61ce172fdcb60c50ad69a3bd6961f36e8312868","bonsai3":"b430a39da2714a3db826599a873bfe20a4a43798e15289cf056f516cacab046d","garden3":"4228eef9ffac446971f7781b427e464a184ba967af574dc07a9882a79397e1e4"}
FIRST=[0,2,4,6,8,10,12,14,15,16]
LAST=list(range(10,20))
def sources(key,pin,tag):
    assert pin==ALT[key] and tag=="vcpair1"
    u=B.read(U.ROOT/key/"verified.json",PRIOR[key])["request"]
    bank={}
    for r,z,_ in U.sources(key,u["pin"],u["tag"]):bank[int(r["idx"])]=(r,z)
    for r,z in C.sources(key,pin,tag):bank[int(r["idx"])]=(r,z)
    assert sorted(bank)==sorted(TARGET[key])==sorted(i for p in PAIRS[key] for i in p)
    assert sum(bank[i][0]["ref"]==bank[j][0]["ref"] for i,j in PAIRS[key])==1
    for group,pair in enumerate(PAIRS[key]):
        for swap in (0,1):
            i,j=pair[::1-2*swap];r,v=bank[i];q,w=bank[j]
            different=r["ref"]!=q["ref"]
            assert different==(r["first"]!=q["first"])==(r["src"]!=q["src"])==(not np.array_equal(v[0],w[0]))
            assert all(r[o]==q[o] for o in ("H","W","left","top","width","height"))
            timepath=np.concatenate((v[FIRST],w[LAST]))
            if not different:continue
            assert np.array_equal(timepath[10],w[10]) and not np.array_equal(w[10],w[0])
            assert timepath.shape==(20,576,1024,3)
            assert np.array_equal(timepath[7:10],v[14:17]) and np.array_equal(timepath[14:17],w[14:17])
            yield r,q,timepath,group,swap,different
def proposals(key,pin,tag,model,h,req,go):
    f=C.ROOT/key;prior=B.read(f/"verified.json",req["master"])
    cfg=B.read(f/"config.json",prior["config"]);assert prior["request"]==cfg
    prev=B.read(U.ROOT/key/"verified.json",PRIOR[key])
    assert cfg["key"]==key and cfg["pin"]==pin and cfg["steps"]==50 and cfg["random_seeds"]==list(SEEDS)
    assert cfg["commit"]=="ae2089cd3fcc53d729bf430eec6857c6f7f46db7" and all(req["code"][n]==v for n,v in cfg["code"].items())
    assert all(cfg[k]==req[k] for k in ("weight","eta","fs","cfg","prompt","spacing","rescale","torch"))
    for seed in SEEDS:
        for r,q,z,group,swap,different in sources(key,pin,tag):
            _,native=L.synth(model,z,seed,16,True)
            _,ext=L.synth(model,z,seed,20,True)
            L.same(native,ext)
            for tx in (r,q):
                older=int(tx["idx"]) in U.TARGET[key];bank=prev if older else prior
                name=tx["part" if older else "idx"]+"-"+str(seed)+"-Extend"
                p=(U.ROOT/key if older else f)/name
                doc=B.read(p/"verified.json",bank["clips"][name])
                old=B.read(p/"rng.json",doc["files"]["rng.json"])
                assert all(ext[k]==old[k] and len(ext[k])==51 for k in ("prefix","extra"))
                if tx is r:assert ext["tokens"]==old["tokens"]
                assert ext["latent"]!=old["latent"]
            if go:
                yield "Keep",20,z,ext,dict(**req,pose=r,mate=q,group=group,swap=swap,replace=False,mode="Keep",length=20,seed=seed,guide=raw(z))
@torch.no_grad()
def run(key,pin,tag,dry,master):
    start=time.monotonic()
    assert __debug__ and ROOT.resolve()==ROOT and W44.resolve()==W44
    assert pin==ALT[key] and PRIOR==C.PRIOR and len(PAIRS[key])==2
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    assert sha(Path(L.__file__).resolve())=="7ea9aca785eb7140e7b24cb81d3a66ded1386c111f533213fa5cd1bf2fe3c203"
    d=ROOT/key
    req=dict(key=key,master=master,pairs=PAIRS[key],first=FIRST,last=LAST,ancestor=PRIOR[key],pin=pin,tag=tag,random_seeds=list(SEEDS),weight=h,steps=50,eta=1.,fs=10,cfg=7.5,prompt=M.PROMPT,spacing="uniform_trailing",rescale=.7,
             code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,U.__file__,M.__file__,L.__file__,B.__file__,C.__file__)},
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
            print("F20_START",key,stem,flush=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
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
        print("F20_DONE",key,stem,v["drop"],round(v["seconds"],3),s,flush=True)
    if not dry:
        assert len(seals)==4
        receipt=dict(request=req,config=sha(d/"config.json"),clips=seals,seconds=spent,peak=peak)
        if not (d/"verified.json").exists():put(d/"verified.json",receipt)
        assert json.loads((d/"verified.json").read_bytes())==receipt
        print("F20_FILM",key,sha(d/"verified.json"),round(spent,3),peak,round(time.monotonic()-start,3),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("key",choices=TARGET);p.add_argument("pin");p.add_argument("--tag",default="vcpair1")
    p.add_argument("--master",required=True);p.add_argument("--dry",action="store_true");a=p.parse_args();run(a.key,a.pin,a.tag,a.dry,a.master)
