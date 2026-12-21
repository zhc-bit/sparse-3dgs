"""45F23. Extend the final feature only at the right temporal boundary of each temporal conv in the denoiser."""
from unittest.mock import patch
from . import r45_fillpose as C,r45_transferpose as R
from . import r45_mipvideo as U, r45_longvideo as L
from .r45_mipvideo import B,M,W44,hash44,raw,torch,Path,sha,np,time,hashlib,json,gc,traceback,argparse,csv
ROOT=B.HOME/"results/45F23-endpad/hold1"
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
ORIG={"bonsai5":"8f4131ff106f8dcfbd1de164a1e34f7a0ea97afa523d7224b6c86fd8f3307aa2","garden5":"8579c098f12f2c0c169005976a193f7f56e3c17e33f536e39e81bfb8ae1c0a73","bonsai3":"2727a063e22894481e1e69ef046da89378aa894282c9445bea54a242f891cae9","garden3":"ec4110f931ef20102627394625526772ff87d8477fe337b1700a59edd1a47b61"}
def right_hold(model,z,seed,frames,probe=False):
    from contextlib import ExitStack
    conv={}
    for path,m in model.named_modules():
        if m.__class__.__name__!="TemporalConvBlock":continue
        for index in range(1,5):
            leaf=getattr(m,"conv"+str(index))[-1]
            assert isinstance(leaf,torch.nn.Conv3d)
            assert leaf.kernel_size[0]==3 and leaf.stride[0]==leaf.dilation[0]==leaf.padding[0]==1
            assert leaf.padding_mode=="zeros"
            conv[path+".conv"+str(index)]=leaf
    assert len(conv)>=4 and len(conv)%4==0 and len({id(v) for v in conv.values()})==len(conv)
    seen={id(v):0 for v in conv.values()}
    def finish(mod,args,out):
        x,=args
        assert x.shape[2]==out.shape[2]==frames and x.ndim==5 and not torch.is_grad_enabled()
        tail=torch.nn.functional.conv2d(x[:,:,-1],mod.weight[:,:,2],None,mod.stride[1:],mod.padding[1:],mod.dilation[1:],mod.groups)
        assert tail.shape==out[:,:,-1].shape
        out[:,:,-1].add_(tail)
        seen[id(mod)]+=1
        return out
    with ExitStack() as stack:
        for mod in conv.values():stack.enter_context(mod.register_forward_hook(finish))
        y,info=L.synth(model,z,seed,frames,probe)
    assert len(set(seen.values()))==1
    count=min(seen.values())
    assert (probe and count==int(frames==20)) or (not probe and 50<=count<=200),(count,probe,frames)
    stamp=hashlib.sha256(json.dumps(sorted(conv)).encode()).hexdigest()
    print("F23_HOOK",frames,int(probe),len(conv),count,stamp,flush=True)
    info["boundary"]=dict(side="end",hold=1,count=len(conv),modules=stamp)
    return y,info
def proposals(key,pin,tag,model,h,req,go):
    f=R.ROOT/key;prior=B.read(f/"verified.json",ORIG[key])
    old=B.read(f/"config.json",prior["config"])
    assert old==prior["request"] and pin==old["pin"] and req["master"]==old["master"]
    assert old["commit"]=="b961bbd9b5d60f3849ad712783e617d8348a917a" and req["code"]["r45_transferpose.py"]=="f8bb48ed1edb18e1c2141feea54b31212a0c01323820d93ad437be2561c00749"
    assert {k:v for k,v in old.items() if k not in ("code","commit")}=={k:v for k,v in req.items() if k not in ("code","commit")}
    assert all(req["code"][k]==v for k,v in old["code"].items())
    for seed in SEEDS:
        for r,q,z,group,swap,different in R.sources(key,pin,tag):
            stem=r["idx"]+"-"+str(seed)+"-Transfer";p=f/stem
            doc=B.read(p/"verified.json",prior["clips"][stem])
            prev=B.read(p/"rng.json",doc["files"]["rng.json"])
            assert B.read(p/"request.json",doc["files"]["request.json"])==dict(**old,pose=r,mate=q,group=group,swap=swap,replace=different,mode="Transfer",length=20,seed=seed,guide=raw(z))
            _,native=right_hold(model,z,seed,16,True)
            _,ext=right_hold(model,z,seed,20,True)
            L.same(native,ext)
            assert ext["boundary"]==native["boundary"]
            assert {k:v for k,v in ext.items() if k!="boundary"}==prev
            if go:yield "Hold",20,z,ext,dict(**req,pose=r,mate=q,group=group,swap=swap,replace=different,mode="Hold",length=20,seed=seed,guide=raw(z))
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
             code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,U.__file__,M.__file__,L.__file__,B.__file__,C.__file__,R.__file__)},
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
            print("F23_START",key,stem,flush=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
            st=time.monotonic()
            try:
                y,a=right_hold(model,z,meta["seed"],t);torch.cuda.synchronize();dt=time.monotonic()-st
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
        print("F23_DONE",key,stem,v["drop"],round(v["seconds"],3),s,flush=True)
    if not dry:
        assert len(seals)==8
        receipt=dict(request=req,config=sha(d/"config.json"),clips=seals,seconds=spent,peak=peak)
        if not (d/"verified.json").exists():put(d/"verified.json",receipt)
        assert json.loads((d/"verified.json").read_bytes())==receipt
        print("F23_FILM",key,sha(d/"verified.json"),round(spent,3),peak,round(time.monotonic()-start,3),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("key",choices=TARGET);p.add_argument("pin");p.add_argument("--tag",default="vcpair1")
    p.add_argument("--master",required=True);p.add_argument("--dry",action="store_true");a=p.parse_args();run(a.key,a.pin,a.tag,a.dry,a.master)
