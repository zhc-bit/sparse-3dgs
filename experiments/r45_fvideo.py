"""45F1. Two real anchors, one physical video latent and matched per-step denoiser controls.
No target image is accessed. Each branch leaves all frames and a separate float target.
"""
from . import r45_longvideo as L,r45_mipvideo as E
from .r45_longvideo import B,M,torch,Path,sha,np,time,hashlib,json,gc,traceback,argparse
from unittest.mock import patch
import os,csv
ROOT=B.HOME/"results/45F1-dual"
SRC=B.HOME.parents[1]/"sparse-round46/job-18193332/results/45F1-guide/cam1"
PINS={"37":"0f1769041a7f4d55afffd2f6eb2f9199c3b6d44c2ac0a58c85de9b4528153a2f","40":"ca3e852cfec2155e68d7f897076a9b925061f6bb2858467c67afefee5a8061f1"}
SCENE={"0":40,"1":37}
SEEDS=(455101,455107)
PATHS=("near","wide")
NAMES=("A","B","Time","Local","Swap")
KEYS=("conditioning","unconditional_conditioning")
LAT=(1,4,16,72,128)
def put(p,x):
    assert ROOT in p.parents and p==p.resolve()
    with p.open("x",encoding="utf8") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
def checksrc(p,h):
    assert p==p.resolve(strict=True) and SRC in p.parents and p.is_file()
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
def verify(n):
    root=SRC/f"scan{n}"
    pin=PINS[str(n)]
    checksrc(root/"verified.json",pin)
    a=json.loads((root/"verified.json").read_bytes())
    for k,h in a["files"].items():checksrc(root/k,h)
    assert a["allow"] and a["request"]["scan"]==n and a["stats"]["different"]==0
    assert a["request"]["photo"]==[22,25,28] and [r["part"] for r in a["selected"]]==list(PATHS)
    return root,a
def path(n,key):
    root,a=verify(n);r,=[q for q in a["selected"] if q["part"]==key]
    with np.load(root/(key+".npz"),allow_pickle=False) as f:
        z,d=f["rgb"],f["delta"]
    assert z.shape==(16,576,1024,3) and z.dtype==np.uint8 and E.raw(z)==r["guide"]
    assert E.raw(d)==r["evidence"] and d.shape==(16,72,128) and d.dtype==np.float32
    assert not d[[0,15]].any() and np.isfinite(d).all() and r["allow"]==1
    assert float((np.abs(d[7,:,16:112])>.02).mean())==r["ratio"]
    return z,d,r
def weights(d,name):
    p=torch.arange(15,-1,-1,device="cuda",dtype=torch.float32)[:,None,None]/15.
    q=torch.as_tensor(d,device="cuda")
    w={"Time":p.expand_as(q),"Local":p+q,"Swap":p-q}[name]
    assert float(w.min())>=0 and float(w.max())<=1 and (w[0]==1.).all() and (w[-1]==0.).all()
    assert float((p+q+p-q-2*p).abs().max())<4.e-7
    return w[None,None].contiguous()
def helper(model,z,seed):
    M.seed(seed)
    x=(torch.as_tensor(z,device="cuda").float()/255.*2.-1.).permute(3,0,1,2)[None].contiguous()
    def capture(seq):
        st=[]
        def trap(self,*a,**kw):
            assert self.model is model and list(kw["shape"])==list(LAT[1:]) and kw["S"]==50
            st.append((a,kw))
            raise L.StopProbe()
        with patch.object(L.DDIMSampler,"sample",trap):
            try:M.image_guided_synthesis(model,[M.PROMPT],seq,list(LAT),1,50,1.,7.5,None,10,True,False,"uniform_trailing",.7,[0])
            except L.StopProbe:pass
        assert len(st)==1
        return st[0]
    args,forward=capture(x)
    rng=(torch.random.get_rng_state(),torch.cuda.get_rng_state())
    enc=forward[KEYS[0]]["c_concat"][0];assert tuple(enc.shape)==LAT
    def reflected(raw):
        assert torch.equal(raw,x.flip(2)[0].permute(1,0,2,3))
        return enc[0].permute(1,0,2,3).flip(0).contiguous()
    with patch.object(model,"encode_first_stage",reflected):args2,backward=capture(x.flip(2).contiguous())
    assert len(args)==len(args2)==0
    info=[]
    for k in KEYS:
        a,b=forward[k],backward[k]
        assert set(a)==set(b)=={"c_concat","c_crossattn"} and torch.equal(a["c_concat"][0],enc)
        assert torch.equal(b["c_concat"][0].flip(2),enc)
        ca,cb=a["c_crossattn"][0],b["c_crossattn"][0]
        assert ca.shape==cb.shape==(1,333,1024) and torch.equal(ca[:,:77],cb[:,:77])
        assert torch.equal(ca,cb)==(k==KEYS[1])
        info.append([L.digest(enc),L.digest(ca),L.digest(cb)])
    _,trial=L.synth(model,z,seed,16,True)
    assert trial["condition"]==[v[:2] for v in info] and len(trial["prefix"])==51
    return forward,backward,rng,dict(conditions=info,prefix=trial["prefix"])
def runone(model,bundle,d,name,smoke=False):
    fw,bw,rng,proof=bundle;pred=model.apply_model;raw=torch.randn
    prefix=[];n=0;first={};steps=[]
    W=weights(d,name) if name not in ("A","B") else None
    def draw(*args,**kw):
        value=raw(*args,**kw)
        if value.ndim==5:
            assert tuple(value.shape)==LAT and len(prefix)<51 and value.is_cuda
            h=L.digest(value);assert h==proof["prefix"][len(prefix)]
            prefix.append(h)
        return value
    def combine(x,ts,cond,**kw):
        nonlocal n
        key=KEYS[n%2];assert cond is fw[key] and tuple(x.shape)==LAT and n<100
        assert kw["fs"].item()==10
        if n%2==0:steps.append(int(ts[0]))
        else:assert int(ts[0])==steps[-1]
        if name!="B":l=pred(x,ts,cond,**kw)
        if name!="A":r=pred(x.flip(2).contiguous(),ts,bw[key],**kw).flip(2).contiguous()
        if n<2:
            a={}
            if name!="B":a["A"]=L.digest(l)
            if name!="A":a["B"]=L.digest(r)
            first[key]=a
        n+=1
        if name=="A":return l
        if name=="B":return r
        assert l.shape==r.shape==x.shape and l.dtype==r.dtype
        result=(W*l.float()+(1.-W)*r.float()).to(l.dtype)
        if n<=2:
            assert torch.equal(result[:,:,0],l[:,:,0]) and torch.equal(result[:,:,-1],r[:,:,-1])
            assert torch.isfinite(result).all()
            if smoke and n==2:raise L.StopProbe()
        return result
    sampler=L.DDIMSampler(model)
    torch.random.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1])
    with patch.object(model,"apply_model",combine),patch.object(torch,"randn",draw):
        try:x_out,_=sampler.sample(**dict(fw))
        except L.StopProbe:
            assert smoke and n==2 and len(prefix)==1
            return None,first
    assert not smoke and n==100 and prefix==proof["prefix"] and len(steps)==len(set(steps))==50
    assert all(a>b for a,b in zip(steps,steps[1:])) and tuple(x_out.shape)==LAT
    image=model.decode_first_stage(x_out)
    assert image.shape==(1,3,16,576,1024) and torch.isfinite(image).all()
    audit=dict(proof,step=steps,count=n,passes=n if W is None else 2*n,
               weight=None if W is None else L.digest(W),first=first,latent=L.digest(x_out))
    return image[0].permute(1,2,3,0).contiguous(),audit
def release(p,y,a,dt,pk):
    values=y.detach().float().clamp(-1,1).add(1.).mul(.5)
    allframes=(values*255.).round().byte().cpu().numpy();target=values[7].cpu().numpy()
    assert np.array_equal(np.rint(target*255.).astype("u1"),allframes[7])
    for k,v in (("all",allframes),("target",target)):
        f=p/(k+".npy")
        with f.open("xb") as out:np.save(out,v,allow_pickle=False)
        assert np.array_equal(np.load(f,allow_pickle=False),v)
    put(p/"rng.json",a)
    put(p/"verified.json",dict(files={f.name:sha(f) for f in p.iterdir()},shape=list(allframes.shape),index=7,
        target=E.raw(target),seconds=dt,peak=pk,clipped=float((y.abs()>1).float().mean())))
def firstcheck(a,b):
    for key in KEYS:
        for branch,x in a[key].items():assert x==b[key][branch]
@torch.no_grad()
def run(tag,gpu,dry):
    assert __debug__ and tag.isalnum() and ROOT==ROOT.resolve() and os.environ["CUDA_VISIBLE_DEVICES"]==gpu
    n=SCENE[gpu]
    for s in SCENE.values():verify(s)
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build()
    req=dict(scan=n,gpu=gpu,pins=PINS,tag=tag,weight=h,steps=50,eta=1.,fs=10,cfg=7.5,prompt=M.PROMPT,
       spacing="uniform_trailing",rescale=.7,paths=list(PATHS),seeds=list(SEEDS),modes=list(NAMES),
       code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,M.__file__,L.__file__,B.__file__,E.__file__)},
       commit=Path("source-commit.txt").read_text().strip(),torch=str(torch.__version__))
    d=ROOT/tag/f"scan{n}"
    if not dry:
        d.mkdir(parents=True,exist_ok=True)
        if not (d/"config.json").exists():put(d/"config.json",req)
        else:assert json.loads((d/"config.json").read_bytes())==req
    seals={};spent=0.;peak=0
    for seed in SEEDS:
        for route in PATHS:
            z,delta,row=path(n,route)
            with torch.autocast("cuda"):
                bundle=helper(model,z,seed)
                _,baseline=runone(model,bundle,delta,"Local",True)
            print("F1_PREFLIGHT",n,route,seed,row["camera"],flush=True)
            if dry:continue
            for mode in NAMES:
                stem=route+"-"+str(seed)+"-"+mode
                meta=dict(**req,part=route,seed=seed,mode=mode,row=row)
                p=d/stem
                if not (p/"verified.json").exists():
                    p.mkdir(exist_ok=False);put(p/"request.json",meta)
                    print("F1_START",n,stem,flush=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                    st=time.monotonic()
                    try:
                        with torch.autocast("cuda"):y,a=runone(model,bundle,delta,mode)
                        torch.cuda.synchronize();dt=time.monotonic()-st
                        firstcheck(a["first"],baseline)
                        release(p,y,a,dt,int(torch.cuda.max_memory_allocated()))
                        del y
                    except BaseException:
                        put(p/"failed.json",dict(trace=traceback.format_exc(),seconds=time.monotonic()-st))
                        raise
                    gc.collect();torch.cuda.empty_cache()
                h0=sha(p/"verified.json");v=B.read(p/"verified.json",h0)
                for file,digest in v["files"].items():assert sha(p/file)==digest
                assert json.loads((p/"request.json").read_bytes())==meta
                actual=json.loads((p/"rng.json").read_bytes())
                for k in ("conditions","prefix"):assert actual[k]==bundle[-1][k]
                firstcheck(actual["first"],baseline)
                assert v["index"]==7 and stem not in seals
                spent+=v["seconds"];peak=max(peak,v["peak"]);seals[stem]=h0
                print("F1_DONE",n,stem,round(v["seconds"],3),h0,flush=True)
            del bundle
    if not dry:
        assert len(seals)==20
        receipt=dict(request=req,config=sha(d/"config.json"),clips=seals,seconds=spent,peak=peak)
        if not (d/"verified.json").exists():put(d/"verified.json",receipt)
        assert json.loads((d/"verified.json").read_bytes())==receipt
        print("F1_FILM",n,sha(d/"verified.json"),round(spent,2),peak,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=SCENE)
    p.add_argument("--dry",action="store_true");a=p.parse_args();run(a.tag,a.gpu,a.dry)
