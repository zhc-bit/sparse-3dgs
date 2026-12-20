"""45B4a. Preserve every first-16 source position. Actual native network on twenty frames; read only prefix.
No retraining. Duplicate only the last image conditioning token block for four appended instants."""
from . import r45_vcmodel as M,r45_vbook as B
from .r45_vbook import Path,sha,np,time,traceback,hashlib,json,argparse
from unittest.mock import patch
from contextlib import ExitStack
from lvdm.models.samplers.ddim import DDIMSampler
from lvdm.common import noise_like
import gc
torch=M.torch
PINS={"37":"9f2ad4f285492ebf0735751acdb3603d4310963eef5d3747feddbb064da353ba","40":"69245dfaf91705e886d0afb9c9e33b133cf95f840a27c2102efad053e40af1a3"}
def guide(n,arm):
    assert n in B.SCANS and arm in B.ARMS[:2]
    p=B.ROOT/"extend1/guides"/f"scan{n}"
    doc=B.read(p/"verified.json",PINS[str(n)])
    assert doc["request"]["original"]==B.LOCK and doc["request"]["scan"]==n
    f=p/(arm+".npz");assert sha(f)==doc["files"][f.name]
    x,cp,m=B.guide(n,arm)
    with np.load(f,allow_pickle=False) as h:
        z=h["rgb"];e=h["E"]
    with np.load(cp,allow_pickle=False) as t:
        assert np.array_equal(e[:16],t["poses"][B.ARMS.index(arm)])
    assert z.shape==(20,576,1024,3) and np.array_equal(z[:16],x)
    return z,dict(**m,extend=PINS[str(n)],motion=sha(f),tail=hashlib.sha256(z[16:].tobytes()).hexdigest())
def dest(tag,n,arm,seed):
    assert n in B.SCANS and arm in B.ARMS[:2] and seed in B.SEEDS and tag.isalnum()
    return B.ROOT/tag/"video"/f"scan{n}"/(arm+"-"+str(seed))
def digest(x):return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
class StopProbe(Exception):pass
def synth(model,z,seed,T,probe=False):
    assert T in (16,20)
    M.seed(seed)
    x=(torch.as_tensor(z[:T],device="cuda").float()/255.*2.-1.).permute(3,0,1,2)[None].contiguous()
    img=model.image_proj_model.forward;encode=model.encode_first_stage;random=torch.randn;sample=DDIMSampler.sample
    tailgen=torch.Generator(device="cuda").manual_seed(450000000+seed)
    info=dict(prefix=[],condition=[],extra=[],tokens=[],latent=[])
    def project(*args,**kwargs):
        a=img(*args,**kwargs)
        assert a.shape==(1,256,1024) and torch.isfinite(a).all()
        info["tokens"].append(digest(a))
        return torch.cat([a,a[:,-16:].repeat(1,4,1)],dim=1) if T==20 else a
    def first(y,*args,**kwargs):
        assert y.shape==(T,3,576,1024)
        base=encode(y[:16].contiguous(),*args,**kwargs);assert base.shape==(16,4,72,128)
        info["latent"].append(digest(base))
        if T==16:return base
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed+4500000)
            tail=encode(y[16:].contiguous(),*args,**kwargs)
        assert tail.shape==(4,4,72,128)
        return torch.cat([base,tail])
    def draw(*args,**kw):
        shape=tuple(args[0]) if len(args)==1 and hasattr(args[0],"__len__") else args
        if len(shape)!=5:return random(*args,**kw)
        assert shape==(1,4,T,72,128) and "generator" not in kw
        v=random((1,4,16,72,128),**kw)
        assert v.is_cuda
        info["prefix"].append(digest(v))
        if T==16:return v
        end=random((1,4,4,72,128),generator=tailgen,**kw)
        info["extra"].append(digest(end))
        return torch.cat([v,end],2)
    def observe(self,*args,**kw):
        assert list(kw["shape"])==[4,T,72,128] and kw["S"]==50
        for key in ("conditioning","unconditional_conditioning"):
            d=kw[key];u=d["c_concat"][0];c=d["c_crossattn"][0]
            assert u.shape==(1,4,T,72,128) and c.shape==(1,77+16*T,1024)
            info["condition"].append([digest(u[:,:,:16]),digest(c[:,:333])])
            if T==20:assert torch.equal(c[:,333:],c[:,317:333].repeat(1,4,1))
        if probe:
            device=self.model.betas.device;shape=(1,4,T,72,128)
            a=torch.randn(shape,device=device)
            for j in range(50):noise_like(a.shape,device,False)
            if T==20:
                # Full U-Net shape check with real source conditions. Does not run a DDIM step.
                out=model.apply_model(a,torch.full((1,),500,device=device),kw["conditioning"],fs=torch.tensor([10],device=device))
                assert out.shape==a.shape and torch.isfinite(out).all()
            raise StopProbe()
        return sample(self,*args,**kw)
    with ExitStack() as st:
        for obj,name,impl in [(model.image_proj_model,"forward",project),(model,"encode_first_stage",first),(torch,"randn",draw),(DDIMSampler,"sample",observe)]:
            st.enter_context(patch.object(obj,name,impl))
        with torch.autocast("cuda"):
            try:
                a=M.image_guided_synthesis(model,[M.PROMPT],x,[1,4,T,72,128],1,50,1.,7.5,None,10,True,False,"uniform_trailing",.7,[0])
                assert not probe and a.shape==(1,1,3,T,576,1024)
                frame=a[0,0].permute(1,2,3,0).contiguous()
            except StopProbe:
                assert probe
                frame=None
    assert len(info["prefix"])==51 and len(info["condition"])==2 and len(info["latent"])==1 and len(info["tokens"])>=2
    return frame,info
def same(x,y):
    for k in ("prefix","condition","tokens","latent"):
        assert x[k]==y[k],("prefix mismatch",k,len(x[k]),len(y[k]))
    assert len(y["extra"])==51 and len(x["extra"])==0
def save(d,a,extra,stats):
    assert a.shape==(20,576,1024,3) and torch.isfinite(a).all()
    raw=dict(raw_min=float(a.min()),raw_max=float(a.max()),outside=float((a.abs()>1).float().mean()))
    x=a.float().clamp(-1.,1.);frames=((x+1.)*127.5).round().byte().cpu().numpy()
    files={"request.json":sha(d/"request.json")}
    B.write(d/"rng.json",extra);files["rng.json"]=sha(d/"rng.json")
    for key,u in [("all20",frames),("frames",frames[:16]),("clipped20",x.half().cpu().numpy())]:
        f=d/(key+".npy")
        with f.open("xb") as st:np.save(st,u,allow_pickle=False)
        assert np.array_equal(np.load(f,allow_pickle=False),u)
        files[f.name]=sha(f)
    B.write(d/"verified.json",dict(files=files,shape=list(frames.shape),keep=16,drop=4,**stats,**raw))
    return sha(d/"verified.json")
def check_baseline(n,arm,seed,meta):
    p=B.dest("viewcrafter",n,arm,seed);code=sha(p/"verified.json")
    v=B.read(p/"verified.json",code)
    for f,h in v["files"].items():assert sha(p/f)==h
    q=json.loads((p/"request.json").read_bytes())
    assert all(q[k]==meta[k] for k in ("weight","arm","scan","seed","fs","cfg","steps","spacing","rescale","eta","prompt","guide","poses","input_sha","lock","torch"))
    return np.load(p/"frames.npy",allow_pickle=False),code
@torch.no_grad()
def run(n,tag,begin,end):
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    for pos,(arm,seed) in enumerate([(a,s) for s in B.SEEDS for a in B.ARMS[:2]]):
        if not begin<=pos<end:continue
        z,p=guide(n,arm);start=time.monotonic()
        meta=dict(model="viewcrafter20",weight=h,scan=n,arm=arm,seed=seed,fs=10,cfg=7.5,steps=50,spacing="uniform_trailing",rescale=.7,eta=1.,prompt=M.PROMPT,torch=str(torch.__version__),
           code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,M.__file__,B.__file__)},**p)
        old,code=check_baseline(n,arm,seed,meta);meta["baseline"]=code
        d=dest(tag,n,arm,seed);assert not d.exists()
        _,native=synth(model,z,seed,16,True)
        _,long=synth(model,z,seed,20,True);same(native,long)
        print("V20_PROBE",n,arm,seed,len(native["prefix"]),flush=True)
        if pos==0:
            y,r=synth(model,z,seed,16)
            same(r,long)
            replay=((y.float().clamp(-1.,1.)+1.)*127.5).round().byte().cpu().numpy()
            diff=abs(replay.astype("i2")-old.astype("i2"))
            meta["control"]=dict(mean=float(diff.mean()),max=int(diff.max()),changed=int((diff!=0).sum()))
            print("V20_CONTROL",n,meta["control"],flush=True);del y
        d.mkdir(parents=True,exist_ok=False);B.write(d/"request.json",meta)
        torch.cuda.synchronize();st=time.monotonic();torch.cuda.reset_peak_memory_stats()
        print("V20_BEGIN",n,arm,seed,flush=True)
        try:
            a,trace=synth(model,z,seed,20);torch.cuda.synchronize();et=time.monotonic()
            same(native,trace);assert trace==long
            stats=dict(seconds=et-st,prepare=st-start,peak=torch.cuda.max_memory_allocated())
            sig=save(d,a,dict(prefix_control=native,observed=trace),stats)
            print("V20_DONE",n,arm,seed,round(et-st,2),sig,flush=True)
            del a
        except BaseException:
            B.write(d/"failed.json",dict(failure=traceback.format_exc(),seconds=time.monotonic()-st))
            raise
        gc.collect();torch.cuda.empty_cache()
if __name__=="__main__":
    assert __debug__;p=argparse.ArgumentParser();p.add_argument("--scan",required=True,type=int,choices=B.SCANS)
    p.add_argument("--tag",default="extend1");p.add_argument("--begin",type=int,default=0);p.add_argument("--end",type=int,default=4)
    a=p.parse_args();run(a.scan,a.tag,a.begin,a.end)
