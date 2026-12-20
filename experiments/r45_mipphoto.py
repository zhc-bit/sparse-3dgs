"""44G13-M image-only diagnostic on fixed K hole canvases.
World geometry and test photographs are inaccessible through the inputs.
No results from this study enter DTU control or surface experiments.
"""
from . import r45_realfeature as F,r45_sdassets as S
from .r45_realfeature import rec,torch,cv2,np,R,argparse,Path,os,gc
import hashlib,csv,time
PINS={"bonsai5":"9fec16581ccbd064dd9f6af0689be97d7da4edcaacaa71c10c85040c056cf766","garden5":"218e81731c397f0d150036ffb61f0294c8dee65d422a0afdd95bc74dad1772cd","bonsai3":"7c24a971558c37e5eeb1057f6f71329fae93056dae9ce0c1345511d19799a600","garden3":"f8b628c3ee0c11e954bde89bea4375311ac5537d48b10e2662d8cea956d65acc"}
SEEDS=(441301,441307)
STEPS=50
def root(tag,n,sc):
    assert tag.isalnum() and sc in ("bonsai","garden") and n in (5,3)
    return rec.checked(rec.base(45)/"results/44G13-photo"/tag/(sc+str(n)))
def read(sc,n):
    d=rec.checked(rec.base(44)/f"mip{n}"/"proposals"/sc/"canvas1")
    rec.match(d/"verified.json",PINS[sc+str(n)]);m=rec.verify(d)["request"]
    assert m["tag"]=="canvas1" and m["side"]==512 and m["inputs"]==n and m["scene"]==sc
    with (d/"selected.csv").open() as f:sel=list(csv.DictReader(f))
    assert [int(x["index"]) for x in sel]==m["choice"] and [x["part"] for x in sel]==["near","wide"]
    return d,sel
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def setup():
    from diffusers import DDIMScheduler
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPImageProcessor
    vae,unet,train,_,emb,meta=F.load()
    sch=DDIMScheduler.from_pretrained(str(S.ROOT/"scheduler"),local_files_only=True)
    sch.set_timesteps(STEPS,device="cuda")
    assert sch.config.prediction_type=="epsilon" and len(sch.timesteps)==STEPS
    assert (sch.alphas_cumprod-train.alphas_cumprod).abs().max()<1.e-5
    check=StableDiffusionSafetyChecker.from_pretrained(str(S.ROOT/"safety_checker"),local_files_only=True,
          variant="fp16",use_safetensors=True,torch_dtype=torch.float32,low_cpu_mem_usage=False).eval().requires_grad_(False).cuda()
    proc=CLIPImageProcessor.from_pretrained(str(S.ROOT/"feature_extractor"),local_files_only=True)
    meta={k:v for k,v in meta.items() if k not in ("seed","timesteps","ac")}
    meta.update(scheduler="DDIM",eta=0,iterations=STEPS,steps=sch.timesteps.cpu().tolist(),prompt="",guidance=1.0,
         seeds=list(SEEDS),mode="latent_mode",checker=True)
    return vae,unet,emb,sch,check,proc,meta
def image(x):
    assert x.shape==(512,512,3) and x.dtype==np.float32 and x.min()>=0. and x.max()<=1.
    return torch.as_tensor(x,device="cuda").permute(2,0,1)[None].contiguous()*2.-1.
def condition(d,r,vae):
    f=d/("input"+r["index"]+".npz")
    with np.load(f,allow_pickle=False) as x:
        a=x["context"];m=x["mask"]
    assert m.shape==(512,512) and m.dtype==bool and m.any() and np.all(a[m]==.5)
    assert sha(m)==r["mask"] and sha(a)==r["context"]
    c=image(a)
    assert c[0,:,torch.as_tensor(m,device="cuda")].abs().max()==0.
    v=vae.encode(c).latent_dist.mode()*vae.config.scaling_factor
    z=torch.as_tensor(m,device="cuda")[None,None].float()
    z=torch.nn.functional.interpolate(z,(64,64),mode="nearest")
    assert z.sum()>0 and v.shape==(1,4,64,64) and torch.isfinite(v).all()
    return torch.cat([z,v],1).half()
def decode(z,va):
    y=va.decode(z/va.config.scaling_factor).sample
    assert torch.isfinite(y).all()
    return (y*.5+.5).clamp(0.,1.)[0].permute(1,2,0).contiguous().cpu().numpy()
def checkresult(x,checker,proc):
    from PIL import Image
    im=Image.fromarray(np.rint(x*255.).astype("u1"))
    pt=proc(images=[im],return_tensors="pt").pixel_values.cuda()
    checked,flags=checker(clip_input=pt,images=x[None].copy())
    assert len(flags)==1
    if flags[0]:return np.zeros_like(x),True
    assert np.array_equal(x,checked[0])
    return x,False
def sample(model,ctx,seed):
    va,net,embed,sch,check,proc,_=model
    generator=torch.Generator(device="cuda").manual_seed(seed)
    z=torch.randn((1,4,64,64),generator=generator,device="cuda",dtype=torch.float32)*sch.init_noise_sigma
    noise=sha(z.cpu().numpy())
    sch.set_timesteps(STEPS,device="cuda")
    for t in sch.timesteps:
        a=sch.scale_model_input(z,t).half()
        v=net(torch.cat((a,ctx),dim=1),t,encoder_hidden_states=embed).sample.float()
        z=sch.step(v,t,z,eta=0.).prev_sample
    img=decode(z,va)
    y,flag=checkresult(img,check,proc)
    return y,flag,noise
def save(path,**kwargs):
    with rec.produce(path) as f:np.savez_compressed(f,**kwargs)
def request(sc,n,j,tag,ctx,model):
    return dict(scene=sc,inputs=n,index=j,tag=tag,model=model[-1],source=PINS[sc+str(n)],ctx=sha(ctx.cpu().numpy()),
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,F.__file__,S.__file__,rec.__file__)})
def run(sc,n,model,tag,test):
    d,nexts=read(sc,n);dst=root(tag,n,sc);codes={};allrows=[]
    for v in nexts:
        j=int(v["index"]);va=model[0];m=condition(d,v,va)
        req=request(sc,n,j,tag,m,model);o=dst/f"image{j}"
        if test:
            print("PHOTO_READY",sc,n,j,int(m[:,0].sum()),req["ctx"][:12],flush=True)
            continue
        if not (o/"verified.json").exists():
            ids=[];files=[o/"request.json"];rec.put(files[0],req)
            for seed in SEEDS:
                g=o/f"seed{seed}";r=dict(**req,seed=seed)
                if not (g/"verified.json").exists():
                    assert not (g/"start.json").exists(),("interrupted, count attempt",sc,n,j,seed)
                    rec.put(g/"start.json",r)
                    t=R.now();torch.cuda.reset_peak_memory_stats()
                    img,flag,h=sample(model,m,seed);sec=R.now()-t;peak=torch.cuda.max_memory_allocated()
                    f=g/"prediction.npz";save(f,raw=img)
                    rec.seal(g,r,[f,g/"start.json"],seconds=sec,peak=peak,noise=h,blocked=flag,frame=sha(img))
                    print("PHOTO_SAMPLE",sc,n,j,seed,flag,round(sec,3),flush=True)
                stamp=rec.verify(g,r);ids.append(rec.sha(g/"verified.json"))
                files.extend([g/"prediction.npz",g/"start.json",g/"verified.json"])
            # Low is accessed for the VAE control only after both samples were recorded.
            with np.load(d/f"resize{j}.npz",allow_pickle=False) as a:base=a["base"]
            assert sha(base)==v["base"]
            y=decode(va.encode(image(base)).latent_dist.mode()*va.config.scaling_factor,va)
            f=o/"roundtrip.npz";save(f,vae=y);files.append(f)
            rec.seal(o,req,files,seeds=ids)
        rec.verify(o,req);codes[str(j)]=rec.sha(o/"verified.json")
        z=[]
        for seed in SEEDS:
            g=o/f"seed{seed}";b=rec.verify(g,dict(**req,seed=seed))
            z.append(b["noise"])
            allrows.append(dict(scene=sc,inputs=n,index=j,idx=v["idx"],part=v["part"],seed=seed,
              seconds=b["seconds"],peak=b["peak"],blocked=b["blocked"],noise=b["noise"],frame=b["frame"]))
        assert z[0]!=z[1]
    if test:return
    q=dict(tag=tag,inputs=n,scene=sc,pins=codes,source=PINS[sc+str(n)],seeds=list(SEEDS))
    f=dst/"calls.csv";rec.table(f,allrows);rec.seal(dst,q,[f]);rec.verify(dst,q)
    print("PHOTO_PIN",sc,n,rec.sha(dst/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("n",type=int,choices=(3,5));p.add_argument("--tag",default="photo1")
    p.add_argument("--test",action="store_true")
    a=p.parse_args();assert __debug__
    R.setup();cv2.setNumThreads(1)
    with torch.no_grad():
        model=setup()
        for scene in ("bonsai","garden"):run(scene,a.n,model,a.tag,a.test)
