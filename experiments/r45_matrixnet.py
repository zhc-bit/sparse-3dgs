"""45G0. Image-only conditioning plus calibrated rays, with the official Matrix3D sampler.
No learned model is modified or redistributed. The 3D method consumes only supplied source observations.
"""
from pathlib import Path
from unittest.mock import patch
import time,hashlib,zipfile,sys,os,ast,json
import numpy as np
import torch
import torch.nn.functional as F
from . import r45_matrixfiles as C,r45_matrixcam as A

PIN="df35b0880da788f378a17b7b6d5ffb4f04b5b0d8616dbb6a5bffdaacc9addfe6"
digest=lambda x:hashlib.sha256(x).hexdigest()
def proof():
    assert __debug__ and os.environ["HF_HUB_OFFLINE"]=="1" and os.environ["TRANSFORMERS_OFFLINE"]=="1"
    C.source()
    x=C.path("source-proof.json").read_bytes()
    assert digest(x)==PIN and C.manifest()==json.loads(x)["files"]
    d=C.HOME/"external"/"m3d-diffusers031"
    assert d.resolve(strict=True)==d and C.HOME in d.parents
    with zipfile.ZipFile(C.path("diffusers-0.31.0-py3-none-any.whl")) as z:
        names={n for n in z.namelist() if n.startswith("diffusers/") and n.endswith(".py")}
        assert names=={str(k.relative_to(d)) for k in (d/"diffusers").rglob("*.py")}
        for name in names:
            f=d/name
            assert f.resolve()==f and f.read_bytes()==z.read(name)
    sys.path[:0]=[str(d),str(C.CODE)]
    import diffusers
    assert diffusers.__version__=="0.31.0" and Path(diffusers.__file__).is_relative_to(d)
    print("M3D_ASSETS",PIN,len(names),flush=True)
def sampler():
    path=C.CODE/"model/inference/ddpm.py"
    tree=ast.parse(path.read_bytes(),filename=str(path));body=[]
    for n in tree.body:
        if isinstance(n,ast.Import) and n.names[0].name=="ipdb":continue
        body.append(n)
    assert len(body)+1==len(tree.body)
    tree.body=body
    s={}
    exec(compile(tree,str(path),"exec"),s)
    s["tqdm"]=lambda iterable:iterable
    return s["inference_ddpm_call_varmod"]
def news():
    from omegaconf import OmegaConf
    from model.dit import DiT,HunyuanDiT2DModel as H
    cfg=OmegaConf.load(C.CODE/"configs/config_stage3.yaml")
    cfg.used_modalities={k:cfg.modalities[k] for k in cfg.data.modalities}
    assert list(cfg.used_modalities)==["rgb","ray","depth","local_caption","global_caption"]
    def init(cls,url,subfolder):
        assert url==cfg.model.decoder_url and subfolder=="transformer"
        return cls.from_config(json.loads(C.path("hunyuan/transformer/config.json").read_bytes()))
    torch.serialization.add_safe_globals([set])
    try:
        weights=torch.load(C.path("matrix3d_512.pt"),weights_only=True,mmap=True,map_location="cpu")["module"]
    finally:torch.serialization.clear_safe_globals()
    assert len(weights)==1893 and sum(v.numel() for v in weights.values())==1861730742
    assert all(t.dtype==torch.bfloat16 for t in weights.values())
    with patch.object(H,"from_pretrained_with_holistic_modification",classmethod(init)):
        net=DiT(modalities=cfg.used_modalities,**cfg.model)
    a,b=net.load_state_dict(weights,strict=True,assign=True)
    assert not a and not b
    print("M3D_STRICT",len(weights),len(a),len(b),flush=True)
    return cfg,net.eval().requires_grad_(False)
def record(value):
    if isinstance(value,dict):return {k:record(v) for k,v in sorted(value.items())}
    x=value.detach().cpu().contiguous().numpy() if torch.is_tensor(value) else np.ascontiguousarray(value)
    assert np.isfinite(x).all()
    return [str(x.dtype),list(x.shape),digest(x.tobytes())]
def tag(x):
    return digest(json.dumps(record(x),sort_keys=True).encode())
class Runner:
    def __init__(self):
        proof()
        from diffusers import AutoencoderKL,DDPMScheduler
        from transformers import Dinov2Model
        assert torch.cuda.device_count()==1
        self.device=torch.device("cuda",0);self.dtype=torch.float16
        self.call=sampler()
        self.cfg,net=news()
        def gpu(z):return z.eval().requires_grad_(False).to(device=self.device,dtype=self.dtype)
        self.net=gpu(net)
        self.scheduler=DDPMScheduler.from_pretrained(str(C.ROOT/"hunyuan/scheduler"),local_files_only=True)
        assert self.scheduler.config.prediction_type=="v_prediction" and self.scheduler.config.steps_offset==1
        def load(cls,sub):
            m,info=cls.from_pretrained(str(C.ROOT/sub),local_files_only=True,use_safetensors=True,
                       torch_dtype=self.dtype,output_loading_info=True,low_cpu_mem_usage=False)
            assert all(not v for v in info.values()),str(info)[:240]
            return gpu(m)
        self.vae=load(AutoencoderKL,"hunyuan/vae")
        self.dino=load(Dinov2Model,"dinov2")
        print("M3D_LOADED",self.vae.config.scaling_factor,torch.cuda.max_memory_allocated(),flush=True)
    @torch.no_grad()
    def encode(self,rgb,seed):
        t=torch.as_tensor(np.ascontiguousarray(rgb),device=self.device).permute(0,3,1,2).float()/255.
        x=((t-.5)/.5).to(self.dtype)
        y=((F.interpolate(t,size=(896,896),mode="bilinear",align_corners=False,antialias=True)-.5)/.5).to(self.dtype)
        patches=self.dino(y).last_hidden_state[:,1:,:]
        assert patches.shape==(len(rgb),4096,768)
        z=patches.transpose(1,2).reshape(len(rgb),768,64,64)
        g=torch.Generator(device=self.device).manual_seed(seed)
        v=self.vae.encode(x).latent_dist.sample(generator=g)*self.vae.config.scaling_factor
        c=torch.cat([z,v],dim=1)
        assert c.shape==(len(rgb),772,64,64) and torch.isfinite(c).all()
        return c
    @torch.no_grad()
    def prepare(self,features,rays,seed,joint=True):
        nsrc=len(features);n=len(rays)
        assert 3<=nsrc<n<=8 and rays.shape==(n,6,32,32) and nsrc in [3,5]
        d=self.device;typ=self.dtype
        def flags(a,b):return torch.tensor([[a]*nsrc+[b]*(n-nsrc)],device=d)
        mods=dict(rgb=flags(0,1),ray=flags(0,0),depth=flags(-1,1 if joint else -1),
                  local_caption=flags(-1,-1),global_caption=flags(-1,-1))
        z=lambda c,s:torch.zeros((1,n,c,s,s),device=d,dtype=typ)
        f=z(772,64);f[0,:nsrc]=features
        r=torch.tensor(rays,device=d,dtype=typ).unsqueeze(0)
        r[:,:,:3]*=1.8;r[:,:,3:]=(r[:,:,3:]+.1)*2.7
        conds=dict(rgb=f,ray=r,depth=z(2,128))
        assert torch.count_nonzero(f[:,nsrc:])==0 and torch.count_nonzero(conds["depth"])==0
        g=torch.Generator(device=d).manual_seed(seed)
        noise=lambda c,s:torch.randn((1,n,c,s,s),device=d,dtype=typ,generator=g)
        gens=dict(rgb=noise(4,64),ray=noise(6,32),depth=torch.cat([noise(1,128),z(1,128)+1],dim=2))
        return dict(view_id=torch.arange(n,device=d).view(1,-1),mods_flags=mods,conds=conds,gens=gens)
    @torch.no_grad()
    def infer(self,features,rays,seed,joint=True,steps=50):
        data=self.prepare(features,rays,seed,joint)
        pin=tag(data);nsrc=len(features)
        print("M3D_INPUT",len(rays),seed,steps,pin,flush=True)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t=time.monotonic()
        torch.manual_seed(seed+1000000)
        start_state=tag(torch.cuda.get_rng_state())
        out=self.call(self.net,self.scheduler,self.device,data=data,num_inference_steps=steps,guidance_scale=1.5,cfg=self.cfg)
        assert start_state!=tag(torch.cuda.get_rng_state())
        y=out["gens"]
        for mod in ["rgb","ray","depth"]:
            mask=y[mod+"_mask"]
            assert torch.equal(mask,(data["mods_flags"][mod]==1)),(mod,mask)
        latent=y["rgb"][0,nsrc:]
        v=self.vae.decode(latent/self.vae.config.scaling_factor).sample
        rgb=((v.float()+1)*.5).clamp(0,1).permute(0,2,3,1).contiguous().cpu().numpy()
        disp=y["depth"][0,nsrc:,0].float().cpu().numpy() if joint else None
        elapsed=time.monotonic()-t
        assert np.isfinite(rgb).all() and rgb.shape==(len(rays)-nsrc,512,512,3)
        if joint:assert np.isfinite(disp).all() and disp.shape==(len(rgb),128,128)
        meta=dict(pin=pin,rng=start_state,finish=tag(torch.cuda.get_rng_state()),rgb=tag(rgb),
                disp=tag(disp) if joint else None,seconds=elapsed,peak=torch.cuda.max_memory_allocated())
        print("M3D_OUTPUT",len(rgb),round(elapsed,4),meta["peak"],meta["rgb"],flush=True)
        return rgb,disp,meta
def synthetic():
    K,E,boxes,_,_,_=next(A.known())
    r,D,c,err,cond=A.directions(K[:4],E[:4])
    y,x=np.mgrid[:512,:512]
    xy=np.stack((x+.5,y+.5,np.ones_like(y)),-1)
    images=[]
    for k,e,box in zip(K[:3],E[:3],boxes):
        v=xy@np.linalg.inv(k).T@np.linalg.inv(e[:3,:3]).T
        o=-np.linalg.solve(e[:3,:3],e[:3,3]);p=o[None,None]+v*((.1-o[2])/v[:,:,2:])
        a=p[:,:,0];b=p[:,:,1]
        grid=np.mod(np.floor(a*10)+np.floor(b*10),2.)
        z=np.stack([.5+.3*np.sin(a*12),.2+.6*grid,.5+.3*np.cos(b*8)],axis=-1)
        t,l,h,w=box;m=np.zeros((512,512,3),dtype="u1")
        m[t:t+h,l:l+w]=np.round(z[t:t+h,l:l+w]*255.).astype("u1")
        images.append(m)
    return np.stack(images),r
def selftest():
    model=Runner()
    src,rays=synthetic();seed=459001;outputs=[];sign=[]
    for value in (0,255):
        images=np.concatenate([src,np.full_like(src[:1],value)])
        depths=np.full((4,128,128),value/127.,"f4")
        a=tag(dict(rgb=images,depth=depths));sign.append(a)
        assert images.shape[0]==len(rays) and np.all(depths==depths[0,0,0])
        feats=model.encode(images[:3],seed)
        assert feats.shape[0]==3
        print("M3D_DECOY",value,a,tag(feats),flush=True)
        y,d,info=model.infer(feats,rays,seed,joint=True,steps=50)
        assert np.std(y)>1.e-4 and np.std(d)>1.e-4
        outputs.append((y,d,info))
    assert sign[0]!=sign[1]
    x,y=outputs
    for key in ("pin","rng","finish","rgb","disp"):
        assert x[2][key]==y[2][key],key
    assert all(np.array_equal(u,v) for u,v in zip(x[:2],y[:2]))
    print("M3D_G0_PASS",x[2]["pin"],x[2]["rgb"],x[2]["disp"],float((x[1]>0).mean()),flush=True)
if __name__=="__main__":
    selftest()
