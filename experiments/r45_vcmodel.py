"""45B3. Only the strictly matching, hash-pinned 16-frame model. Import and shape preflight does not sample."""
import hashlib,json,os,sys,time,torch
from pathlib import Path
from unittest.mock import patch
home=Path(os.environ["W45"]);assert home==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round45/job-18193332') and home.resolve()==home
src=home/"external"/"vc97"
def check():
 f=(src/"verified.json").read_bytes()
 assert hashlib.sha256(f).hexdigest()=="f3e0c5a72b198ef964fdb1163b22876d49414e02d7178f609606afc3b44f5a73"
 for name,h in json.loads(f)["files"].items():assert hashlib.sha256((src/name).read_bytes()).hexdigest()==h
check()
sys.path.insert(0,str(src))
import torch.utils.checkpoint
from omegaconf import OmegaConf
from utils.diffusion_utils import instantiate_from_config,image_guided_synthesis
import lvdm.models.ddpm3d as V,open_clip
assert src in Path(V.__file__).parents
def fresh():
 cfg=OmegaConf.load(str(src/"configs/inference_pvd_1024.yaml")).model
 assert cfg.params.unet_config.params.temporal_length==cfg.params.image_proj_stage_config.params.video_length==16
 cfg.params.unet_config.params.use_checkpoint=False
 # No network or external backbone weights. All tensors must come from the final strict state_dict.
 create=open_clip.create_model_and_transforms
 def bare(*args,**kwargs):
  kwargs["pretrained"]=None
  return create(*args,**kwargs)
 with patch.object(open_clip,"create_model_and_transforms",bare):model=instantiate_from_config(cfg)
 model=model.to("cuda:0");model.cond_stage_model.device="cuda:0";model.perframe_ae=True
 return model.eval()

from . import r45_vcassets as M
import argparse,random,numpy as np,gc
PROMPT="Rotating view of a scene"
def seed(n):
    random.seed(n);torch.manual_seed(n);np.random.seed(n);torch.cuda.manual_seed_all(n)
def auth():
    check()
    proof=json.loads(M.path("source-proof.json").read_bytes());p=M.path("model.ckpt")
    assert proof==dict(repo=M.NAME,revision=M.REV,files=M.manifest())
    return p,proof["files"][0]["sha256"]
def build():
    t=time.monotonic();p,h=auth();seed(440030)
    net=fresh()
    print("NETWORK",len(net.state_dict()),h,flush=True)
    try:weights=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
    except RuntimeError as err:
        if "mmap" not in str(err):raise
        weights=torch.load(p,map_location="cpu",weights_only=True)
    if "state_dict" in weights:w=weights["state_dict"]
    elif "module" in weights:w={k[16:]:v for k,v in weights["module"].items()}
    else:w=weights
    target=net.state_dict();old=set(w);expected=set(target)
    if old!=expected and any("framestride_embed" in k for k in old):
        w={k.replace("framestride_embed","fps_embedding"):v for k,v in w.items()}
    miss=sorted(expected-set(w));extra=sorted(set(w)-expected)
    print("KEYS",len(w),len(miss),len(extra),miss[:6],extra[:6],flush=True)
    assert not miss and not extra
    assert all(isinstance(x,torch.Tensor) and x.shape==target[name].shape for name,x in w.items())
    status=net.load_state_dict(w,strict=True)
    assert not status.missing_keys and not status.unexpected_keys
    del weights,w,target;gc.collect()
    net.eval();net.requires_grad_(False)
    assert net.model.conditioning_key=="hybrid" and net.model.diffusion_model.out_channels==4
    assert net.perframe_ae and not net.training
    torch.cuda.synchronize()
    print("MODEL_READY",h,len(net.state_dict()),round(time.monotonic()-t,2),torch.cuda.max_memory_allocated(),flush=True)
    return net,h
@torch.no_grad()
def test():
    model,h=build();seed(440030)
    img=torch.zeros(1,3,576,1024,device="cuda",dtype=torch.float32)
    with torch.autocast("cuda"):
        camera=model.image_proj_model(model.embedder(img))
        text=model.get_learned_conditioning([PROMPT])
        empty=model.get_learned_conditioning([""])
        context=torch.cat([text,camera],1)
    for a in (text,empty,camera):
        assert torch.isfinite(a).all()
    assert text.shape==empty.shape and not torch.equal(text,empty)
    assert camera.shape[1]==16*16 and context.shape[0]==1
    print("MODEL_COND",list(text.shape),list(camera.shape),list(context.shape),torch.cuda.max_memory_allocated(),flush=True)
    print("VC_COMPAT",h,flush=True)
if __name__=="__main__":
    assert __debug__;test()
