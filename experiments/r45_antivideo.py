"""45F12. Negate all 51 diffusion noise draws and retain a record of both signs. Conditioning fixed."""
from . import r45_vcmodel as M,r45_vbook as B
from .r45_vbook import Path,sha,np,time,traceback,hashlib,json,argparse
from unittest.mock import patch
from contextlib import ExitStack
from lvdm.models.samplers.ddim import DDIMSampler
from lvdm.common import noise_like
import gc
torch=M.torch
def digest(x):return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
class StopProbe(Exception):pass
def synth(model,z,seed,T,probe=False):
    assert T in (16,20)
    M.seed(seed)
    x=(torch.as_tensor(z[:T],device="cuda").float()/255.*2.-1.).permute(3,0,1,2)[None].contiguous()
    img=model.image_proj_model.forward;encode=model.encode_first_stage;random=torch.randn;sample=DDIMSampler.sample
    tailgen=torch.Generator(device="cuda").manual_seed(450000000+seed)
    info=dict(prefix=[],condition=[],extra=[],tokens=[],latent=[],base=[],tail=[])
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
        info["base"].append(digest(v));v=-v
        info["prefix"].append(digest(v))
        if T==16:return v
        end=random((1,4,4,72,128),generator=tailgen,**kw)
        info["tail"].append(digest(end));end=-end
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
        result=sample(self,*args,**kw)
        assert self.ddpm_num_timesteps==1000
        steps=np.array(self.ddim_timesteps)
        assert np.array_equal(steps[::-1],np.arange(999,0,-20)) and len(steps)==50
        return result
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
    for k in ("prefix","condition","tokens","latent","base"):
        assert x[k]==y[k],("prefix mismatch",k,len(x[k]),len(y[k]))
    assert len(y["extra"])==51 and len(x["extra"])==0
