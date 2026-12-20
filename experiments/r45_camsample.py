"""Historical E1 CamI2V control with identical metric commands, assigned per-trial budget and full FOV."""
from . import r45_vbook as B
from .r45_vbook import Path,sha,np,time,traceback,hashlib,sys
import cv2,torch
E=B.HOME.parent.parent/"sparse-e1-20261208"
SRC=E/"external/CamI2V";CHECK=E/"models/256_cami2v.pt"
PIN={"cami.py":"fd8aafae6e8d75082348257c5c51dcd94eef4bfa39be47ba2b97678a870b50be",
     "preflight.py":"99f022c249d65aa08c3f00339c1711b5b09875cabea64905a327c5e391cf0dfd",
     "__init__.py":"5db36a80e6b3d706359b55956d31d4de670dfef776e981b128e92243d02f8bf8"}
for p in [SRC,CHECK,E/"code/e1"]:assert p.resolve()==p and p.exists()
for k,v in PIN.items():assert hashlib.sha256((E/"code/e1"/k).read_bytes()).hexdigest()==v
sys.path.insert(0,str(E/"code"))
from e1 import cami as C
assert Path(C.__file__).resolve()==E/"code/e1/cami.py"
def prepare(n,arm,seed):
    rgb,f,g=B.guide(n,arm)
    ref=cv2.resize(rgb[0,:,128:896],(256,192),interpolation=cv2.INTER_AREA)
    ref=cv2.copyMakeBorder(ref,32,32,0,0,cv2.BORDER_CONSTANT)
    with np.load(f) as cam:
        w=cam["poses"][B.ARMS.index(arm)].astype("f8");K=cam["K"].astype("f8");x=cam["anchor"]
    e=w@np.linalg.inv(w[0]);e[0]=np.eye(4)
    aff=np.array([[1/3.,0.,-128/3.+.5/3.-.5],[0.,1/3.,32.+.5/3.-.5],[0.,0.,1.]])
    k=aff@K
    pix=lambda x:x[...,:2]/x[...,2:3]
    xh=np.column_stack((x,np.ones(len(x))))
    v=(xh@w.transpose(0,2,1))[:,:,:3]@K.T
    ch=xh@w[0].T
    a=(ch@e.transpose(0,2,1))[:,:,:3]@k.T
    err=float(abs(pix(a@np.linalg.inv(aff).T)-pix(v)).max())
    assert err<.001 and not ref[:32].any() and not ref[-32:].any()
    ref,k,e=C._validate(ref,k,e,seed,1.)
    g.update(model_input=hashlib.sha256(ref.tobytes()).hexdigest(),K=k.tolist(),relative=e.tolist(),affine=aff.tolist(),max_error=err)
    return ref,k,e,g
def model():
    meta={};C._verify(SRC,CHECK,meta)
    assert meta["checkpoint_sha256"]=="d2535497c3079465a139264e4f6a099d9603f5df1d8714f0220b59d55bb267a9"
    sys.path.insert(0,str(SRC))
    from omegaconf import OmegaConf
    from pytorch_lightning import seed_everything
    from utils.utils import instantiate_from_config
    t=time.monotonic()
    cfg=OmegaConf.load(SRC/C.CONFIG)
    m=instantiate_from_config(cfg.model).half().eval().requires_grad_(False)
    state=torch.load(CHECK,map_location="cpu",weights_only=True)
    for key in ("module","state_dict"):
        if key in state:state=state[key];break
    state={k.replace("framestride_embed","fps_embedding"):v for k,v in state.items()}
    z=m.load_state_dict(state,strict=True);assert not z.missing_keys and not z.unexpected_keys
    count=len(state);del state
    m.uncond_type="negative_prompt";C._align_ray_centres(m)
    m.to("cuda:0");torch.cuda.synchronize()
    print("CAM_READY",count,round(time.monotonic()-t,3),torch.cuda.max_memory_allocated(),flush=True)
    return m,meta,seed_everything
@torch.no_grad()
def main():
    n,pairs=B.slots(B.argparse.ArgumentParser())
    seen=[prepare(n,a,B.SEEDS[0])[3] for a in B.ARMS]
    assert len(set(s["model_input"] for s in seen))==1
    print("CAM_VALIDATE",n,seen[0]["model_input"],max(x["max_error"] for x in seen),flush=True)
    for a,seed in pairs:assert not B.dest("cami2v",n,a,seed).exists()
    m,meta,set_seed=model()
    assert m.training is False
    for arm,seed in pairs:
        t=time.monotonic();d=B.dest("cami2v",n,arm,seed)
        ref,k,e,p=prepare(n,arm,seed);set_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        batch=C._batch(torch,ref,k,e,torch.device("cuda:0"))
        req=dict(model="cami2v",weight=meta["checkpoint_sha256"],scan=n,arm=arm,seed=seed,prompt=C.PROMPT,config=C.PARAMS,scale=1.,
                 torch=str(torch.__version__),external=PIN,source=C.SOURCES,revision=C.COMMIT,
                 code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,B.__file__)},**p)
        d.mkdir(parents=True,exist_ok=False);B.write(d/"request.json",req)
        print("CAM_BEGIN",n,arm,seed,flush=True)
        try:
            torch.cuda.synchronize();t1=time.monotonic()
            with torch.autocast("cuda",dtype=torch.float16):
                y=m.log_images(batch,cond_frame_index=batch["cond_frame_index"].clone(),trace_scale_factor=1.,
                               result_dir=str(d),**C.PARAMS)
                x=y["samples"]
            torch.cuda.synchronize();t2=time.monotonic()
            assert tuple(x.shape)==(1,3,16,256,256)
            peak=torch.cuda.max_memory_allocated()
            sig=B.output(d,x[0].permute(1,2,3,0),dict(seconds=t2-t1,prepare=t1-t,peak=peak),torch)
            print("CAM_DONE",n,arm,seed,round(t2-t1,2),peak,sig,flush=True)
            del x,y,batch
        except BaseException:
            B.write(d/"failed.json",dict(failure=traceback.format_exc(),seconds=time.monotonic()-t));raise
if __name__=="__main__":
    assert __debug__;cv2.setNumThreads(1);main()
