"""25C0/C1. Causal calibration of a reference diffusion model on procedural counterfactuals only."""
import os,time,hashlib,json,argparse
from pathlib import Path
import numpy as np
import cv2,torch
from PIL import Image
from .r25_prepare import DEST,BASE,REV,PIPE,check,BLOBS
from . import real_anchor_surface as io
from .r6_weak_fast import table
PROMPT='remove degradation'
SEEDS=(25031,25037)
SHIFTS=(-.54,-.4,.4,.54)
LAYER=('empty','near','far','tone')
REF=('hidden','empty','near','far')
ALL=tuple(range(1,9));N=512
def load():
    assert os.environ['HF_HUB_OFFLINE']=='1' and os.environ['TRANSFORMERS_OFFLINE']=='1'
    seal=io.read(DEST/'verified.json')
    assert seal['ref']==REV and seal['pipe']==PIPE
    index={x['path']:x['sha256'] for x in seal['files']}
    for r in BLOBS+[dict(rfilename='pipeline_difix.py',blobId=PIPE)]:
        f=r['rfilename'];assert check(DEST/f,r)==index[f]
    from autoencoder_kl import AutoencoderKL
    from unet_2d_condition import UNet2DConditionModel
    from transformers import CLIPTokenizer,CLIPTextModel
    from diffusers import DDPMScheduler
    from pipeline_difix import DifixPipeline
    def component(cls,p):
        m,info=cls.from_pretrained(str(DEST/p),torch_dtype=torch.float32,local_files_only=True,use_safetensors=True,
                   low_cpu_mem_usage=False,output_loading_info=True)
        for field in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
            assert not info.get(field),(p,field,str(info.get(field))[:500])
        return m.eval()
    vae=component(AutoencoderKL,'vae');unet=component(UNet2DConditionModel,'unet')
    txt=component(CLIPTextModel,'text_encoder')
    tok=CLIPTokenizer.from_pretrained(str(DEST/'tokenizer'),local_files_only=True)
    sched=DDPMScheduler.from_pretrained(str(DEST/'scheduler'),local_files_only=True)
    model=DifixPipeline(vae,txt,tok,unet,sched,safety_checker=None,feature_extractor=None)
    model.set_progress_bar_config(disable=True)
    model.to('cuda')
    print('LOADED',REV,torch.__version__,len(index),flush=True)
    return model
def rgb(x):return np.rint(np.clip(x,0,255)).astype(np.uint8)
def render(n,t,kind):
    # Camera intrinsics f=512, center 255.5. All axes parallel. World lengths in metres.
    j,i=np.mgrid[:N,:N].astype(np.float32);a=(i-255.5)/512.;b=(j-255.5)/512.
    rng=np.random.default_rng(27250+n);pal=rng.uniform(.25,.87,(5,3))
    def marble(x,y,c,f):
        line=(np.sin(f*x+1.7*np.cos(9*y+n))+np.cos(f*.69*y+.8*np.sin(14*x+n)))*.12
        cross=(((x+.7)%(.29+.011*n)<.009)|((y+.4)%(.21+.012*n)<.009))
        return np.clip(c+line[...,None]-.15*cross[...,None]+.075*np.cos(x[...,None]*[14,9,21]+n),.06,.95)
    zbg=2.75+.025*n;zp=1.
    col=marble(t+a*zbg,b*zbg,pal[0],19+2*n)
    Z=np.full((N,N),zbg,np.float32)
    if kind!='empty':
        depth=(1.60+.012*n if kind in ('near','tone') else 2.08+.018*n)
        x=(t/depth+a)/.081;y=b/.117
        i1=np.abs(x);j1=np.abs(y)
        shape=i1**(2+(n%3)*2)+j1**(2+(n%3)*2)<=1
        spots=(np.sin((5+n)*x*np.pi+2*y)+np.cos((4+n)*y*np.pi+3*x))*.5
        lit=.06*np.cos(2*x-1)-.11*y
        u=pal[1 if kind!='tone' else 2]
        patch=np.clip(u+lit[...,None]+(.22 if n%2 else .08)*spots[...,None]
               +.13*np.sign(np.sin(3*x+6*y+n))[...,None],.08,.95)
        col[shape]=patch[shape];Z[shape]=depth
    cover=np.abs(t+a*zp)<=.142
    bar=marble(t+a*zp,b*zp,pal[3],53+n)
    col[cover]=bar[cover];Z[cover]=zp
    return rgb(col*255),Z
def synth(n,v):
    t=SHIFTS[v];raw=[render(n,t,k) for k in LAYER]
    clean=np.stack([x for x,z in raw]);z=np.stack([z for x,z in raw])
    assert np.array_equal(z[1],z[3]) and np.count_nonzero(z[1]!=z[0])>500
    ref=[render(n,0.,'empty')[0]]+[render(n,np.sign(t)*.62,k)[0] for k in LAYER[:3]]
    assert all(np.any(ref[1]!=x) for x in ref[2:])
    rng=np.random.default_rng(n*25000+v)
    h=rng.random((N//4,N//4));hole=cv2.resize((h<.055).astype('u1'),(N,N),interpolation=cv2.INTER_NEAREST)
    noise=rng.normal(0,2.5,(N,N,3));blurry=[];simple=[]
    for x in clean:
        y=rgb(cv2.GaussianBlur(x.astype(float),(7,7),1.6)+noise);y[hole>0]=0
        blurry.append(y);a=cv2.inpaint(y,hole,3,cv2.INPAINT_TELEA)
        simple.append(cv2.addWeighted(a,1.55,cv2.GaussianBlur(a,(5,5),1.),-.55,0))
    return dict(clean=clean,z=z,raw=np.stack(blurry),simple=np.stack(simple),ref=np.stack(ref),hole=hole)
def invisible(n):
    for t in [-.06,0.,.06]:
        a,b=render(n,t,'empty')
        for k in LAYER[1:]:
            c,d=render(n,t,k);assert np.array_equal(a,c) and np.array_equal(b,d)
@torch.inference_mode()
def produce(model,image,ref,seed):
    assert image.shape==ref.shape==(N,N,3)
    generator=torch.Generator(device='cuda').manual_seed(seed)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    y=model(prompt=PROMPT,image=Image.fromarray(image),ref_image=Image.fromarray(ref),num_inference_steps=1,
       timesteps=[199],guidance_scale=0.,generator=generator,output_type='np').images
    torch.cuda.synchronize();secs=time.monotonic()-t
    assert y.shape==(1,N,N,3) and np.isfinite(y).all() and np.std(y)>.001
    return rgb(y[0]*255.),secs,torch.cuda.max_memory_allocated()
def run(model,n,name,smoke):
    assert name.isalnum();d=BASE/name/f'syn{n}';d.mkdir(parents=True,exist_ok=True)
    assert not (d/'sealed.json').exists()
    invisible(n);source=io.sha(Path(__file__));st=time.monotonic();records=[];files={}
    for v,x in enumerate(SHIFTS):
        arr=synth(n,v);f=f'input{v}.npz'
        if not (d/f).exists():io.npz_atomic(d/f,**arr)
        else:
            with np.load(d/f) as z:assert all(np.array_equal(z[k],q) for k,q in arr.items())
        files[f]=io.sha(d/f)
        for s in SEEDS:
            for j,k in enumerate(LAYER):
                for h,r in enumerate(REF):
                    if smoke and (v!=0 or s!=SEEDS[0] or (j,h) not in [(0,0),(1,2)]):continue
                    fn=f'q_{v}_{s}_{j}_{h}';o=fn+'.npz';u=fn+'.json'
                    if (d/u).exists():
                        row=io.read(d/u);io.verified(d/o,row['sha'])
                        assert row['code']==source and row['input']==files[f] and row['file']==o
                    else:
                        pic,sec,mem=produce(model,arr['raw'][j],arr['ref'][h],s)
                        io.npz_atomic(d/o,pic=pic)
                        row=dict(scene=n,v=v,shift=x,seed=s,condition=k,reference=r,secs=sec,peak=mem,file=o,
                           sha=io.sha(d/o),code=source,input=files[f],pixel=hashlib.sha256(pic.tobytes()).hexdigest())
                        io.put(d/u,row)
                    files[o]=row['sha'];files[u]=io.sha(d/u);records.append(row)
            table(d/'outputs.csv',records)
            io.put(d/'progress.json',dict(inputs=files,done=len(records),code=source))
            print('CALL',n,v,s,len(records),round(time.monotonic()-st,3),flush=True)
        if smoke:break
    assert len(records)==(2 if smoke else 128)
    files['outputs.csv']=io.sha(d/'outputs.csv')
    io.put(d/'sealed.json',dict(scene=n,ref=REV,files=files,source=source,model=io.sha(DEST/'verified.json'),seconds=time.monotonic()-st,
           smoke=smoke,prompt=PROMPT,steps=[199],guidance=0.,count=len(records),dtype='float32',torch=torch.__version__))
    print('DONE',n,len(records),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=ALL)
    p.add_argument('--out',default='25C1');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();cv2.setNumThreads(1);torch.set_num_threads(2);torch.manual_seed(25030)
    torch.backends.cuda.matmul.allow_tf32=False
    for n in a.scan:invisible(n);synth(n,0)
    model=load()
    for n in a.scan:run(model,n,a.out,a.smoke)
