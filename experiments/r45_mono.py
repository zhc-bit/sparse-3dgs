"""R45C1. Frozen monocular relative depth, calibrated only downstream.
No depth referee or new-view target participates in inference. Model is read offline.
"""
from . import r45_depthassets as S
from .r45_realfeature import M,P,R,rec,SOURCES,path,meta,np,cv2,argparse,sh,tensor
import time,os,json,gc,torch
from pathlib import Path
from torch.nn import functional as F
STEPS=50
DRAWS=4
def dest(n,t):return path(n,t,'45C-relative')
def registry(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45C-relative-lock'/t)
def load():
    from transformers import CLIPTextModel,CLIPTokenizer
    from diffusers import AutoencoderKL,UNet2DConditionModel,DDIMScheduler
    import transformers,diffusers
    t=R.now()
    assert (diffusers.__version__,transformers.__version__)==('0.30.3','4.44.2')
    assert all(os.environ[k]=='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'))
    assert S.HOME==rec.base(45)
    stamp=S.path('source-proof.json')
    info=json.loads(stamp.read_bytes());assert info['revision']==S.REV and info['files']==S.manifest()
    def comp(cls,name,dtype):
        x,q=cls.from_pretrained(str(S.ROOT/name),torch_dtype=dtype,variant='fp16',use_safetensors=True,
            local_files_only=True,output_loading_info=True,low_cpu_mem_usage=False)
        for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
            bad=[p for p in q.get(k,[]) if str(p)!='text_model.embeddings.position_ids']
            assert not bad,(name,k,str(bad)[:160])
        return x.requires_grad_(False).eval().to('cuda')
    txt=comp(CLIPTextModel,'text_encoder',torch.float32)
    tokens=CLIPTokenizer.from_pretrained(str(S.ROOT/'tokenizer'),local_files_only=True)
    ids=tokens('',padding='do_not_pad',truncation=True,return_tensors='pt').input_ids
    embed=txt(ids.cuda())[0].half();assert embed.shape==(1,2,1024)
    del txt
    vae=comp(AutoencoderKL,'vae',torch.float32);net=comp(UNet2DConditionModel,'unet',torch.float16)
    assert net.config.in_channels==8 and net.config.out_channels==4
    sched=DDIMScheduler.from_pretrained(str(S.ROOT/'scheduler'),local_files_only=True,timestep_spacing='trailing')
    assert sched.config.prediction_type=='v_prediction' and not sched.config.clip_sample
    scale=float(vae.config.scaling_factor);assert abs(scale-.18215)<1.e-6
    sched.set_timesteps(STEPS,device='cuda');ts=sched.timesteps.tolist()
    assert ts==list(range(999,0,-20))
    meta0=dict(model=S.REV,stamp=rec.sha(stamp),unet=net.config.in_channels,scale=scale,torch=str(torch.__version__),
        transformers=transformers.__version__,diffusers=diffusers.__version__,timesteps=ts,
        spacing='trailing',prediction_type='v_prediction',tokens=ids.tolist(),embed=M.sha(sh.cpu(embed)))
    print('MARIGOLD',round(R.now()-t,3),meta0,flush=True)
    return vae,net,sched,embed,meta0
def prepare(vae,rgb,seeds):
    assert rgb.dtype==np.uint8 and rgb.shape==(504,672,3)
    pic=tensor(np.ascontiguousarray(rgb)).permute(2,0,1)[None]/127.5-1.
    zx=vae.encode(pic).latent_dist.mode()*vae.config.scaling_factor
    assert zx.shape==(1,4,63,84) and torch.isfinite(zx).all()
    eps=torch.cat([torch.randn(zx.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(v)) for v in seeds])
    return zx.expand(len(seeds),-1,-1,-1),eps
def decode(vae,z):
    y=vae.decode(z.float()/vae.config.scaling_factor,return_dict=False)[0]
    return (y.mean(dim=1).clamp(-1.,1.)+1.)*.5
def infer(model,rgb,seeds):
    vae,net,sched,embed,info=model
    zx,eps=prepare(vae,rgb,seeds)
    z=eps;context=embed.expand(len(z),-1,-1)
    for step in sched.timesteps:
        v=net(torch.cat([zx,z],1).half(),step,encoder_hidden_states=context,return_dict=False)[0].float()
        z=sched.step(v,step,z,eta=0.).prev_sample
    y=sh.cpu(decode(vae,z))
    return y,sh.cpu(eps),sh.cpu(z)
def seeds(n,b):return [453001+n*100+b*10+j for j in range(DRAWS)]
def run(n,tag,model):
    d=dest(n,tag);st=R.now();torch.cuda.reset_peak_memory_stats()
    X,part,h,pin=M.source(n);pics=np.stack(X.rgb)
    req=dict(scan=n,tag=tag,task=pin,model=model[-1],source=list(SOURCES),generated_views=0,
        noise=[seeds(n,b) for b in range(3)],photos=[M.sha(y) for y in pics],**meta(__file__,S.__file__,M.__file__,P.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);rows=[];outputs=[]
    for b,rgb in enumerate(pics):
        start=R.now();ys,e,z=infer(model,rgb,seeds(n,b));sec=R.now()-start
        assert np.isfinite(ys).all() and ys.shape==(DRAWS,504,672)
        for i,y in enumerate(ys):
            assert y.min()>=0 and y.max()<=1 and np.std(y)>.01
            rows.append(dict(scan=n,src=SOURCES[b],seed=seeds(n,b)[i],noise=M.sha(e[i]),last=M.sha(z[i]),result=M.sha(y),
                 seconds_per_batch=sec,low=float(y.min()),high=float(y.max()),mean=float(y.mean()),std=float(y.std())))
        outputs.append(ys)
        print('MONO_DEPTH',n,SOURCES[b],round(sec,3),round(float(ys.mean()),4),round(float(ys.std(0).mean()),4),flush=True)
    assert len(set(r['noise'] for r in rows))==3*DRAWS
    with rec.produce(d/'relative.npz') as w:np.savez_compressed(w,y=np.stack(outputs))
    rec.table(d/'draws.csv',rows)
    rec.seal(d,req,[d/x for x in ('request.json','draws.csv','relative.npz')],count=len(rows)*STEPS,
             seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('MONO_DONE',n,rec.sha(d/'verified.json'),flush=True)
def seal(t):
    d=registry(t);book={};tot=0
    for n in rec.DEV:
        p=dest(n,t);v=rec.verify(p);q=v['request'];assert q['commit']==meta()['commit']
        assert q==rec.read(p/'request.json') and q['model']['model']==S.REV and q['scan']==n
        assert q['noise']==[seeds(n,b) for b in range(3)]
        with np.load(p/'relative.npz',allow_pickle=False) as f:assert f['y'].shape==(3,DRAWS,504,672)
        book[str(n)]=rec.sha(p/'verified.json');tot+=v['count']
    assert tot==2400
    req=dict(tag=t,book=book,denoising_samples=tot,**meta(__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('MONO_LOCK',rec.sha(d/'verified.json'),tot,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV);a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup()
        with torch.no_grad():
            model=load()
            for n in a.scan:run(n,a.tag,model);gc.collect();torch.cuda.empty_cache()
