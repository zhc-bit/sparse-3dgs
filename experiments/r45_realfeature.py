"""R45B0. Test frozen image diffusion features for judging two real source views.
The model never emits an image. No camera-depth files or holdout scoring are imported.
"""
from . import r45_peakfit as A,r45_sdassets as S
from .r45_peakfit import M,P,R,rec,SOURCES,path,meta,np,cv2,argparse
import time,json,csv,os,gc
from pathlib import Path
import torch
from torch.nn import functional as F
TIMES=(261,61)
SEEDS=(451907,451921)
KEYS=['RGB','VAE','VAEshift']+[f't{t}u{i}{s}' for t in TIMES for i in (1,2,3) for s in ('','shift','a','b')]
def directory(n,tag):return path(n,tag,'45B-feature')
def registry(tag):
    assert tag.isalnum();return rec.checked(rec.base(45)/'results'/'45B-feature-lock'/tag)
def load():
    from transformers import CLIPTextModel,CLIPTokenizer
    from diffusers import AutoencoderKL,UNet2DConditionModel,DDPMScheduler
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
    ids=tokens('',padding='max_length',max_length=tokens.model_max_length,truncation=True,return_tensors='pt').input_ids
    embed=txt(ids.cuda())[0].half();assert embed.shape==(1,77,768)
    del txt
    vae=comp(AutoencoderKL,'vae',torch.float32);net=comp(UNet2DConditionModel,'unet',torch.float16)
    assert net.config.in_channels==9 and len(net.up_blocks)==4
    sched=DDPMScheduler.from_pretrained(str(S.ROOT/'scheduler'),local_files_only=True)
    scale=float(vae.config.scaling_factor)
    blank=vae.encode(torch.zeros((1,3,512,512),device='cuda')).latent_dist.mode()*scale
    assert torch.isfinite(blank).all()
    meta0=dict(model=S.REV,stamp=rec.sha(stamp),unet=net.config.in_channels,scale=scale,torch=str(torch.__version__),
        transformers=transformers.__version__,diffusers=diffusers.__version__,seed=list(SEEDS),timesteps=list(TIMES),
        ac=[float(sched.alphas_cumprod[t]) for t in TIMES],blank=M.sha(sh.cpu(blank)),embed=M.sha(sh.cpu(embed)))
    print('MODEL45B',round(R.now()-t,2),meta0,flush=True)
    return vae,net,sched,blank,embed,meta0
class sh:
    @staticmethod
    def cpu(v):return v.detach().contiguous().cpu().numpy()
def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32,device='cuda')
def sample(y,grid):
    return F.grid_sample(y.float(),grid,mode='bilinear',padding_mode='zeros',align_corners=False)
def similarity(y,uv,shift):
    field=y.float();field=field-field.mean((2,3),keepdim=True)
    if shift:field[1]=field[1].roll(field.shape[-1]//4,dims=-1)
    z=F.normalize(sample(field,uv),dim=1,eps=1.e-8)
    corr=(z[0]*z[1]).sum(0).mean(1)
    assert corr.shape==(97,) and torch.isfinite(corr).all()
    return sh.cpu(corr)
def test_coords(uv):
    y,x=torch.meshgrid(torch.arange(512,device='cuda'),torch.arange(512,device='cuda'),indexing='ij')
    t=torch.stack([x,y],0)[None].expand(2,-1,-1,-1).float()
    got=sample(t,uv).permute(0,2,3,1)
    err=float((got-((uv+1)*256.-.5)).abs().max());assert err<.001
    return err
def one(n,j,pt,im,K,E,proof,model):
    vae,net,sched,blank,embed,info=model
    centre,v=A.make(pt,E[1]);planes=centre+A.GRID[:,None,None]*v
    crops=[];where=[];record=[];curves={}
    for b in (0,2):
        p,z=P.project(planes.reshape(-1,3),K[b],E[b]);assert z.min()>.1
        p=p.reshape(97,81,2);origin=M.crop0(p[48,40]);x,y=origin
        pic=im[b][y:y+512,x:x+512].copy()
        row=proof[j,SOURCES[b]];assert int(row['x'])==x and int(row['y'])==y and M.sha(pic)==row['gt']
        crops.append(pic);loc=p-origin;where.append(loc);record.append(row['gt'])
    uv=(tensor(np.stack(where))+.5)/256.-1.
    assert uv.abs().max()<1.
    err=test_coords(uv)
    curves['RGB']=A.profile(planes,K,E,im)[0]
    pic=tensor(np.stack(crops)).permute(0,3,1,2).contiguous()/127.5-1.
    z=vae.encode(pic).latent_dist.mode()*info['scale']
    assert z.shape==(2,4,64,64) and torch.isfinite(z).all()
    for shift in (False,True):curves['VAE'+('shift' if shift else '')]=similarity(z,uv,shift)
    index=[0,0,1,1];z=z[index];c=embed.repeat(4,1,1)
    # Seeds differ across views even for one ensemble member.
    tensors=[];seeds=[]
    for b in (0,2):
        for seed in SEEDS:
            s=seed+n*100000+j*1000+b*100
            seeds.append(s)
            tensors.append(torch.randn((4,64,64),generator=torch.Generator(device='cuda').manual_seed(s),device='cuda'))
    noise=torch.stack(tensors)
    assert len(set(seeds))==4 and not torch.equal(noise[0],noise[2])
    mask=torch.ones((4,1,64,64),device='cuda')
    for t in TIMES:
        tt=torch.tensor([t]*4,device='cuda',dtype=torch.long)
        noisy=sched.add_noise(z,noise,tt)
        model_input=torch.cat([noisy,mask,blank.expand(4,-1,-1,-1)],dim=1).half()
        captured={}
        def tap(i):
            def save(_,args,y):captured[i]=y.detach()
            return save
        handles=[net.up_blocks[i].register_forward_hook(tap(i)) for i in (1,2,3)]
        try:
            prediction=net(model_input,tt,encoder_hidden_states=c,return_dict=False)[0]
            assert torch.isfinite(prediction).all() and set(captured)=={1,2,3}
        finally:
            for g in handles:g.remove()
        for i,x in captured.items():
            if j==0:print('FEATURE_LEVEL',n,t,i,tuple(x.shape),flush=True)
            assert x.shape[0]==4 and torch.isfinite(x).all()
            mean=(x[0::2].float()+x[1::2].float())*.5
            name=f't{t}u{i}'
            for key,y in [('',mean),('shift',mean),('a',x[0::2]),('b',x[1::2])]:
                curves[name+key]=similarity(y,uv,key=='shift')
        del x,y,mean,captured,prediction,handles
    assert set(curves)==set(KEYS)
    return np.stack([curves[k] for k in KEYS]),dict(scan=n,task=j,x0=record[0],x2=record[1],warp_error=err,
        noise=M.sha(sh.cpu(noise)),seeds='-'.join(map(str,seeds)),forwards=8)
@torch.no_grad()
def run(n,tag,model):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    pts,k,e,im=A.load(n);im[1]=None
    prev=path(n,'blind1','45A-masking')
    proof={(int(r['task']),int(r['source'])):r for r in csv.DictReader(open(prev/'inputs.csv'))}
    req=dict(tag=tag,scan=n,prior=A.PINS[str(n)],model=model[-1],methods=KEYS,positions=(A.GRID*1000.).tolist(),
        fit=[22,28],images_generated=0,**meta(__file__,S.__file__,A.__file__,M.__file__))
    d=directory(n,tag)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);files=[d/'request.json'];times=[];rows=[];curves=[]
    for j,x in enumerate(pts):
        f=d/f't{j:02d}.npz';receipt=f.with_suffix('.json')
        if not receipt.exists():
            begin=R.now();y,m=one(n,j,x,im,k,e,proof,model)
            with rec.produce(f) as w:np.savez_compressed(w,curves=y)
            rec.put(receipt,dict(sha=rec.sha(f),data=m,request=rec.sha(d/'request.json'),seconds=R.now()-begin))
        r=rec.read(receipt);rec.match(f,r['sha']);assert r['request']==rec.sha(d/'request.json')
        with np.load(f,allow_pickle=False) as q:y=q['curves']
        assert np.isfinite(y).all() and y.shape==(len(KEYS),97)
        times.append(dict(**r['data'],seconds=r['seconds']));curves.append(y);files.extend([f,receipt])
        for mode,c in zip(KEYS,y):
            b=int(c.argmax());off=A.GRID[b];far=np.abs(A.GRID-off)>=.006-1.e-10
            rows.append(dict(scan=n,task=j,mode=mode,index=b,step_mm=off*1000.,peak=float(c[b]),zero=float(c[48]),
                gap=float(c[b]-c[far].max()),centred=int(abs(off)<=.005),edge=int(b in (0,96))))
        print('PEAK_FEATURE',n,j,rows[-len(KEYS)+3]['step_mm'],round(R.now()-start,2),flush=True)
    assert len({q['noise'] for q in times})==len(pts)
    for name,items in [('estimates',rows),('timing',times)]:
        f=d/(name+'.csv');rec.table(f,items);files.append(f)
    rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated(),count=len(rows),samples=8*len(pts))
    rec.verify(d,req);print('FEATURE45',n,len(rows),len(pts)*8,rec.sha(d/'verified.json'),flush=True)
def seal(tag):
    stamps={};nrows=0;nsamples=0;models=set()
    for n in rec.DEV:
        d=directory(n,tag);v=rec.verify(d);r=v['request'];models.add(r['model']['stamp'])
        assert r['commit']==meta()['commit'] and r['scan']==n and r['prior']==A.PINS[str(n)]
        stamps[str(n)]=rec.sha(d/'verified.json');nrows+=v['count'];nsamples+=v['samples']
    assert len(models)==1 and nsamples==448 and nrows==len(KEYS)*56
    d=registry(tag);req=dict(stamps=stamps,tag=tag,model=models.pop(),samples=nsamples,count=nrows,**meta(__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('FEATURE_LOCK',tag,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true');a=p.parse_args()
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup();cv2.setNumThreads(1)
        with torch.no_grad():
            model=load()
            for n in a.scan:run(n,a.tag,model);gc.collect();torch.cuda.empty_cache()
