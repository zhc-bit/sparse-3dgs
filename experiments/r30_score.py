"""30B1. Frozen CamI2V as a conditional denoising test, with no reverse diffusion samples.
Motion truth is fixed by forward rendering. No hallucinated trajectories enter the camera channel.
"""
import argparse,sys,os,hashlib,time,json,csv
from pathlib import Path
import numpy as np
from unittest.mock import patch
from e1 import cami
from .r29_sample import sha,scoped
STEPS=(100,300,500,700)
SEEDS=(300601,300607)
MOTION=('ask','opposite','reverse','rotate','still','permute','tone','loop')
COND=('ask','opposite','reverse','rotate','still')
def put(p,obj):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def read(p):return json.loads(p.read_text())
def data(p,info,f):
    path=scoped(p/f);assert sha(path)==info['files'][f],f
    with np.load(path) as a:return {k:a[k] for k in a}
def table(p,x):
    t=p.with_name(p.name+'.tmp')
    with open(t,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
    t.replace(p)
def save(p,**x):
    t=p.with_name(p.name+'.tmp.npz');np.savez_compressed(t,**x);t.replace(p)
def digest(x):
    if not isinstance(x,np.ndarray):x=x.detach().contiguous().cpu().numpy()
    return hashlib.sha256(x.tobytes()).hexdigest()
def mode_codec(model):
    def f(posterior,noise=None):
        assert noise is None
        import torch
        z=posterior if isinstance(posterior,torch.Tensor) else posterior.mode()
        return model.scale_factor*z
    return f
def movie(torch,imgs):
    assert imgs.shape==(16,256,256,3) and imgs.dtype==np.uint8
    return torch.from_numpy(np.ascontiguousarray(imgs)).float().to('cuda').permute(3,0,1,2).contiguous()[None]/127.5-1.
def embed(torch,model,imgs):
    z=model.encode_first_stage(movie(torch,imgs))
    assert z.shape==(1,4,16,32,32) and torch.isfinite(z).all()
    return z.contiguous()
def condition(torch,model,ref,K,C):
    # Do not expose the alternative sequence to any conditioning branch.
    ref,K,C=cami._validate(ref,K,C,SEEDS[0],1.)
    batch=cami._batch(torch,ref,K,C,torch.device('cuda:0'))
    torch.manual_seed(300001)
    z,c,fs=model.get_batch_input(batch,random_uncond=False,return_fs=True,rand_cond_frame=False,
        cond_frame_index=batch['cond_frame_index'],enable_camera_condition=True,trace_scale_factor=1.)
    assert 'camera_condition' in c and 'c_concat' in c and 'c_crossattn' in c
    anchor=c['c_concat'][0]
    assert not model.interp_mode and torch.equal(anchor,anchor[:,:,:1].expand_as(anchor))
    assert torch.equal(anchor[:,:,:1],z[:,:,:1])
    if 'origin_z_0' in c:assert torch.equal(c['origin_z_0'],z)
    return c,fs.long(),dict(control=digest(C),reference=digest(ref),concat=digest(anchor),cross=digest(c['c_crossattn'][0]),frame_stride=int(fs[0]))
def noise(torch,z,t,seed):
    rng=torch.Generator(device='cuda').manual_seed(seed*1100+t)
    return torch.randn(z.shape,dtype=torch.float32,device='cuda',generator=rng)
def predict(torch,model,z,cond,fs,t,eps):
    tt=torch.tensor([t],device='cuda',dtype=torch.long)
    xt=model.q_sample(z.float(),tt,noise=eps)
    check=model.sqrt_alphas_cumprod[t].float()*z.float()+model.sqrt_one_minus_alphas_cumprod[t].float()*eps
    torch.testing.assert_close(xt,check,rtol=2.e-5,atol=2.e-5)
    p=model.apply_model(xt,tt,cond,fs=fs,enable_camera_condition=True).float()
    assert p.shape==eps.shape and torch.isfinite(p).all()
    return p
def score(torch,model,z,cond,fs,t,eps):
    p=predict(torch,model,z,cond,fs,t,eps)
    return (p-eps).square().mean(dim=1)[0]
def curriculum(torch,model,batch,scale,output,d,samples,n,info,kind='motion'):
    assert model.parameterization=='eps' and model.num_timesteps==1000 and not model.training
    assert model.encoder_type=='2d' and not any(x.requires_grad for x in model.parameters())
    assert abs(float(model.scale_factor)-.18215)<.0002
    torch.backends.cudnn.benchmark=False
    curves=[];receipts=[];files={};checks=[];start=time.monotonic()
    with patch.object(model,'get_first_stage_encoding',mode_codec(model)),model.ema_scope('read-only'):
        for family in samples:
            tag=family['id'];x=family['data'];ref=x['reference'];K=x['K'];cols=family['movies'];modes=family['conds']
            for k in cols:assert np.array_equal(family['rgb'][k][0],ref)
            z={k:embed(torch,model,family['rgb'][k]) for k in cols}
            first=z[cols[0]];same=max(float((v[:,:,:1]-first[:,:,:1]).abs().max()) for v in z.values())
            assert same<.003
            test=embed(torch,model,family['rgb'][cols[0]])
            err=float((first-test).abs().max());assert err<.003
            region=family['mask'].astype(float);assert region.shape==(16,256,256)
            mask=region.reshape(16,32,8,32,8).mean((2,4));mask[0]=0.
            valid=np.ones_like(mask);valid[0]=0.
            assert mask.sum()>0 and mask.max()<=1.
            save(d/(tag+'_latents.npz'),mask=mask,**{k:v.cpu().numpy() for k,v in z.items()})
            files[tag+'_latents.npz']=sha(d/(tag+'_latents.npz'))
            labels={}
            for mode in modes:
                c,fs,identity=condition(torch,model,ref,K,x['C_'+mode])
                check0=float((c['c_concat'][0][:,:,:1]-first[:,:,:1]).abs().max());assert check0<.003
                for p in ('reference','concat','cross','frame_stride'):assert labels.setdefault(p,identity[p])==identity[p]
                receipts.append(dict(scan=n,group=tag,condition=mode,**identity))
                table(d/'conditions.csv',receipts)
                for seed in SEEDS:
                    f=tag+'_'+mode+'_'+str(seed)+'.npz';p=d/f
                    stamp=dict(input=info['input'],code=info['code'],group=tag,condition=mode,seed=seed,hashes=identity)
                    status=d/(f+'.json')
                    if status.exists():
                        old=read(status);assert old['stamp']==stamp and old['sha256']==sha(p)
                        curves.extend(old['rows']);checks.extend(old['check']);files[f]=sha(p);files[status.name]=sha(status)
                        print('RESUME',n,tag,mode,seed,len(curves),flush=True)
                        continue
                    loss=[];aa=[];cc=[]
                    for t in STEPS:
                        eps=noise(torch,first,t,seed)
                        allmaps=[]
                        for index,k in enumerate(cols):
                            a=score(torch,model,z[k],c,fs,t,eps)
                            heat=a.float().cpu().numpy().astype(float)
                            assert heat.shape==mask.shape and np.isfinite(heat).all()
                            if index==0 and t==STEPS[0]:
                                b=score(torch,model,z[k],c,fs,t,eps)
                                e=float((a-b).abs().max())
                                cc.append(dict(scan=n,group=tag,condition=mode,seed=seed,first_diff=same,
                                    vae_repeat=err,anchor_diff=check0,repeat_max=e,repeat_mean=float((a-b).abs().mean())))
                            allmaps.append(heat.astype('f'))
                            aa.append(dict(scan=n,group=tag,route=family['route'],task=family['task'],condition=mode,seed=seed,
                                 t=t,case=k,first=float(heat[0].mean()),all=float(heat[1:].mean()),region=float((mask*heat).sum()/mask.sum()),
                                 other=float(((valid-mask)*heat).sum()/max((valid-mask).sum(),1.)),area=float(mask.sum()),
                                 rgb=digest(family['rgb'][k]),latent=digest(z[k]),noise=digest(eps)))
                        loss.append(allmaps)
                    save(p,loss=np.asarray(loss),steps=STEPS,cases=cols,mask=mask)
                    files[f]=sha(p);put(status,dict(stamp=stamp,sha256=files[f],rows=aa,check=cc))
                    files[status.name]=sha(status)
                    curves.extend(aa);checks.extend(cc)
                    table(d/'scores.csv',curves);table(d/'checks.csv',checks)
                    put(d/'progress.json',dict(last=f,files=files,seconds=time.monotonic()-start,rows=len(curves)))
                    print('SCORE',n,tag,mode,seed,len(curves),round(time.monotonic()-start,1),cc[0]['repeat_max'],flush=True)
                del c
            del z
    table(d/'scores.csv',curves);table(d/'checks.csv',checks)
    assert len(curves)==sum(len(f['movies'])*len(f['conds'])*len(SEEDS)*len(STEPS) for f in samples)
    for name in ['scores.csv','conditions.csv','checks.csv']:files[name]=sha(d/name)
    return dict(files=files,rows=len(curves),checks=len(checks),seconds=time.monotonic()-start,
         denoiser_calls=len(curves)+len(checks),epsilon=True,posterior='mode',scale_factor=float(model.scale_factor),synthetic_samples=0)
def load30(src,n,kind):
    q=read(src/'sealed.json');i=int(q['routes']['pilot']);a=data(src,q,f'route{i}.npz')
    assert digest(a['reference'])==q['reference']
    if kind=='motion':
        return [dict(id='r'+str(i),data=a,movies=MOTION,conds=COND,rgb={k:a['v_'+k] for k in MOTION},
                route=i,task=-1,mask=np.ones((16,256,256),bool))]
    assert kind=='local' and n in (40,106)
    assert sha(src/'tasks.csv')==q['files']['tasks.csv']
    items=[x for x in csv.DictReader(open(src/'tasks.csv')) if x['focus']=='1']
    assert len(items)==2
    z=[]
    for x in items:
        j=int(x['task']);assert int(x['route'])==i
        b=data(src,q,f'task{i}_{j}.npz')
        keys=('empty','add','near','far','texture','texnear','texfar','paint','blink')
        # The names texadd and texture refer to the same appearance held across the three depths.
        rgb={k:b['v_'+('texadd' if k=='texture' else k)] for k in keys}
        z.append(dict(id='r'+str(i)+'j'+str(j),route=i,task=j,data=a,movies=keys,conds=('ask','opposite','still'),
            rgb=rgb,mask=b['mask']))
    return z
def run(n,out,kind):
    start=time.monotonic();root=scoped(Path(os.environ['R30']));r1=scoped(Path(os.environ['R1']))
    assert Path.cwd().resolve().is_relative_to(root) and out.isalnum()
    src=root/'30B0'/f'scan{n}';d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    samples=load30(src,n,kind)
    a=samples[0]['data'];info=dict(scan=n,kind=kind,code=sha(Path(__file__)),input=sha(src/'sealed.json'),adapter=sha(Path(cami.__file__)),
               commit=cami.COMMIT,text=cami.PROMPT,seeds=SEEDS,steps=STEPS)
    repo=scoped(r1/'external/CamI2V');ckpt=scoped(r1/'models/256_cami2v.pt')
    meta={};cami._verify(repo,ckpt,meta)
    info['checkpoint']=meta['checkpoint_sha256']
    info['implementation']={k:sha(repo/k) for k in ['lvdm/models/ddpm3d.py','lvdm/models/samplers/ddim.py','CameraControl/base/base.py','CameraControl/CamI2V/cami2v.py']}
    print('BEGIN',n,kind,len(samples),info['commit'],info['checkpoint'],flush=True)
    put(d/'intent.json',info)
    def task(torch,model,batch,scale,output):
        return curriculum(torch,model,batch,scale,output,d,samples,n,info,kind)
    with patch.object(cami,'_sample',task):
        summary=cami._infer(repo,ckpt,a['reference'],a['K'],a['C_ask'],SEEDS[0],1.,d,meta)
    put(d/'sealed.json',dict(**info,**summary,elapsed=time.monotonic()-start,execution=meta))
    print('DONE',n,kind,summary['rows'],round(time.monotonic()-start,1),meta['peak_allocated_bytes'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=[24,37,40,106],required=True)
    p.add_argument('--out',required=True);p.add_argument('--kind',choices=['motion','local'],required=True);a=p.parse_args()
    for n in a.scan:run(n,a.out,a.kind)
