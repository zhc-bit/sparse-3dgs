"""R45C2. Huber scale-eliminated constraints on fixed visible K surfaces.
Paired noise replay, one gradient through the denoiser or a decoder-only ablation.
"""
from . import r45_dcalign as A
from .r45_dcalign import M,P,R,rec,SOURCES,path,meta,np,cv2,argparse,sh,tensor,torch,gc,B,G
from pathlib import Path
import time,csv
MODES=['Replay','Full','Dec']
def where(n,t):return path(n,t,'45C-guided')
def root(t):
    assert t.isalnum();return rec.checked(rec.base(45)/'results'/'45C-guided-lock'/t)
@torch.no_grad()
def fit(x,y):
    w=torch.ones_like(x)
    for i in range(5):
        m=w.sum(1,keepdim=True);u=(w*x).sum(1,keepdim=True)/m;v=(w*y).sum(1,keepdim=True)/m
        a=x-u;den=(w*a*a).sum(1,keepdim=True).clamp_min(1.e-9)
        s=((w*a*(y-v)).sum(1,keepdim=True)/den).clamp(.001,8.)
        c=v-s*u;w=.005/(s*x+c-y).abs().clamp_min(.005)
    return s,c
def sample(n,b,rgb,a,model,mode):
    vae,net,sched,embed,info=model;st=R.now();seq=[]
    with torch.no_grad():
        zx,eps=B.prepare(vae,rgb,B.seeds(n,b))
        context=embed.expand(len(eps),-1,-1)
        pts=torch.as_tensor(a['pts'],device='cuda',dtype=torch.long)
        az=tensor(a['az']).view(1,-1)
    z=eps.detach()
    for j,t in enumerate(sched.timesteps):
        start=R.now()
        z=z.detach().requires_grad_(True)
        with torch.set_grad_enabled(mode=='Full'):
            v=net(torch.cat([zx,z],1).half(),t,encoder_hidden_states=context,return_dict=False)[0].float()
        p=sched.step(v,t,z,eta=0.).pred_original_sample
        y=B.decode(vae,p)[:,pts[:,1],pts[:,0]]
        s,c=fit(y.detach(),az)
        error=s*y+c-az
        # Huber envelope with fixed positive affine nuisance parameters.
        loss=torch.nn.functional.smooth_l1_loss(s*y+c,az.expand_as(y),beta=.005,reduction='none').mean(1)
        g=torch.autograd.grad(loss.sum()*32.,z)[0].detach()/32.
        with torch.no_grad():
            rms=g.square().mean((1,2,3),keepdim=True).sqrt()
            assert torch.isfinite(rms).all() and (rms>0).all(),(n,b,mode,j,rms)
            # RMS <= 0.03 in standardized latent coordinates. Prevent a single edge dominating.
            strength=.03*(1.-.5*j/(B.STEPS-1))
            delta=strength*(g/rms).clamp(-4.,4.)
            z=sched.step(v.detach(),t,z.detach()-delta,eta=0.).prev_sample
            seq.append(dict(scan=n,cam=SOURCES[b],mode=mode,step=j,t=int(t),loss=float(loss.mean()),mae=float(error.abs().mean())*1000.,
                slope=float(s.mean()),rms=float(rms.mean()),change=float(delta.square().mean().sqrt()),seconds=R.now()-start))
        del g,p,y,v,error,loss
    with torch.no_grad():result=sh.cpu(B.decode(vae,z))
    assert result.shape==(B.DRAWS,504,672) and np.isfinite(result).all()
    return result,seq,sh.cpu(eps),R.now()-st
def run(n,t,model,allviews):
    d=where(n,t);st=R.now();torch.cuda.reset_peak_memory_stats()
    X,part,r,base=A.get(n)
    views=[1,0,2] if allviews else [1]
    req=dict(scan=n,tag=t,source=G.LOCK,prior=A.LOCK,models=MODES,views=views,model=model[-1],**meta(__file__,G.__file__,B.__file__,A.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);files=[d/'request.json'];seq=[];summary=[];fits=[]
    raw=list(csv.DictReader(open(B.dest(n,'mono1')/'draws.csv')))
    for b in views:
        a=A.anchors(X,part,r,b);rgb=X.rgb[b];seeds=B.seeds(n,b);noise=[q['noise'] for q in raw if int(q['src'])==SOURCES[b]]
        assert len(noise)==B.DRAWS
        start=R.now()
        with torch.no_grad():ref,e,last=B.infer(model,rgb,seeds)
        mx=float(abs(ref-base[b]).max())
        assert [M.sha(x) for x in e]==noise
        with torch.no_grad():again,e2,last2=B.infer(model,rgb,seeds)
        repeat=float(abs(ref-again).max())
        print('REPLAY',n,b,mx,float(abs(ref-base[b]).mean()),repeat,float(abs(ref-again).mean()),len(a['az']),flush=True)
        print('NOISE',M.sha(e),M.sha(e2),'FINAL',M.sha(last),M.sha(last2),flush=True)
        assert np.array_equal(e,e2) and repeat<1.e-5,repeat
        summary.append(dict(scan=n,b=b,model='repeat',mae=float(abs(ref-base[b]).mean()),max_change=mx,seconds=R.now()-start,noise=M.sha(e),repeat=repeat))
        for mode in MODES:
            if mode=='Replay':
                pred,steps,eps,sec=ref,[],e,(R.now()-start)*.5
            else:
                pred,steps,eps,sec=sample(n,b,rgb,a,model,mode)
                assert [M.sha(x) for x in eps]==noise and np.mean(abs(pred-ref))>1.e-6
            seq+=steps
            rows,logs=A.write(n,t,r,a,pred,mode);fits+=logs
            out=d/f'{mode}-{b}.npz';csvf=d/f'{mode}-{b}.csv'
            with rec.produce(out) as w:np.savez_compressed(w,y=pred)
            rec.table(csvf,rows);files.extend([out,csvf])
            mae=float(np.mean([x['anchor_mae'] for x in logs if x['shift']==0]))
            summary.append(dict(scan=n,b=b,model=mode,mae=mae,max_change=float(abs(pred-ref).max()),seconds=sec,noise=M.sha(eps)))
            print('GUIDE',n,b,mode,round(mae,4),round(sec,3),torch.cuda.max_memory_allocated(),flush=True)
    for label,data in [('trace',seq),('summary',summary),('fit',fits)]:
        f=d/(label+'.csv');rec.table(f,data);files.append(f)
    rec.seal(d,req,files,count=len(r['x']),forward=len(views)*4*B.STEPS*B.DRAWS,unet_backward=len(views)*B.STEPS*B.DRAWS,
        decoder_backward=len(views)*2*B.STEPS*B.DRAWS,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('GUIDED_DONE',n,rec.sha(d/'verified.json'),flush=True)
def seal(t,allviews):
    d=root(t);pins={};total=0
    for n in rec.DEV:
        a=where(n,t);q=rec.verify(a);s=q['request']
        assert s['prior']==A.LOCK and s['commit']==meta()['commit'] and s['scan']==n and s['views']==([1,0,2] if allviews else [1])
        total+=q['count'];pins[str(n)]=rec.sha(a/'verified.json')
    assert total==2323
    req=dict(tag=t,book=pins,prior=A.LOCK,source=G.LOCK,**meta(__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('GUIDED_LOCK',rec.sha(d/'verified.json'),total,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV);p.add_argument('--allviews',action='store_true')
    a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag,a.allviews)
    else:
        assert a.scan;R.setup()
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        print('BACKENDS',torch.backends.cudnn.version(),torch.backends.cudnn.deterministic,flush=True)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        from diffusers.models.attention_processor import AttnProcessor
        with torch.no_grad():model=B.load()
        model[0].set_attn_processor(AttnProcessor())
        model[1].set_attn_processor(AttnProcessor())
        for n in a.scan:run(n,a.tag,model,a.allviews);gc.collect();torch.cuda.empty_cache()
