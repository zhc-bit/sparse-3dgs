"""R45C4. Predeclared replay on independent locations with matched new noise.
Keep denoising trajectories, sensor-ray shifts and measurement inputs separate.
"""
from . import r45_fresh as F
from .r45_fresh import H,G,A,J,B,rec,P,R,meta,np,argparse,time,SOURCES,patch,gc,torch,cv2,Path
def where(n,t):return B.path(n,t,'45C-freshguide')
def book(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45C-fresh-lock'/t)
def run(n,t,pts,lock,model):
    start=R.now();d=where(n,t);torch.cuda.reset_peak_memory_stats()
    r,q=F.get(n,pts,lock);X,part,_,pin=B.M.source(n)
    assert q['task']==pin and q['noise']==[F.seeds(n,b) for b in range(3)]
    req=dict(scan=n,tag=t,lock=lock,points=pts,models=J.MODES,work=[B.M.sha(x) for x in X.rgb],model=model[-1],
             **meta(__file__,H.__file__,A.__file__,B.__file__,J.__file__,F.__file__,G.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);files=[d/'request.json'];summary=[];fit=[];seq=[]
    sets={m:{} for m in J.MODES}
    for b in [1,0,2]:
        a=A.anchors(X,part,r,b);rgb=X.rgb[b];seeds=F.seeds(n,b)
        entry=R.now()
        with torch.no_grad():
            base,e,u=B.infer(model,rgb,seeds)
            again,e2,u2=B.infer(model,rgb,seeds)
        sec=(R.now()-entry)/2.;repeat=float(abs(base-again).max())
        assert np.array_equal(e,e2) and repeat<1.e-5,(n,b,repeat)
        for m in J.MODES:
            if m=='Replay':y,eps,steps=base,e,[]
            else:
                with patch.object(B,'seeds',F.seeds):
                    y,steps,eps,sec=J.sample(n,b,rgb,a,model,m)
                assert np.array_equal(eps,e) and float(np.mean(abs(y-base)))>1.e-6
            f=d/f'{m}-{b}.npz'
            with rec.produce(f) as w:np.savez_compressed(w,y=y)
            files.append(f);seq+=steps
            out,logs,sd=A.estimates(n,a,y,m);fit+=logs
            sets[m][b]={k:q for k,q in out.items() if not k.endswith('Q')}
            sets[m][b].update(noise=sd,near=a['ds'][:,0])
            mean=float(np.mean([x['anchor_mae'] for x in logs if x['shift']==0]))
            summary.append(dict(scan=n,b=b,model=m,mae=mean,max_change=float(abs(y-base).max()),seconds=sec,
                  noise=B.M.sha(eps),repeat=repeat,seeds='-'.join(map(str,seeds)),ash=B.M.sha(a['pts'])))
            print('NEW_GUIDE',n,b,m,round(mean,4),round(sec,3),repeat,flush=True)
    _,E=R.src.camera(n,SOURCES);pred=[];detail=[];count=[]
    for model_name,g in sets.items():
        cols={k:np.stack([g[v][k] for v in range(3)],axis=1) for k in g[1]}
        info,out,counts=H.proposals(n,r['label'],r['x'],r['ray'],cols,r['rgb'],model_name,E)
        count+=counts
        for i,cls in enumerate(r['label']):
            base=dict(scan=n,model=model_name,task=i,cls=int(cls))
            pred.append(dict(**base,**{k:float(x[i]) for k,x in out.items()}))
            detail.append(dict(**base,**{k:float(x[i]) for k,x in info.items()}))
    assert len(pred)==len(r['x'])*3 and len(seq)==300
    for k,z in [('summary',summary),('fit',fit),('trace',seq),('counts',count),('proposals',pred),('details',detail)]:
        f=d/(k+'.csv');rec.table(f,z);files.append(f)
    rec.seal(d,req,files,n=len(r['x']),forward=2400,unet_backward=600,decoder_backward=1200,
        seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('FRESH_DONE',n,rec.sha(d/'verified.json'),flush=True)
def seal(t,pts,h):
    d=book(t);pins={};total=0
    for n in rec.DEV:
        a=where(n,t);q=rec.verify(a);s=q['request']
        assert s['lock']==h and s['points']==pts and s['commit']==meta()['commit'] and s['scan']==n
        total+=q['n'];pins[str(n)]=rec.sha(a/'verified.json')
    req=dict(tag=t,book=pins,points=pts,lock=h,n=total,**meta(__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('FRESH_GUIDE_LOCK',rec.sha(d/'verified.json'),total,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--points',required=True)
    p.add_argument('--lock',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag,a.points,a.lock)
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
        for n in a.scan:run(n,a.tag,a.points,a.lock,model);gc.collect();torch.cuda.empty_cache()
