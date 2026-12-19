"""R45C5. Matched interventions on the metric constraints, before access to the referee."""
from . import r45_freshguide as C,r45_ablatemask as T
from .r45_freshguide import F,H,G,A,J,B,rec,P,R,meta,np,argparse,time,SOURCES,patch,gc,torch,cv2,Path
from scipy.spatial import cKDTree
GUIDE='2e69ee706073ecedd9fd153c1d00070c96e4e50eb5f0474309c710de8ac1e466'
NEW='560bd92579b8c279110cb98ff8ece9d790c1e3f053605a527fa2aa17dbea84eb'
SAMPLES=('Original','Repeat')
def where(n,t,k):
    assert k in SAMPLES
    return B.path(n,t,'45C-withdraw')/k
def book(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45C-withdraw-lock'/t)
def get(n,k):
    if k=='Original':
        r=G.get(n);pin=G.LOCK
    else:
        r,_=F.get(n,'new1',NEW);pin=NEW
    return r,pin
def reference(n):
    d=J.root('guide3');rec.match(d/'verified.json',GUIDE)
    root=rec.verify(d)['request']
    a=J.where(n,'guide3');rec.match(a/'verified.json',root['book'][str(n)])
    h=rec.verify(a)
    assert h['request']['source']==G.LOCK
    v,=[x for x in H.records(a,h,'summary.csv') if x['model']=='Dec' and int(x['b'])==1]
    with np.load(a/'Dec-1.npz',allow_pickle=False) as f:y=f['y']
    return v['noise'],y
def run(n,t,k,model):
    st=R.now();d=where(n,t,k);torch.cuda.reset_peak_memory_stats()
    X,part,_,source=B.M.source(n);r,rpin=get(n,k)
    a=A.anchors(X,part,r,1);rgb=X.rgb[1];seed=4531711+2*n+int(k=='Repeat')
    drops,counts=T.partition(a['uv'],a['pts'],a['az'],seed)
    masks={'Base':a,**{key:T.remove(a,g) for key,g in zip(T.MODES,drops)}}
    assert len({len(masks[key]['az']) for key in T.MODES})==1
    rng=F.seeds if k=='Repeat' else B.seeds
    req=dict(tag=t,scan=n,group=k,source=source,locations=rpin,guide=GUIDE,seed=seed,noise=rng(n,1),model=model[-1],
        original=B.M.sha(a['pts']),metric=B.M.sha(a['az']),photo=B.M.sha(rgb),data=B.M.sha(r['x']),
        **meta(__file__,T.__file__,C.__file__,F.__file__,G.__file__,J.__file__,A.__file__,B.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);paths=[d/'request.json'];f=d/'anchors.npz'
    with rec.produce(f) as w:np.savez_compressed(w,uv=a['uv'],pts=a['pts'],az=a['az'],z=a['z'],drops=drops,label=r['label'])
    paths.append(f);rows=[];timing=[];sig=None
    print('WITHDRAW',n,k,len(a['pts']),len(drops[0]),counts,flush=True)
    for mode,mask in masks.items():
        with patch.object(B,'seeds',rng):
            y,seq,eps,sec=J.sample(n,1,rgb,mask,model,'Dec')
        e=B.M.sha(eps);assert len(seq)==50
        if sig is None:sig=e
        assert e==sig
        repeat=None
        if mode=='Base' and k=='Original':
            noise,orig=reference(n);assert noise==e
            repeat=float(np.max(abs(y-orig)))
            assert repeat<1.e-5,(n,repeat)
        f=d/(mode+'.npz')
        with rec.produce(f) as w:np.savez_compressed(w,y=y)
        paths.append(f)
        for x in seq:x.update(mask=mode,group=k)
        timing+=seq
        rows.append(dict(scan=n,group=k,mode=mode,seconds=sec,noise=e,used=len(mask['pts']),removed=len(a['pts'])-len(mask['pts']),
            mask=B.M.sha(mask['pts']),metric=B.M.sha(mask['az']),relative=B.M.sha(y),repeat=repeat,**counts))
        print('MASK_DONE',n,k,mode,round(sec,3),repeat,torch.cuda.max_memory_allocated(),flush=True)
    assert len(timing)==250
    for name,table in [('summary',rows),('trace',timing)]:
        f=d/(name+'.csv');rec.table(f,table);paths.append(f)
    rec.seal(d,req,paths,n=len(r['x']),forward=1000,decoder_backward=1000,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
    rec.verify(d,req)
    print('MASK_LOCK',n,k,rec.sha(d/'verified.json'),flush=True)
def seal(t):
    d=book(t);pins={};total=0
    for n in rec.DEV:
        for k in SAMPLES:
            p=where(n,t,k);v=rec.verify(p);q=v['request']
            assert q['scan']==n and q['commit']==meta()['commit'] and q['group']==k and q['tag']==t
            assert q['locations']==(G.LOCK if k=='Original' else NEW) and q['guide']==GUIDE
            pins[f'{n}-{k}']=rec.sha(p/'verified.json');total+=v['n']
    assert total==3981
    req=dict(tag=t,sets=pins,original=G.LOCK,fresh=NEW,n=total,**meta(__file__,T.__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('WITHDRAW_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--group',nargs='+',choices=SAMPLES,default=list(SAMPLES))
    a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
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
        for group in a.group:
            for n in a.scan:run(n,a.tag,group,model);gc.collect();torch.cuda.empty_cache()
