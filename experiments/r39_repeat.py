"""Stage-local repeatability controls. Neither historical images nor stored field estimates are imported."""
from .r39_input import *
from contextlib import contextmanager, ExitStack, nullcontext
from unittest.mock import patch
import random,re
PLANS39={'native':(False,False,False),'math':(False,True,False),
    'strict':(True,False,False),'strictmath':(True,True,False),
    'fp32':(False,False,True),'strict32':(True,True,True)}
def reset39(seed=601):
    random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
@contextmanager
def kernel39(name):
    strict,mathonly,full=PLANS39[name]
    old=(torch.are_deterministic_algorithms_enabled(),torch.backends.cudnn.deterministic,torch.backends.cudnn.allow_tf32)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    with ExitStack() as stack:
        try:
            torch.use_deterministic_algorithms(strict);torch.backends.cudnn.deterministic=strict
            torch.backends.cudnn.allow_tf32=False
            stack.enter_context(torch.backends.cuda.sdp_kernel(enable_flash=not mathonly,
                enable_math=True,enable_mem_efficient=not mathonly))
            if full:stack.enter_context(patch.object(torch,'autocast',lambda *args,**kw:nullcontext()))
            yield
        finally:
            torch.use_deterministic_algorithms(old[0]);torch.backends.cudnn.deterministic=old[1]
            torch.backends.cudnn.allow_tf32=old[2]
def unpack39(x,path=''):
    if torch.is_tensor(x):
        if x.is_floating_point() and x.numel():yield path,x
    elif isinstance(x,(list,tuple,dict)):
        for i,t in (x.items() if isinstance(x,dict) else enumerate(x)):
            yield from unpack39(t,path+'.'+str(i))
def watch39(model,store,log,isref,config,rep,n,stack):
    count={}
    def monitor(name):
        def hook(mod,inp,out):
            k=count.get(name,0);count[name]=k+1
            for suffix,a in unpack39(out):
                key=name+str(k)+suffix
                if isref:store[key]=a.detach().clone();continue
                b=store[key];assert b.shape==a.shape and a.dtype==b.dtype
                bad=int((a!=b).sum());delta=abs(a.float()-b.float()) if bad else None
                log.append(dict(scan=n,arm=config,rep=rep,layer=key,dtype=str(a.dtype),size=a.numel(),
                    changed=bad,peak=float(delta.max()) if bad else 0.,mae=float(delta.mean()) if bad else 0.))
        return hook
    top=model.model
    tracker=monitor('input')
    stack.callback(top.register_forward_pre_hook(lambda mod,inp:tracker(mod,(),inp)).remove)
    for name,sub in top.named_modules():
        last=name.rsplit('.',1)[-1]
        if (last in ('cam_enc','cam_dec','backbone','patch_embed','head','da3','da3_metric') or
            re.search(r'blocks[.]\d+$',name) or not name):
            stack.callback(sub.register_forward_hook(monitor(name or 'output')).remove)
def fingerprint39(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
@torch.no_grad()
def launch39(n,tag,api,model,arms):
    if saved39(n,tag,{},arms):return
    t=time.monotonic();d=out39(n,tag);files={};errors=[];rows=[];layers=[];first=None
    trip=prepare39(raw(n,SOURCES),'matched');size=trip[2][0].shape[:2]
    for config in arms:
        cache={};ref=None
        try:
            with kernel39(config):
                for rep in range(4):
                    reset39()
                    with ExitStack() as stack:
                        if rep in (0,1):watch39(model,cache,layers,rep==0,config,rep,n,stack)
                        a,stats=apply(model,api,trip,672,source_hw=size)
                    if rep==1:cache.clear()
                    if rep==0:ref=a
                    if first is None:first=a
                    v=abs(a['z']-ref['z'])*1000;self0=abs(a['z']-first['z'])*1000
                    assert np.array_equal(a['rgb'],first['rgb']) and np.array_equal(a['K'],first['K'])
                    rows.append(dict(scan=n,arm=config,rep=rep,hook=int(rep<2),**stats,
                        pose=fingerprint39(a['raw_e']),z=fingerprint39(a['z']),rgb=fingerprint39(a['rgb']),
                        different=int((v!=0).sum()),mae=float(v.mean()),maximum=float(v.max()),
                        pose_peak=float(abs(a['raw_e']-ref['raw_e']).max()),vs_first=float(self0.mean())))
        except RuntimeError as err:
            errors.append(dict(arm=config,rep=rep,error=str(err)[:600]))
            print('UNAVAILABLE',n,config,str(err)[:240],flush=True)
        finally:cache.clear()
        hit=[q for q in layers if q['arm']==config and q['changed']]
        summary=[round(q['mae'],7) for q in rows if q['arm']==config]
        print('LAYER39',n,config,len(hit),hit[0]['layer'] if hit else 'same',summary,flush=True)
        if rows:table(d/'repeat.csv',rows)
        if layers:table(d/'layers.csv',layers)
    assert len(rows)>=4 and len(layers)>0
    finish39(n,tag,d,files,__file__,t,arms=arms,lock={},errors=errors,type='repeat',
        data=trip[3],pixels=pixels39(trip),version=str(torch.__version__),cuda=str(torch.version.cuda))
if __name__=='__main__':
    a,ns=args39(['conditions']);precise();model,api,_=setup()
    arms=list(PLANS39) if a.conditions=='all' else a.conditions.split(',')
    assert set(arms)<=set(PLANS39)
    for n in a.scan:launch39(n,a.out,api,model,arms)
