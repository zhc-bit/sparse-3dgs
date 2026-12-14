"""R39K/N. Single-entry, three-photo Gaussian estimation on calibrated DTU triplets.

This is a reconstruction-only entry. It does not call an evaluator, look at
targets or read any prior predicted geometry. Scene IDs here are only for
resolving, validating and writing the ten predeclared research triplets.
Example: python -B -m experiments.r39_system --scan 24 --out 39K --mode Atlas
Use CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing PyTorch.
"""
from .r39_input import *
from .r39_repeat import reset39, kernel39
from .r39_motion import motion39
from .r39_measure import run39c
from .r39_field import run39d

@torch.no_grad()
def front39(n, tag, api, model, net, mode):
    if saved39(n, tag, {}, [mode]):
        return
    reset39()
    torch.cuda.synchronize()
    t=time.monotonic()
    d=out39(n,tag);files={};rows=[]
    trip=prepare39(raw(n,SOURCES),'matched')
    a=time.monotonic()
    with kernel39('strict'):
        if mode=='Atlas':
            w,basis=run_network39(model,api,trip,rows)
        else:
            assert mode=='Cross'
            first,run=apply(model,api,trip,672,source_hw=trip[2][0].shape[:2])
            w={k:first[k] for k in ['K','E','rgb','z','conf']}
            rows.append(dict(order='0-1-2',**run))
    torch.cuda.synchronize();b=time.monotonic()
    table(d/'sensors.csv',rows)
    print('PRIORS',n,len(rows),round(b-a,2),flush=True)
    torch.cuda.reset_peak_memory_stats()
    pairs,flow=neutral39(w,net)
    table(d/'matches.csv',flow)
    torch.cuda.synchronize();c=time.monotonic()
    evidence,summary=prepare_evidence39(w,pairs)
    torch.cuda.synchronize();t1=time.monotonic()
    assert len(rows)==(8 if mode=='Atlas' else 1) and len(flow)==6
    if mode=='Atlas':
        assert torch.isfinite(basis).all()
        evidence['basis']=arr(basis)
    archive(d,files,'evidence',**w,**evidence,ids=np.asarray(SOURCES),sensor=trip[0])
    estimate=max([torch.cuda.max_memory_allocated()]+[r['peak'] for r in rows])
    table(d/'cost.csv',[dict(scan=n,rectify=a-t,prior=b-a,raft=c-b,transport=t1-c,compute=t1-t,
        serialize=time.monotonic()-t1,main=len(rows),pairs=6,peak_max=estimate)])
    finish39(n,tag,d,files,__file__,t,arms=[mode],lock={},type='calibrated',policy='matched',
        ids=list(SOURCES),summary=summary,raw=trip[3],pixels=pixels39(trip),dimensions=list(trip[2][0].shape),
        K=trip[0].tolist(),raft=SHA,model=base.FILES,da3=base.UPSTREAM_SHA,video=0,strict='prior',
        estimate=estimate,network=len(rows),placement=os.environ.get('CUDA_VISIBLE_DEVICES','unspecified'))

def reconstruct39(n,tag,api,model,net,mode,boot):
    tic=time.monotonic();arms=[mode]
    src,place,adjust,run=(tag+s for s in ['Input','Motion','Measure','Summary'])
    parts=[src]
    reset39();front39(n,src,api,model,net,mode)
    if mode=='Atlas':
        motion39(n,src,place,freeze39(parts,[n]),arms)
        parts.append(place)
    # The measurement stage directly uses the neutral center for Cross.
    run39c(n,adjust,src,parts[-1],arms,freeze39(parts,[n]))
    parts.append(adjust)
    run39d(n,tag,src,adjust,arms,freeze39([src,adjust],[n]))
    parts.append(tag)
    lock=freeze39(parts,[n])
    if saved39(n,run,lock,arms):
        return
    d=out39(n,run);records=[]
    for k in parts:
        p,q,_=receipt39(n,k)
        assert q['arms']==arms
        size=sum((p/f).stat().st_size for f in q['files'])
        records.append(dict(scan=n,arm=mode,part=k,seconds=q['seconds'],bytes=size,
                peak=q.get('estimate',q['peak']),code=q['code']))
    torch.cuda.synchronize()
    rate=dict(scan=n,arm=mode,seconds_sum=sum(r['seconds'] for r in records),wall=time.monotonic()-tic,
        weights_boot=boot,peak=max(r['peak'] for r in records),bytes=sum(r['bytes'] for r in records),
        model_bytes=q['states'][mode]['nbytes'],calls=8 if mode=='Atlas' else 1,pairs=6)
    table(d/'parts.csv',records);table(d/'endtoend.csv',[rate])
    finish39(n,run,d,{},__file__,tic,arms=arms,lock=lock,type='run',rate=rate)
    print('RECONSTRUCT39',n,tag,rate,flush=True)

if __name__=='__main__':
    args,ns=args39(['mode'])
    assert args.mode in ('Atlas','Cross') and len(set(args.scan))==len(args.scan)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1)
    t=time.monotonic()
    model,api,_=setup();net=getnet()
    torch.cuda.synchronize();boot=time.monotonic()-t
    for n in args.scan:reconstruct39(n,args.out,api,model,net,args.mode,boot)
