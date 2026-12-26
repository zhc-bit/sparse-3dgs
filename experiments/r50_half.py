"""50A. One immutable Adam checkpoint and one full-resolution read at step 90.
Only the three source cameras are accessible. The strict variant uses no
flow, triangulation or propagated terms on the held edge in the front end.
"""
import os,sys,math,time,copy,gc
from pathlib import Path
from itertools import combinations,permutations
from unittest.mock import patch
import numpy as np,torch
import torch.nn.functional as F
import r49_build as G,r49_init as I,r48_factor as B
from r48_front import R,J,sha,read,init,load,save,k,rm,front,D,N,sets,PIN
from experiments import r22_fit as F22,r23_fit as F23,r33_challenge as C
ROOT=J/'results/50A';VERSION=sha(Path(__file__).resolve())
EDGES=list(combinations(range(3),2))
STRICT=[24,37]
T=k.T
def arr(x):return k.arr(x.detach())
def edge(i,j):return tuple(sorted((i,j)))
def hashmod(m):return sha(Path(m.__file__).resolve())
P50=dict(program=VERSION,base=PIN,dependencies={m.__name__:hashmod(m) for m in (k,F22,F23,B,rm,C,I,G)},seed=601,
    held=[list(t) for t in EDGES],strict=STRICT,horizon=180,read=90,measurement=dict(extent_mm=12,step=.5,width=7,choices=49,conflict_mm=2.5),
    training='K5 three views, Adam lr .045 cosine 180, clip .05, same geometry and temporary paint; full RGB reset before optics',
    chart=[3,3,16,21],lambda_control=64.,huber_mm=1.5,max_step=.12,min_proposal=12,min_checks=12,checker_huber_px=.5,
    step='one robust normal equation per node with held-edge-independent weights; no backtracking from validation',
    accept='frozen support, lower held projection error, no new loss of visibility; merged bounds, old anchor, measurement and visibility guards, else rollback',
    f5='same total absolute axial change and branch-specific counts, no F4 spatial pattern; fixed shuffle seed 500113',
    arms=['F0','F1','F2','F3','F4','uniform','shuffle','F6','noRGB'],steps='equal compute from source-only timings before validation, +/-5% or label unmatched',
    metric_scale='original K5 unit, no learned D8 scale',remaining='20% ceiling 4.72h; one feedback only',ram_bytes=1024000000000)
def seq(group):
    if group=='eth':
        from r48_eth import NAMES
        return list(NAMES)
    if group=='strict':return STRICT
    assert group in ('dev','six')
    return list(sets[group])
def loc(n,omit=None):
    return ROOT/I.rel(n) if omit is None else ROOT/'strict'/I.rel(n)/('hold%d%d'%omit)
def check_parent():
    f=I.ROOT/'decision.json';sel=read(f)
    assert not sel['D8'] and sel['input']==sha(J/'reports/49C-dev/verified.json')
    return sha(f)
@torch.no_grad()
def original(n,omit):
    src=I.input_path(n);p=R.verify(src)
    if omit is None:return load(src/'evidence.npz'),dict(stage='frozen D7',keys=[])
    # Never deserialize held flow arrays. Raw sensor outputs and context predictions are still shared.
    assert omit in EDGES and n in STRICT
    with np.load(src/'evidence.npz',allow_pickle=False) as h:
        w={a:h[a] for a in ('K','E','rgb','z','conf','basis','ids')}
    z=T(w['z']);pairs={};used=[]
    with np.load(src/'pairs.npz',allow_pickle=False) as f:
        for i,j in permutations(range(3),2):
            if edge(i,j)==omit:
                pairs[i,j]=dict(zero=z[i],neutral=torch.zeros_like(z[i],dtype=torch.bool),
                    cycle_score=torch.zeros_like(z[i]),fb=torch.zeros_like(z[i]))
            else:
                used.append([i,j])
                pairs[i,j]={key:T(f[f'e{i}{j}_'+key],torch.bool if key=='neutral' else torch.float32)
                    for key in ('zero','neutral','cycle_score','fb')}
    assert len(used)==4
    ev,summary=front.prepare_evidence39(w,pairs)
    w.update(ev)
    assert np.isfinite(w['center']).all() and np.any(w['keep'])
    return w,dict(stage='strict',keys=used,metadata=summary)
def model(w,center=None):
    k.precise();k.reset39()
    cfg=dict(w,Z={'base':w['center'] if center is None else center})
    directions=np.ascontiguousarray(w['basis'].transpose(1,0,2,3))*.001+w['z'][None]
    with patch.object(F22,'views',return_value=(cfg,directions,None,None,None)):m=k.Motion32(0,'base')
    m.modes=m.modes.clamp(-15.9,15.9)
    m.bound=(T(w['low']),T(w['high']));m.gate=T(w['keep'])
    m.goal=(T(w['z'])*(.001*T(w['delta'])).exp()-m.z)*1000.
    assert all(x.shape==(3,504,672) for x in m.bound)
    return m
def controller(m,colour=True,ck=None):
    state,pars,geo,paint=m.arm('atlas',colour)
    assert geo.shape==(3,3,16,21) and geo.numel()==3024
    opt=torch.optim.Adam(pars,lr=.045,eps=1.e-8)
    if ck is not None:
        assert ck['iteration']==90 and len(ck['params'])==len(pars)
        for p,x in zip(pars,ck['params']):p['params'][0].data.copy_(x)
        opt.load_state_dict(copy.deepcopy(ck['opt']))
    return state,pars,geo,paint,opt
def train(m,ctx,start,end,horizon,tag,offset=None,origin=None):
    state,pars,geo,paint,opt=ctx
    rows=[];trace=[]
    def actual():
        d,c,r=state()
        if offset is not None:d=(d+offset).clamp(*m.bound)
        return d,c,r
    with torch.no_grad():
        d,col,_=actual();rows.extend(m.test(start,tag,d if origin is None else d-origin,col))
    for i in range(start,end):
        j=i%3;opt.zero_grad(set_to_none=True)
        rate=.045*(.1+.9*(1+math.cos(math.pi*i/horizon))*.5)
        for p in opt.param_groups:p['lr']=rate
        delta,col,pen=actual();d=delta if origin is None else delta-origin
        out=F23.render(m.camera[j],*m.bundle(d,col,j,False));ok=m.visible[False,j]
        loss=F23.loss_image(out['rgb'],m.rgb[j],ok)
        lost=((m.reference[False,j]-out['alpha']).relu()*ok).sum()/ok.sum()
        total=loss+pen+.05*lost
        total.backward()
        g=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        if i==0:assert float(g)>0
        opt.step()
        if i<start+3 or (i+1)%15==0 or i+1==end:
            trace.append(dict(step=i+1,view=j,lr=rate,photo=float(loss),penalty=float(pen),alpha_loss=float(lost),
                grad=float(g),move=float(delta.abs().mean()),sat=float((geo.detach().tanh().abs()>.98).float().mean())))
        if (i+1)%45==0 or i+1==end:
            with torch.no_grad():
                d,col,_=actual()
                rows.extend(m.test(i+1,tag,d if origin is None else d-origin,col))
    with torch.no_grad():
        d,col,_=actual()
        assert torch.isfinite(col).all() and torch.isfinite(d).all() and float(d.abs().max())<=24.0001
        return d.detach().clone(),rows,trace
def checkpoint(q,ctx,req):
    state,pars,geo,paint,opt=ctx
    ck=dict(params=[p['params'][0].detach() for p in pars],opt=opt.state_dict(),iteration=90,identity=req)
    with R.produce(q) as f:torch.save(ck,f)
    verify=torch.load(q,map_location='cuda',weights_only=True)
    assert verify['identity']==req and torch.equal(verify['params'][0],geo)
def unseal(d,m):
    proof=R.verify(d);ck=torch.load(d/'adam90.pt',map_location='cuda',weights_only=True)
    assert proof['request']==ck['identity']
    ctx=controller(m,ck=ck)
    with torch.no_grad():
        delta=ctx[0]()[0];stored=load(d/'motion.npz')
        assert np.array_equal(arr(delta),stored['delta'])
        assert np.array_equal(arr(m.z+.001*delta),stored['z'])
    return ctx,stored
@torch.no_grad()
def read90(trip,w,z,d):
    start=N.sync()
    K0,e,img,_=trip;bank={};fun=rm.stack_33
    def log(ww,pairs):
        bank.update(pairs);return fun(ww,pairs)
    with patch.object(rm,'stack_33',log):p=k.measure39(0,w,T(K0),T(np.stack(img))/255.,z,49,7)
    assert len(bank)==6
    valid=p['cycle_valid'];old=B.original(w)
    y=T(old['target']);a=T(old['mask'],torch.bool);obs=1000*z+p['cycle']
    risk=valid&a&((obs-y).abs()>2.5);use=valid&~risk
    dst=dict(d=arr(p['cycle']),motion=arr(valid),supervise=arr(use),conflict=arr(risk))
    rows=[]
    for (i,j),v in bank.items():
        mask=v['cycle'];u=z[i]*1000.+v['d']
        reject=mask&a[i]&((u-y[i]).abs()>2.5)
        for key in ('d','cycle'):dst[f'e{i}{j}_{key}']=arr(v[key])
        dst[f'e{i}{j}_T']=arr(mask&~reject)
        rows.append(dict(i=i,j=j,movable=int(mask.sum()),supervise=int((mask&~reject).sum()),conflict=int(reject.sum()),
            fb=float(v['fb'][mask].mean()) if mask.any() else None,score=float(v['score'][mask].mean()) if mask.any() else None))
    sec=N.sync()-start
    R.table(d/'directions.csv',rows)
    save(d/'read.npz',**dst)
    return dict(seconds=sec,movable=int(valid.sum()),supervise=int(use.sum()),conflict=int(risk.sum()),extra=int((valid&~a).sum()))
def one(n,group,omit,lock):
    src=I.input_path(n);d=loc(n,omit)
    req=dict(scan=n,group=group,configuration=lock,input=sha(src/'verified.json'),omit=list(omit) if omit else [],program=VERSION)
    if (d/'verified.json').exists():R.verify(d,req);return sha(d/'verified.json')
    R.put(d/'request.json',req)
    trip,cfg,t=G.rawtrip(n)
    w,source=original(n,omit)
    if omit is not None:save(d/'front.npz',**{a:w[a] for a in ('center','low','high','keep','delta')})
    start=N.sync();torch.cuda.reset_peak_memory_stats()
    m=model(w);ctx=controller(m);ready=N.sync();delta,rows,trace=train(m,ctx,0,90,180,'prefix');end=N.sync()
    z=m.z+.001*delta
    R.table(d/'training.csv',rows);R.table(d/'trace.csv',trace)
    checkpoint(d/'adam90.pt',ctx,req)
    save(d/'motion.npz',delta=arr(delta),z=arr(z),geo=arr(ctx[2]))
    check=read90(trip,w,z,d);timing=dict(setup=ready-start,train=end-ready,measure=check['seconds'])
    R.seal(d,req,B.allfiles(d),w=B.sig(w),source=source,measure=check,timing=timing,peak=torch.cuda.max_memory_allocated(),
        motion=B.dist(arr(delta)),unit=float(cfg.get('unit',1.)))
    R.verify(d,req);unseal(d,m)
    print('HALF',n,req['omit'],*[check[v] for v in ['movable','supervise','conflict','extra']],*[round(x,3) for x in timing.values()],flush=True)
    return sha(d/'verified.json')
def prefix(group):
    init();k.precise();k.reset39()
    ns=seq(group)
    spec=dict(P50,group=group,scans=ns,decision=check_parent(),noise=sha(J/'reports/48A-repeat.json'),
        inputs={str(n):sha(I.input_path(n)/'verified.json') for n in ns},limits=sha(J/'reports/protocol48A.json'),profile=D.identity(),
        evaluator=sha(Path(os.environ['SC'])),device=torch.cuda.get_device_name())
    path=ROOT/(group+'.json');R.put(path,spec);h=sha(path)
    pack={}
    for n in ns:
        for omit in (EDGES if group=='strict' else [None]):
            key=str(loc(n,omit).relative_to(ROOT));pack[key]=one(n,group,omit,h)
            gc.collect();torch.cuda.empty_cache()
    f=ROOT/(group+'-sealed.json');R.put(f,pack)
    print('LOCK50A',group,len(pack),sha(f),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:prefix(s)
