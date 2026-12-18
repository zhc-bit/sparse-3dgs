"""R43C. Frozen geometry and visibility, accelerated color fitting in source space.

One trajectory for the three requested step budgets. No validation data. The
control update uses the original FP32 update order. Dual recovers coefficients
only at designated observations; all directions participate at every step.
"""
import time,math
import torch
from . import r43_points as sh,r43_linear as la

STEPS=(24,96,384)
PROBES=(0,1,4,8,16)
ARMS={'Legacy':(1,.035),'SH0':(0,.035),'SH1':(1,.035),'SH2':(2,.035),'SH3':(3,.035),
      'Ridge2':(1,.035/2),'Ridge3':(1,.035/3)}

def now(x):
    if x.is_cuda:torch.cuda.synchronize(x.device)
    return time.perf_counter()
def source_mapping(S):
    views,h,bar,epsilon=S
    assert len(views)==6 and epsilon<1.e-6
    for i in range(3):
        a,b=views[i],views[i+3]
        assert torch.equal(a['d'],b['d']),('independent directions',i)
    v=torch.stack([views[i]['v']+views[i+3]['v'] for i in range(3)],dim=1)
    d=torch.stack([views[i]['d'] for i in range(3)],dim=1)
    assert v.min()>=0 and (h-v.sum(1)).abs().div(.1+h).max()<5.e-6
    return d,v

def basis(c,b,o):
    return dict(color=c,coeff=b,origin=o)
def metrics(s,op,photos,c0,lam,reg,step):
    # The optimization loss is evaluated unbounded in directional RGB, and
    # the separate deployment pass clamps each splat exactly as the reader does.
    c,b,o=[photos[k] for k in sh.COLOR]
    val=reg*(c-c0).square().sum()
    if b.numel():
        if sh.degree(photos)==1:val+=lam*b.square().sum()
        else:val+=(b.square()*la.penalty(b,sh.degree(photos),lam)[None,:,None]).sum()
    total=c.new_zeros(());deployed=c.new_zeros(());clip=c.new_zeros(())
    one=3.*s[0]['weight']*s[0]['y'].numel()*2
    rows=[]
    for j,i in enumerate(s):
        x=sh.raw(photos,i['d'])
        y=op(i,x,False)
        loss=(y-i['y']).square()
        total+=loss.sum()*i['weight'];clip+=((x<0)|(x>1)).sum()
        z=op(i,x.clamp(0,1),False)
        dif=(z-i['y']).square()
        deployed+=dif.sum()*i['weight']
        rows.append(dict(step=step,camera=(22,25,28)[j%3],size='full' if j<3 else 'std',
             mse=float(loss.mean()),deployed=float(dif.mean()),psnr=float(-10.*torch.log10(dif.mean().clamp_min(1.e-18))),
             saturated=float((z.amax(-1)>=254./255.).float().mean()),
             frac_clip=float(((x<0)|(x>1)).float().mean())))
    obj=float((total+val)/one)
    assert math.isfinite(obj) and math.isfinite(float(deployed))
    return dict(step=step,obj=obj,mse=float(total/one),reg=float(val/one),deployed=float(deployed/one),
        frac_clip=float(clip/(6*c.numel())),shift=float((c-c0).abs().mean()),
        full=sum(r['psnr'] for r in rows[:3])/3,std=sum(r['psnr'] for r in rows[3:])/3),rows

def precondition(S,mapping,c0,L,lam,legacy,preconditioner):
    views,h,bar,err=S
    if legacy:
        orig,P,inv=preconditioner(views,h,bar,lam,True)
        return orig,P,None,inv
    if L:
        t=la.prepare(*mapping,L,lam,bar1=bar)
        return t['origin'],None,t,float(t['check'][0])
    return c0.new_zeros(len(c0),0),None,None,0.

@torch.no_grad()
def run(arm,S,c0,op,save,preconditioner=None,steps=STEPS,reg=.035,notify=None):
    assert arm in ARMS and steps and all(k in STEPS for k in steps)
    assert tuple(steps)==tuple(sorted(set(steps)))
    L,lam=ARMS[arm];legacy=arm=='Legacy'
    timer=now(c0)
    views,h,bar,adj=S;mapping=source_mapping(S)
    origin,P,arrays,inv=precondition(S,mapping,c0,L,lam,legacy,preconditioner)
    denom=(h+reg)[:,None]
    c=c0.clone();y=c.clone()
    B=c0.new_zeros(len(c0),sh.width(L),3)
    T1=B
    oldf=c0.new_zeros(len(c0),3,3) if L and not legacy else None
    extrap=oldf
    handle=None
    prep=now(c0)-timer
    # Diagnostics for the legacy optimizer use identical visibility. Exclude
    # unused diagnostics (e.g. the legacy Gram trace) from the fit-only time.
    if legacy:
        detail=la.prepare(*mapping,1,lam,bar1=bar)
        diagnostics=la.effective(detail,h,reg);del detail
    else:diagnostics=la.effective(arrays,h,reg)
    diagnostics.update(adjoint=adj,inv=inv,degree=L,params=(1+sh.width(L))*3*len(c0),prep=prep)
    hist=[];sources=[];seconds=0.;check_time=0.;write=0.
    best=float('inf');choice=-1;early=None
    for t in range(0,max(steps)+1):
        if t:
            j=t-1;g=reg*(y-c0)
            if legacy:gradB=lam*T1
            elif L:residual=torch.zeros_like(extrap)
            for i,m in enumerate(views):
                if legacy:
                    z=m['d']-origin
                    x=y+(T1*z[:,:,None]).sum(1)
                elif L:x=y+extrap[:,i%3]
                else:x=y
                dx=m['weight']*op(m,x,True)
                g+=dx
                if legacy:gradB+=z[:,:,None]*dx[:,None,:]
                elif L:residual[:,i%3]+=dx
            new=(y-g/denom).clamp(0.,1.)
            mu=j/(j+3.);y=new+mu*(new-c);c=new
            if legacy:
                nex=T1-torch.bmm(P,gradB)
                T1=nex+mu*(nex-B);B=nex
            elif L:
                f,handle=la.advance(arrays,extrap,residual)
                extrap=f+mu*(f-oldf);oldf=f
        if t not in PROBES and t not in steps:
            if notify is not None and t%48==0:notify(t)
            continue
        if t:seconds+=now(c0)-timer
        start=now(c0);err=0.
        if L and not legacy and t:
            B=la.recover(arrays,handle)
            rebuilt=torch.bmm(arrays['U'],B)
            err=float((rebuilt-oldf).abs().max())
            assert err<5.e-4,('dual reconstruction',t,err)
        snapshot=basis(c,B,origin)
        row,imgs=metrics(views,op,snapshot,c0,lam,reg,t)
        check_time+=now(c0)-start
        if t in PROBES and row['obj']<best:
            early=snapshot;choice=t;best=row['obj']
        at=t if row['obj']<best else choice
        chosen=snapshot if at==t else early
        row.update(arm=arm,selected=at,selected_obj=min(row['obj'],best),recovery_error=err,
            prep=prep,iterate=seconds,fit=seconds+prep,probe=check_time,adj=adj,inv=inv)
        hist.append(row);sources+=imgs
        if t in steps:
            st=now(c0);save(t,snapshot,chosen,row,mapping,arrays)
            write+=now(c0)-st
        timer=now(c0)
    diagnostics.update(iters_s=seconds,probes_s=check_time,save_s=write)
    return hist,sources,diagnostics
