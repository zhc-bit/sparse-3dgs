"""33D2. Factor position, tangent and sampling footprint interventions.
A positive definite chart problem estimates a metric displacement and its tangent jointly.
Pure construction on source evidence. No held-out cameras, images, masks, scores or scanner input.
"""
from .r33_shape import *
from . import r22_surfel as surf
from .r32_transport import coeff32
from unittest.mock import patch
D2='xyz orient radius linear diffuse bend finite transport'.split()
def objective(x,wgt,edges,lam,gamma,mu):
    q=(wgt*x.square()).sum();u=x[0]
    for ax,w in edges:
        d=u-u.roll(1,ax)
        if gamma:
            a=x[ax];q=q+lam*.5*((d-a).square()*w+(d-a.roll(1,ax)).square()*w).sum()
            for r in x[1:]:q=q+mu*((r-r.roll(1,ax)).square()*w).sum()
        else:q=q+lam*(d.square()*w).sum()
    return .5*q
def system(x,wgt,edges,lam,gamma,mu):
    # Coordinate axes are always (view,row,column). Never smooth along the view axis.
    out=wgt*x;u=x[0]
    for ax,w in edges:
        d=u-u.roll(1,ax)
        if gamma:
            a=x[ax]
            p=lam*.5*w*(d-a);r=lam*.5*w*(d-a.roll(1,ax))
            g=p+r
            out[ax]-=p+r.roll(-1,ax)
            for m in (1,2):
                s=mu*w*(x[m]-x[m].roll(1,ax))
                out[m]+=s-s.roll(-1,ax)
        else:g=lam*w*d
        out[0]+=g-g.roll(-1,ax)
    return out
def dot(a,b):return torch.sum(a*b)
def diag33(wgt,edges,lam,gamma,mu):
    d=wgt.clone()
    for ax,w in edges:
        edge=w+w.roll(-1,ax)
        d[0]+=lam*edge
        if gamma:
            d[ax]+=lam*.5*edge
            d[1:]+=mu*edge[None]
    return d
def pcg(b,h,Q,steps,trace=None):
    x=torch.zeros_like(b);r=b.clone();v=r/h;p=v.clone();rz=dot(v,r)
    ref=dot(b,b).clamp_min(1.e-20)
    best=x.clone();loss=1.
    for l in range(steps):
        a=Q(p);alpha=rz/dot(p,a).clamp_min(1.e-30)
        x+=alpha*p;r-=alpha*a
        v=r/h;before=rz;rz=dot(v,r);p=v+p*(rz/before.clamp_min(1.e-30))
        if l+1 in (1,8,16,32,64,96,128,steps):
            g=b-Q(x);err=float(torch.sqrt(dot(g,g)/ref))
            assert math.isfinite(err)
            if trace is not None:trace.append((l+1,err))
            if err<=loss:best=x.clone();loss=err
            if err<2.e-6:break
    return best,loss
def check_matrix(gamma):
    # Compare to gradients of the independent scalar energy and a symmetric directional test.
    q=torch.Generator(device='cuda').manual_seed(3789)
    def f(s):return torch.rand(s,generator=q,device='cuda',dtype=torch.float64)
    a=(3,2,7,11);x=f(a);y=f(a);data=f(a)+.1;edges=[]
    for ax in (1,2):
        w=f(x.shape[1:]);w.select(ax,0).zero_();edges.append((ax,w))
    args=(data,edges,1.5,gamma,2.5);Q=lambda x:system(x,*args)
    v=Q(x)
    with torch.enable_grad():
        t=x.clone().requires_grad_(True)
        u,=torch.autograd.grad(objective(t,*args),t)
    assert float(abs(u-v).max())<1.e-11
    sym=float(abs(dot(v,y)-dot(x,Q(y))))
    eps=1.e-5
    err=float(abs(.5*(objective(x+y*eps,*args)-objective(x-y*eps,*args))/eps-dot(y,v)))
    assert sym<1.e-10 and err<1.e-7 and dot(v,x)>0.
    h=diag33(*args);sol,loss=pcg(v,h,Q,128)
    assert loss<2.e-5 and float(abs(sol-x).max())<.0001
    return dict(sym=sym,grad=err,residual=loss,reverse=float(abs(sol-x).max()))
def solve_chart(n,w,a,shift,weight,curve,trace,lam=1.5,mu=2.5,prior=.004,tilt=.09):
    init=T(a['z']);tex=T(w['rgb']).permute(0,3,1,2)/255.
    edges=[(j,q) for j,q,_ in coeff32(tex,init,1,False)]
    data=torch.full((3,*init.shape),tilt,dtype=torch.float32,device=init.device)
    data[0]=prior+weight;rhs=torch.zeros_like(data);rhs[0]=weight*shift
    args=(data,edges,lam,curve,mu);h=diag33(*args)
    tr=[];Q=lambda x:system(x,*args)
    z,r=pcg(rhs,h,Q,128,tr)
    for i,l in tr:trace.append(dict(scan=n,model='curve' if curve else 'diffuse',iteration=i,residual=l))
    assert r<.004 and torch.isfinite(z).all(),r
    return z.clamp(-12.,12.)
def transport(w,a,v):
    # Evaluate each surfel tangent analytically, independent of differentiating a sampled motion mask.
    z=T(a['z']);rgb=T(a['rgb']);g=surf.derivative;group=[]
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        def dv(x,axis,limit):
            base=g(z[i],axis,limit)
            return (base+.001*v[1+axis,i]).clamp(-limit,limit)
        with patch.object(surf,'derivative',dv):
            m,ok=surf.form(z[i]+.001*v[0,i],k,e,rgb[i])
        assert ok.all()
        group.append(m)
    return surf.fuse(group)
def apply_change(w,a,G,v,k):
    if k=='bend':return transport(w,a,v)
    _,F0=shape(w,a,v[0])
    if k in ('finite','diffuse','smooth'):return F0
    if k in ('xyz','transport'):return (F0[0],*G[1:])
    if k=='orient':return (G[0],F0[1],*G[2:])
    if k=='radius':return (*G[:2],F0[2],*G[3:])
    if k=='linear':return (G[0],F0[1],F0[2],*G[3:])
    raise ValueError(k)
def reload_fit(n,tag,k):
    _,r,_=receipt(n,tag)
    if r['type']!='slope':
        from .r33_joint import load_joint
        return load_joint(n,tag,k)
    assert r['base']==receipt(n,r['parent'])[2]
    w,a,G=payload(n,r['parent'],'middle')
    x=get(n,tag,k);v=T(x['change']);M=apply_change(w,a,G,v,k)
    assert shapesig(M)==r['states'][k]['digest']
    return w,M,idmap(v[0])
def chart_moves(n,w,a,p,trace):
    shift=p['cycle'];wt=p['cycle_valid'].float()
    f=solve_chart(n,w,a,shift,wt,False,trace);g=solve_chart(n,w,a,shift,wt,True,trace)
    x=torch.stack([shift,shift*0,shift*0])
    return dict(xyz=x,orient=x,radius=x,linear=x,diffuse=f,bend=g,finite=g,transport=g)
@torch.no_grad()
def execute(n,tag,src,keys,lock):
    precise();d=out(n,tag);files={};t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    s=source(n)[2];w,a,G=payload(n,s,'middle')
    assert receipt(n,src)[2]==lock[str(n)]
    p,on=proposals(n,w,a,src);ids=idmap(on)
    rows=[];stats=[];states={};trace=[]
    tests=[check_matrix(k) for k in [False,True]]
    print('TEST',n,tests,flush=True)
    u=chart_moves(n,w,a,p,trace)
    table(d/'solver.csv',trace)
    null=transport(w,a,torch.zeros_like(u['bend']))
    assert digest(G)==digest(null)
    for k in keys:
        v=u[k];H=apply_change(w,a,G,v,k)
        actual=v[0] if k not in ('orient','radius','linear') else torch.zeros_like(v[0])
        m=move_metrics(n,k,actual,on,G,H)
        r,pack=replay33(w,H,ids,n,k)
        rows+=r;stats.append(m)
        archive(d,files,k,**pack,change=arr(v))
        states[k]=dict(digest=digest(H),count=len(ids))
        table(d/'source.csv',rows);table(d/'move.csv',stats)
        print('SHAPE',n,k,m['active'],m['over10'],round(np.mean([x['psnr'] for x in r]),4),
              round(time.monotonic()-t,2),flush=True)
    finish(n,tag,d,files,__file__,type='slope',parent=s,base=receipt(n,s)[2],panel=src,lock=lock,
       arms=keys,states=states,tests=tests,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--src',default='33D0r');p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',choices=D2,default=D2);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:execute(n,a.out,a.src,a.arms,lock)