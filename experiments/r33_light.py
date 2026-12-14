"""33E1. Conditional color observability under the attached surface's true source visibility.
All fitting cameras come from the input triplet. High-resolution controls use identical raw pixels.
"""
from .r33_joint import *
from .r33_challenge import photos

# shape, pixel operator, directional prior (None = static), center using actual W^T 1
E1=dict(
    static=('jointly','std',None,True),native=('jointly','full',None,True),
    combined=('jointly','both',None,True),scale=('jointly','multi',None,True),
    dir=('jointly','std',.035,True),fullrgb=('jointly','full',.035,True),
    bothrgb=('jointly','both',.035,True),multirgb=('jointly','multi',.035,True),
    uncentered=('jointly','both',.035,False),
    simple=('recheck','both',.035,True),single=('direct','both',.035,True))
def direction(cam,X):
    return F.normalize(cam.raster_settings.campos[None]-X,dim=1)
def basis_color(c,b,t):
    return c+(b*t[:,:,None]).sum(1)
def apply_cam(cam,m):
    if m['kind']!='light':
        from .r33_visibility import sample_field
        return sample_field(cam,m)
    g=query(cam,m['parent'])
    c=m['c']
    if 'b' in m:c=basis_color(c,m['b'],direction(cam,g[0])-m['origin'])
    return set_rgb(g,c.clamp(0.,1.))
def signature(m):
    return digest([m[k] for k in ['c','b','origin'] if k in m])
def light(parent,c,b,origin):
    m=dict(kind='light',parent=parent,c=c)
    if b is not None:m.update(b=b,origin=origin)
    return m
def load_light(n,tag,k):
    _,q,_=receipt(n,tag)
    if q['type']!='light':
        from .r33_visibility import load_visibility
        return load_visibility(n,tag,k)
    meta=q['states'][k];src=q['parent']
    assert receipt(n,src)[2]==q['lock'][str(n)]
    w,M,ids=load_joint(n,src,meta['source'])
    x=get(n,tag,k)
    model=light(M,T(x['albedo']),T(x['b']) if 'b' in x else None,T(x['origin']) if 'origin' in x else None)
    assert signature(model)==meta['digest']
    return w,model,ids
def capture(n,w):
    K,rgb,hs=photos(n,w)
    real=[(calibration(k,e,870,1160),im) for k,e,im in zip(arr(K),w['E'],rgb)]
    std=cameras(w);low=[]
    for (cam,y),k,e in zip(std,w['K'],w['E']):
        a=y.reshape(168,3,224,3,3).mean((1,3))
        low.append((calibration(lattice(k,1./3.),e,168,224),a))
    d=dict(full=real,std=std,small=low)
    return d,hs
def prepare_light(bank,M,rule):
    kind={'full':['full'],'std':['std'],'both':['full','std'],'multi':['full','std','small']}[rule]
    views=[];X=M['base'][0];bar=torch.zeros_like(X);h=X.new_zeros(len(X));a0=0.
    for s in kind:
        for cam,im in bank[s]:
            f=query(cam,M);u=direction(cam,X)
            # Per-image average, identical total weight across resolution arms.
            wgt=672*504/(im.shape[0]*im.shape[1]*len(kind))
            _,w,_=adjoint(cam,f)
            a=verify_w(cam,f);a0=max(a,a0)
            v=w[:,0]*wgt
            h+=v;bar+=v[:,None]*u
            views.append(dict(cam=cam,y=im,op=f,d=u,v=v,weight=wgt))
    origin=bar/h[:,None].clamp_min(1.e-12)
    assert torch.isfinite(origin).all()
    return views,h,origin,a0
def inverse_sym(A):
    # Analytic adjugate of independent real 3x3 symmetric matrices.
    a,b,c=A[:,0].unbind(-1);_,d,e=A[:,1].unbind(-1);f=A[:,2,2]
    x=d*f-e*e;y=c*e-b*f;z=b*e-c*d
    m=a*f-c*c;p=b*c-a*e;q=a*d-b*b
    det=a*x+b*y+c*z
    assert det.min()>0.
    return torch.stack([x,y,z,y,m,p,z,p,q],1).reshape(-1,3,3)/det[:,None,None]
def prepare_preconditioner(views,h,bar,lam,center):
    if not center:bar=torch.zeros_like(bar)
    if lam is None:return bar,None,0.
    I=torch.eye(3,device=h.device,dtype=h.dtype)[None]
    H=(lam*I).expand(len(h),-1,-1).clone()
    check=torch.zeros_like(bar)
    for m in views:
        a=m['d']-bar;check+=m['v'][:,None]*a
        H.add_((m['v'][:,None]*a)[:,:,None]*a[:,None,:])
    if center:assert float((check.norm(dim=1)/(h+.1)).max())<2.e-5
    z=inverse_sym(H.double()).float()
    test=float((torch.bmm(z[::101],H[::101])-I).abs().max())
    assert test<.0005,test
    return bar,z,test
def radiance(n,k,S,c0,steps,lam,center,hist,reg=.035):
    views,h,bar,a0=S
    bar,A,err=prepare_preconditioner(views,h,bar,lam,center)
    directional=lam is not None
    major=1. if center or not directional else 2.
    d=(h+reg)[:,None]*major
    if directional:A=A/major
    c=c0.clone();y=c.clone();B=c0.new_zeros((len(c0),3,3)) if directional else None;T1=B
    def obj(c,B,l):
        cost=c.new_zeros(());regval=reg*(c-c0).square().sum()
        if directional:regval+=lam*B.square().sum()
        clamped=c.new_zeros(());actual=c.new_zeros(())
        for v in views:
            x=basis_color(c,B,v['d']-bar) if directional else c
            f=set_rgb(v['op'],x)
            cost+=v['weight']*(render(v['cam'],*f)['rgb']-v['y']).square().sum()
            clamped+=((x<0)|(x>1)).sum()
            if l in (0,steps):
                actual+=v['weight']*(render(v['cam'],*set_rgb(f,x.clamp(0.,1.)))['rgb']-v['y']).square().sum()
        r=3*3*672*504
        value=float((cost+regval)/r);assert math.isfinite(value)
        hist.append(dict(scan=n,arm=k,step=l,obj=value,mse=float(cost/r),reg=float(regval/r),
           deployed=float(actual/r) if l in (0,steps) else None,frac_clip=float(clamped/(c.numel()*len(views))),
           avg_shift=float((c-c0).abs().mean()),adj=a0,inv=err))
        return value
    best=ini=obj(c,B,0);cc,bb=c,B;at=0
    for j in range(steps):
        g=reg*(y-c0);b=lam*T1 if directional else None
        for v in views:
            a=v['d']-bar
            x=basis_color(y,T1,a) if directional else y
            _,u,_=adjoint(v['cam'],set_rgb(v['op'],x),v['y'])
            grad=v['weight']*u;g+=grad
            if directional:b+=a[:,:,None]*grad[:,None,:]
        nex=(y-g/d).clamp(0.,1.);mom=j/(j+3.)
        y=nex+mom*(nex-c);c=nex
        if directional:
            next_b=T1-torch.bmm(A,b)
            T1=next_b+mom*(next_b-B);B=next_b
        if j+1 in [1,4,8,16,steps]:
            loss=obj(c,B,j+1)
            if loss<best:
                best=loss;cc=c;bb=B;at=j+1
    assert best<=ini and torch.isfinite(cc).all()
    return cc,bb,bar,at
@torch.no_grad()
def execute(n,tag,src,keys,steps,lock):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    assert receipt(n,src)[2]==lock[str(n)]
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1];assert q['arms']==keys and q['lock']==lock and q['steps']==steps
        for f in q['files']:sealed(n,tag,f)
        return
    d=out(n,tag);files={};w,a,G=payload(n,source(n)[2],'middle')
    bank,hs=capture(n,w)
    rows=[];rates=[];history=[];states={};last='';cached={}
    for k in keys:
        name,rule,lam,center=E1[k];tic=time.monotonic()
        if name!=last:
            cached.clear()
            _,M,ids=load_joint(n,src,name);parent=get(n,src,name);last=name
        stamp=d/(k+'-stage.json')
        ident=dict(scan=n,arm=k,shape=axes_digest(M),lock=lock,code=io.sha(Path(__file__)),steps=steps)
        if stamp.exists():
            q=io.read(stamp);assert q['ident']==ident
            io.verified(d/(k+'.npz'),q['hash']);files[k+'.npz']=q['hash']
        else:
            if rule not in cached:cached[rule]=prepare_light(bank,M,rule)
            tr=[];c,b,o,it=radiance(n,k,cached[rule],G[3],steps,lam,center,tr)
            model=light(M,c,b,o);r,pack=replay_cam(w,model,ids,n,k)
            for f in ('z','alpha','share'):np.testing.assert_array_equal(pack[f],parent[f])
            err=abs(pack['rgb'].astype('i2')-parent['rgb'].astype('i2'))
            if k=='static' and steps==24:assert float(err.mean())<.1
            data=dict(albedo=arr(c))
            if b is not None:data.update(b=arr(b),origin=arr(o))
            archive(d,files,k,**pack,**data)
            state=dict(source=name,digest=signature(model),rule=rule,regularization=lam,center=center,chosen=it)
            rate=dict(scan=n,arm=k,seconds=time.monotonic()-tic,source=name,mean_abs_delta=float(err.mean()),
                 max_delta=int(err.max()),fractions=tr[-1]['frac_clip'],at=it,adj=tr[-1]['adj'],inv=tr[-1]['inv'])
            q=dict(ident=ident,hash=files[k+'.npz'],state=state,trace=tr,rows=r,rate=rate)
            io.put(stamp,q)
        states[k]=q['state'];files[stamp.name]=io.sha(stamp);history+=q['trace'];rows+=q['rows'];rates.append(q['rate'])
        for name0,rec in [('color',history),('source',rows),('rates',rates)]:table(d/(name0+'.csv'),rec)
        print('COLOR',n,k,q['state']['chosen'],round(np.mean([x['psnr'] for x in q['rows']]),4),
              round(q['rate']['fractions'],6),round(q['rate']['seconds'],3),round(time.monotonic()-t,2),flush=True)
    finish(n,tag,d,files,__file__,type='light',parent=src,lock=lock,states=states,steps=steps,photos=hs,
         arms=keys,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--src',default='33D3');p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',choices=list(E1),default=list(E1));p.add_argument('--steps',type=int,default=24)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:execute(n,a.out,a.src,a.arms,a.steps,lock)