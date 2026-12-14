"""Fixed optical field: solve for the calibrated three-view radiance, with a matched no-fit control.
Optimization uses only the source photos. Evaluation cameras and the scanner remain out of process.
"""
from .r33_field import *

def cameras(w):
    _,h,b=w['z'].shape
    return [(calibration(k,e,h,b),T(im)/255.) for k,e,im in zip(w['K'],w['E'],w['rgb'])]
def set_rgb(G,c):return (*G[:3],c,G[4])
def set_a(G,a):return (*G[:4],a.reshape(-1,1).contiguous())
@torch.enable_grad()
def adjoint(cam,G,rhs=None):
    c=G[3].detach().requires_grad_(True)
    y=render(cam,*set_rgb(G,c))['rgb']
    g=torch.ones_like(y) if rhs is None else (y.detach()-rhs)
    v,=torch.autograd.grad(y,c,g.contiguous())
    return y.detach(),v,g
def verify_w(cam,G):
    # Polarization against nonuniform signed perturbations verifies W^T, without differencing.
    x=G[3]
    u=torch.arange(x.numel(),device=x.device).reshape_as(x)
    b=torch.sin((u%307)*.03)
    y=render(cam,*G)['rgb']
    i=torch.arange(y.numel(),device=x.device).reshape_as(y)
    r=torch.cos((i%179)*.042)
    _,v,g=adjoint(cam,G,y-r)
    h=render(cam,*set_rgb(G,b))['rgb']
    l=(h.double()*g).sum();z=(v.double()*b).sum()
    err=float((l-z).abs()/(h.double().norm()*g.double().norm()).clamp_min(1.))
    assert err<1.e-6,(err,l,z)
    return err
@torch.no_grad()
def invert(n,k,grids,c0,steps,trace,lam=.035):
    # Each target uses a nonnegative row of the actual premultiplied compositor.
    # W'W <= diag(W'1) since row sums <= 1. Same regularization per scalar color.
    assert c0.max()<=1. and c0.min()>=0. and lam>0
    h=torch.full_like(c0,lam);err=0.;npx=0
    for (cam,im),F0 in grids:
        y,v,_=adjoint(cam,F0)
        assert v.min()>=-1.e-7 and torch.isfinite(v).all()
        h+=v;npx+=im.numel()
        err=max(err,verify_w(cam,F0))
    assert h.min()>=lam-1.e-6 and torch.allclose(h[:,0],h[:,1],rtol=.0001,atol=.00001)
    x=c0.clone();y=x.clone()
    def loss(c,j):
        r=0.
        for (cam,im),F0 in grids:
            r=r+(render(cam,*set_rgb(F0,c))['rgb']-im).square().sum()
        fit=float(r/npx);reg=float(lam*(c-c0).square().sum()/npx)
        trace.append(dict(scan=n,arm=k,step=j,mse=fit,reg=reg,loss=fit+reg,
            psnr=-10.*math.log10(fit),adjoint=err,lam=lam,avg=float((c-c0).abs().mean())))
        return fit+reg
    ini=loss(x,0);best=ini;a=x.clone()
    for j in range(steps):
        g=lam*(y-c0)
        for (cam,im),F0 in grids:
            _,v,_=adjoint(cam,set_rgb(F0,y),im);g+=v
        b=(y-g/h).clamp(0.,1.)
        y=b+(j/(j+3.))*(b-x)
        x=b
        if (j+1) in [1,4,8,16,steps]:
            value=loss(x,j+1)
            assert np.isfinite(value)
            if value<best:a=x.clone();best=value
    assert best<=ini and torch.isfinite(a).all()
    return a

def replay(n,tag,k):
    d,q,_=receipt(n,tag)
    if q['type']!='static':
        from .r33_adapt import reload33
        return reload33(n,tag,k)
    assert q['base']==receipt(n,q['parent'])[2]
    w,b,G=payload(n,q['parent'],q.get('geometry_arm','middle'))
    a=get(n,tag,k)
    M=set_a(set_rgb(G,T(a['color'])),T(a['opacity']))
    assert digest(M)==q['states'][k]['digest']
    return w,M,idmap(T(b['z']))
KEYS='paint thinpaint nativep nativepaint nativecovp nativecovpaint midp midpaint'.split()
def estimate(e,n,bank,baseA,k,trace,steps=48):
    if k=='paint':return baseA
    x,lab,cov={'thin':(.24,8.,2.),'native':(.86,8.,2.),'nativecov':(.86,0.,2.),'mid':(.56,8.,2.)}[k]
    return project(e,n,bank,baseA*0.+x,k,steps,trace,((1,-3,3),'z',lab,cov))

@torch.no_grad()
def main(n,tag,keys,epochs):
    precise();d=out(n,tag);files={};t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    base=source(n)[2];w,G,Y,m=data33(n);parent=receipt(n,base)[2]
    engine=Device(d,PROGRAM,('collect','pick','lines','solve'));test=micro(engine)
    bank=assemble(engine,n,w,G,Y,m,(1,-3,3))
    cams=cameras(w);rows=[];checks=[];trace=[];colors=[];rates=[];states={};weights={}
    for k in keys:
        start=time.monotonic();a0=G[4].reshape(-1)
        name='paint' if k=='paint' else (k[:-5] if k.endswith('paint') else k[:-1])
        if name not in weights:weights[name]=estimate(engine,n,bank,a0,name,trace)
        a=weights[name]
        assert a.min()>=0. and a.max()<=.86
        M=set_a(G,a)
        torch.cuda.synchronize();tk=time.monotonic()
        if k.endswith('paint'):
            C=invert(n,k,[(c,M) for c in cams],G[3],epochs,colors)
            M=set_rgb(M,C)
        torch.cuda.synchronize();te=time.monotonic()
        r,pack=replay33(w,M,idmap(m),n,k);rows+=r
        if k.endswith('paint') and name+'p' in states:
            with np.load(d/(name+'p.npz')) as prior:
                np.testing.assert_array_equal(pack['z'],prior['z'])
                np.testing.assert_array_equal(pack['alpha'],prior['alpha'])
        archive(d,files,k,**pack,opacity=arr(a),color=arr(M[3]))
        states[k]=dict(count=len(a),digest=digest(M),geometry=digest((*M[:3],M[4])))
        v=[check_predictions(engine,q,w,M,k,n) for q in bank];checks+=v
        err=sum(r0['error']+r0['invalid'] for r0 in v)
        assert not err,err
        rates.append(dict(scan=n,arm=k,mean=float(a.mean()),std=float(a.std()),solve_s=tk-start,
            color_s=te-tk,full_s=time.monotonic()-start))
        for name0,q in [('trace',trace),('source',rows),('rates',rates),('color',colors),('checks',checks)]:
            if q:table(d/(name0+'.csv'),q)
        print('FIT',n,k,round(float(a.mean()),4),round(np.mean([i['psnr'] for i in r]),4),sum(i['actual'] for i in v),
              round(te-tk,3),round(time.monotonic()-t,2),flush=True)
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,type='static',parent=base,base=parent,geometry=receipt(n,source(n)[1])[2],
           arms=keys,states=states,tests=test,epochs=epochs,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',choices=KEYS,default=KEYS)
    p.add_argument('--epochs',type=int,default=24);a=p.parse_args()
    for n in a.scan:main(n,a.out,a.arms,a.epochs)