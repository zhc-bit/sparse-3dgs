"""Three or five inputs, K color. Primal, preconditioned updates identical across orders.
The geometry, orientation and two projected-frequency opacity coefficients
are read once. Use no ground truth, targets or novel cameras during fitting.
"""
import argparse,math,time,gc,os,sys
from pathlib import Path
import numpy as np,torch,cv2
from . import r44_mipfront as Q,r44_mipdata as data,r43_record as rec
from . import r33_adapt as mix,r33_light as base,r43_linear as linear,r43_points as sh
from .r22_surfel import calibration,render
from .r33_model import cameras,set_rgb,verify_w,adjoint
from .r33_light import direction
from .r33_adapt import query
from .r32_motion import arr,T,precise
N=data.N
STEPS=(0,1,4,8,16,24)
PIXELS=448*672
def prepare_light(bank,M,rule):
    kind={'full':['full'],'std':['std'],'both':['full','std'],'multi':['full','std','small']}[rule]
    views=[];X=M['base'][0];bar=torch.zeros_like(X);h=X.new_zeros(len(X));a0=0.
    for s in kind:
        for cam,im in bank[s]:
            f=query(cam,M);u=direction(cam,X)
            # Per-image average, identical total weight across resolution arms.
            wgt=PIXELS/(im.shape[0]*im.shape[1]*len(kind))
            _,w,_=adjoint(cam,f)
            a=verify_w(cam,f);a0=max(a,a0)
            v=w[:,0]*wgt
            h+=v;bar+=v[:,None]*u
            views.append(dict(cam=cam,y=im,op=f,d=u,v=v,weight=wgt))
    origin=bar/h[:,None].clamp_min(1.e-12)
    assert torch.isfinite(origin).all()
    return views,h,origin,a0

def load(scene,pin,front,geo):
    trip,meta=Q.read(scene,pin)
    par=Q.folder(scene,front);d=Q.folder(scene,geo)
    sf=rec.verify(par);sg=rec.verify(d)
    for w in (sf,sg):assert w['request']['source']==meta and w['request']['pin']==pin
    assert sg['request']['parent']==rec.sha(par/'verified.json')
    w=Q.load(par/'front.npz');a=Q.load(d/'geometry.npz')
    c0=T(a.pop('color0'));geom=sh.tensors(a)
    assert set(a)==set(sh.GEOMETRY)
    assert torch.equal(c0,T(w['rgb']).reshape(-1,3)/255.) and len(c0)==N*PIXELS
    K,E,img,_=trip
    assert np.array_equal(E,w['E'])
    H=(geom['xyz'],geom['quat'],geom['scale'],c0,geom['axis'][:,1:].contiguous())
    M=mix.make(H,geom['reference'],geom['axis'].T.contiguous(),c0)
    full=[(calibration(x,y,*z.shape[:2]),T(z)/255.) for x,y,z in zip(arr(T(K)),E,img)]
    return M,w,dict(full=full,std=cameras(w)),geom,c0,rec.sha(d/'verified.json'),meta
def conditioning(S,L):
    views,h,bar1,ad=S
    assert len(views)==2*N and ad<1.e-6
    for i in range(N):assert torch.equal(views[i]['d'],views[i+N]['d'])
    lam=linear.penalty(h,L,.035)
    if L==1:
        origin,P,err=base.prepare_preconditioner(views,h,bar1,.035,True)
        return origin,P,err,lam
    D=sh.width(L)
    origin=h.new_empty((len(h),D));P=h.new_empty((len(h),D,D))
    worst=h.new_zeros((),dtype=torch.float64)
    I=torch.eye(D,device=h.device,dtype=torch.float64)[None]
    for j in range(0,len(h),24576):
        r=slice(j,j+24576)
        v=torch.stack([m['v'][r] for m in views],1)
        x=sh.design(torch.stack([m['d'][r] for m in views[:N]],1),L)
        mu=linear.center(x.double(),v[:,:N].double()+v[:,N:].double()).float()
        mu[:,:3]=bar1[r]
        origin[r]=mu
        u=(x-mu[:,None]).double()
        A=torch.bmm(u.transpose(1,2),(v[:,:N].double()+v[:,N:].double())[:,:,None]*u)
        A+=torch.diag(lam.double())[None]
        inv,info=torch.linalg.inv_ex(A,check_errors=False)
        assert info.abs().max()==0
        worst=torch.maximum(worst,(torch.bmm(A,inv)-I).abs().amax())
        P[r]=inv.float()
    err=float(worst)
    assert err<1.e-6 and torch.isfinite(P).all() and torch.isfinite(origin).all(),err
    return origin,P,err,lam
def colors(c,B,x):
    return c+(B*x[:,:,None]).sum(1)
def fit(S,c0,L,folder,geom):
    t=time.monotonic()
    views,h,_,adj=S
    bar,P,err,lam=conditioning(S,L)
    U=[sh.design(v['d'],L)-bar for v in views[:N]]
    denom=(h+.035)[:,None]
    c=c0.clone();y=c.clone();B=c0.new_zeros((len(c0),sh.width(L),3));T1=B
    best=math.inf;records=[];images=[]
    print('SOLVE5',L,'preconditioner',err,round(time.monotonic()-t,2),flush=True)
    for step in range(25):
        if step:
            j=step-1;g=.035*(y-c0);b=lam[None,:,None]*T1
            for no,v in enumerate(views):
                u=U[no%N];x=colors(y,T1,u)
                _,a,_=adjoint(v['cam'],set_rgb(v['op'],x),v['y'])
                grad=v['weight']*a;g+=grad;b+=u[:,:,None]*grad[:,None,:]
            nex=(y-g/denom).clamp(0,1);mom=j/(j+3.)
            y=nex+mom*(nex-c);c=nex
            nex=T1-torch.bmm(P,b)
            T1=nex+mom*(nex-B);B=nex
        if step not in STEPS:continue
        cost=c0.new_zeros(());clipped=c0.new_zeros(());deployment=c0.new_zeros(())
        val=.035*(c-c0).square().sum()+(B.square()*lam[None,:,None]).sum()
        for no,v in enumerate(views):
            x=colors(c,B,U[no%N])
            pred=render(v['cam'],*set_rgb(v['op'],x))['rgb']
            rgb=render(v['cam'],*set_rgb(v['op'],x.clamp(0,1)))['rgb']
            mse=(pred-v['y']).square().mean()
            dep=(rgb-v['y']).square().mean()
            cost+=v['weight']*(pred-v['y']).square().sum()
            deployment+=v['weight']*(rgb-v['y']).square().sum()
            clipped+=((x<0)|(x>1)).sum()
            images.append(dict(L=L,step=step,source=no%N,role='full' if no<N else 'std',
                mse=float(mse),deployment=float(dep),psnr=float(-10*torch.log10(dep.clamp_min(1.e-16)))))
        div=N*3*PIXELS
        obj=float((cost+val)/div)
        assert math.isfinite(obj) and torch.isfinite(B).all()
        if obj<best:
            best=obj;choice=step;cc=c;bb=B
        row=dict(L=L,step=step,obj=obj,mse=float(cost/div),reg=float(val/div),deployment=float(deployment/div),
             clip=float(clipped/(c0.numel()*2*N)),choice=choice,adjoint=adj,inverse=err,
             shift=float((c-c0).abs().mean()),elapsed=time.monotonic()-t)
        print('COLOR5',L,step,choice,obj,row['deployment'],row['elapsed'],flush=True)
        records.append(row)
    del P,U
    out=dict(geom,color=c,coeff=B,origin=bar)
    path=folder/f'SH{L}.npz'
    with rec.produce(path) as f:meta=sh.encode(f,out)
    chosen=path
    if choice!=24:
        chosen=folder/f'SH{L}-best.npz'
        with rec.produce(chosen) as f:sh.encode(f,dict(geom,color=cc,coeff=bb,origin=bar))
    q=sh.read(path)
    assert all(np.array_equal(sh.numpy(out[k]),q[k]) for k in q)
    assert sh.inspect(q)==(N*PIXELS,L)
    exported=sh.tensors(q)
    for no,v in enumerate(views[N:]):
        desired=colors(c,B,sh.design(v['d'],L)-bar)
        assert torch.equal(sh.raw(exported,v['d']),desired)
    return records,images,dict(L=L,step=24,file=path.name,bestfile=chosen.name,selected=choice,
         seconds=time.monotonic()-t,geometry=meta['geometry'],schema=meta['schema'],degree=meta['degree'])
@torch.no_grad()
def execute(scene,pin,front,geo,tag):
    precise();Q.k.reset39();torch.cuda.reset_peak_memory_stats()
    d=Q.folder(scene,tag);t=time.monotonic()
    M,w,views,geom,c0,h,meta=load(scene,pin,front,geo)
    req=Q.population(pin,scene,tag,__file__,source=meta,parent=h,probes=list(STEPS),
        reg=.035,orders=[1,3],format=sh.SCHEMA,geometry=sh.geo_digest(geom))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE5',scene,tag,flush=True);return
    rec.put(d/'request.json',req)
    S=prepare_light(views,M,'both')
    print('SHARED5',scene,len(c0),len(S[0]),S[-1],time.monotonic()-t,flush=True)
    records=[];images=[];report=[];files=[d/'request.json']
    for L in (1,3):
        folder=d/f'L{L}';q=dict(req,L=L)
        if not (folder/'verified.json').exists():
            a,b,r=fit(S,c0,L,folder,geom)
            assert r['geometry']==req['geometry'] and r['degree']==L
            rec.table(folder/'trace.csv',a);rec.table(folder/'source.csv',b)
            rec.seal(folder,q,[folder/k for k in sorted({'trace.csv','source.csv',r['file'],r['bestfile']})],fit=r,
                     peak=torch.cuda.max_memory_allocated())
        r=rec.verify(folder,q)['fit'];report.append(r);files.append(folder/'verified.json')
        print('LOCK5',L,r,flush=True)
        gc.collect();torch.cuda.empty_cache()
    assert len(set(x['geometry'] for x in report))==1
    rec.seal(d,req,files,fits=report,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('COLORPAIR5',scene,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=data.SCENES,required=True)
    p.add_argument('--pin',required=True);p.add_argument('--front',default='front1')
    p.add_argument('--geo',default='geo1');p.add_argument('--tag',default='rgb1')
    a=p.parse_args();Q.M.configure();execute(a.scene,a.pin,a.front,a.geo,a.tag)
