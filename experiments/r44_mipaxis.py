"""43E Axis3, AxisEq3 for the fixed nested Bonsai experiment.
Use all N distinct source directions, original mipshade primal optimizer.
Training actions never open a held-out photo, a test report or a reference prediction.
"""
import argparse,math,time,gc,os,sys,importlib.util
from pathlib import Path
import numpy as np,torch
from . import r44_mipshade as S0,r44_mipfront as Q,r44_mipdata as data,r43_record as rec
from . import r43_linear as linear,r43_points as sh
from .r44_mipshade import STEPS,PIXELS,colors,render,adjoint,set_rgb,precise
N=data.N
KEYS={"3":{"old":"f5c944ee8dbd97e0f6864e8b0d3640cc4368b3e0c4dd6c5655dddb12d892a0c6","pin":"a2c0d68f4401bd88b193995e10dd71bdda75ccf3285f5937411be4385c9af396","match":"9ef4ef5fdf31983e211f1af38e424c5e62e8dacca3d590d3721cc1a629421a66","colors":"2b462706f40c7fae6482da640f638f2803f3f1c68dc47fac95686e99fbb2bc13","test":"c55ac6a3ad84c2683d1d7e842d797531e722cf4cbc7a2791d762e8fe1335669b"},"5":{"old":"b3b698881490f5a7d07f0929401cd761319163da5f08847088d467d5c1011ba8","pin":"9e087f0d93f0a955246800fea84f69c5c15faf3d33b20cc7b191474fc4fd2e02","match":"87400868c4fa2e65d87ed1851551d9fba21f081ba5d075e5023ac1bbbb9d809b","colors":"96fdec7feacac981568315f2b980def2bd2371dc6107d25666e7dc6cedb7473b","test":"ae94f306951cd61f81bd3c873311cb43823586a83d435526a0707878b7f07f75"}}
K=KEYS[str(N)]
SC='bonsai'
EPS=.10
AXES=('Axis3','AxisEq3','Fixed')
def test43():
    p=rec.base()/'src/072dbbdec/experiments/r43_observable.py'
    rec.match(p,'5081955952f6cf316f7a5d1d5da5aa99fdc7ca1629fee44729a509a8b53d5be7')
    spec=importlib.util.spec_from_file_location('experiments._axis_source43',p)
    src=importlib.util.module_from_spec(spec);spec.loader.exec_module(src)
    assert src.EPS==EPS
    return src
def inv(a):
    q,z=torch.linalg.inv_ex(a,check_errors=False)
    assert z.abs().max()==0
    return (q+q.transpose(1,2))*.5
def transpose(x):return x.transpose(1,2)
def identity(x):return torch.eye(x.shape[-1],device=x.device,dtype=x.dtype)[None]
def inputs(u,v,lam):
    assert u.dtype==v.dtype==lam.dtype==torch.float64
    a=u*v.sqrt()[:,:,None]
    x=a*lam.rsqrt()
    return a,x,x@transpose(x)
def precision(x,g,lam):
    # M^-1 = (I-X^T (eps I+(1+eps)XX^T)^-1 X)/eps.
    w=identity(x)-transpose(x)@inv(EPS*identity(g)+(1+EPS)*g)@x
    return w*lam.sqrt()[None,:,None]*lam.sqrt()/EPS
def eigs(g):
    # Small symmetric readback on CPU; no rank truncation.
    y=np.linalg.eigvalsh(g.cpu().numpy())
    assert np.isfinite(y).all() and y.min()>-1.e-7
    return torch.from_numpy(y).to(g.device).clamp_min_(0)
def tune(z):
    old=z/(1+z);alt=z*(EPS+old);target=old.sum()
    assert target>0
    lo=z.new_tensor(.125);hi=z.new_tensor(16.)
    for _ in range(40):
        mid=.5*(lo+hi);t=alt*mid
        ls=(t/(1+t)).sum()<target
        lo=torch.where(ls,mid,lo);hi=torch.where(ls,hi,mid)
    fact=float(.5*(lo+hi))
    t=alt*fact
    assert abs(float((t/(1+t)).sum()/target)-1)<1.e-8
    return fact,float(target),float((alt/(1+alt)).sum())
def check():
    old=test43();torch.manual_seed(44826);worst=[]
    for n in (3,5):
        d=torch.randn(101,n,3,dtype=torch.double);d/=d.norm(dim=-1,keepdim=True)
        v=torch.rand(101,n,dtype=torch.double)*4.;v[0]=0.;v[1,1:]=0.;v[2,2:]=0.;d[3]=d[4,0]
        y=sh.design(d,3);u=y-linear.center(y,v)[:,None]
        lam=linear.penalty(d,3,.035);a,x,g=inputs(u,v,lam)
        R=precision(x,g,lam)
        l,vec=torch.linalg.eigh(transpose(x)@x)
        Rref=(vec*(EPS+l/(1+l)).reciprocal()[:,None,:])@transpose(vec)
        Rref=Rref*lam.sqrt()[None,:,None]*lam.sqrt()
        fact,df,eff=tune(eigs(g))
        for scale in [1.,fact]:
            A=R/scale+transpose(a)@a
            P=inv(A)
            coeff=P@transpose(u)
            b=torch.randn(101,n,3,dtype=torch.double)*v[:,:,None]
            q=coeff@b
            errors=[(Rref-R).abs().max(),(A@P-identity(A)).abs().max(),
                    (A@q-transpose(u)@b).abs().max(),(q[:2]).abs().max()]
            if n==3:
                t=old.prepare(d,v,3,'Axis' if scale==1. else 'AxisEq')
                errors+=[(coeff-t['C']).abs().max(),(u@coeff-t['H']).abs().max(),
                      (old.penalty(t,q)-(q*(R@q)).sum()/scale).abs()/(q.square().sum()+1.)]
            worst+=list(map(float,errors))
        print('AXIS_TEST',n,df,eff,fact,max(worst),flush=True)
    assert max(worst)<2.e-7
def tiles(n):
    for j in range(0,n,20480):yield slice(j,min(j+20480,n))
def initialize(S):
    views,h,bar1,ad=S
    assert len(views)==2*N and ad<1.e-6
    for i in range(N):assert torch.equal(views[i]['d'],views[i+N]['d'])
    lam=linear.penalty(h.double(),3,.035)
    bar=h.new_empty((len(h),15));R=h.new_empty((len(h),15,15),dtype=torch.float64);A=torch.empty_like(R)
    z=torch.empty((len(h),N),dtype=torch.double,device=h.device)
    bins=np.zeros(N+1,dtype='int64')
    for r in tiles(len(h)):
        v=torch.stack([m['v'][r] for m in views],1).double()
        v=v[:,:N]+v[:,N:]
        assert v.min()>=0
        sig=sh.design(torch.stack([m['d'][r] for m in views[:N]],1),3)
        mu=linear.center(sig.double(),v).float();mu[:,:3]=bar1[r];bar[r]=mu
        u=(sig-mu[:,None]).double()
        a,x,g=inputs(u,v,lam)
        z[r]=eigs(g)
        R[r]=precision(x,g,lam);A[r]=transpose(a)@a
        bins+=np.bincount((v>0).sum(1).cpu().numpy(),minlength=N+1)
    factor,old,eff=tune(z)
    assert sum(bins)==len(h) and torch.isfinite(R).all() and torch.isfinite(bar).all()
    diag=dict(fixed_dof=old,axis_dof=eff,equal_scale=factor,support=bins.tolist(),
              near_zero=float(z[:,0].max()),rank_above1=int((z>1).sum()))
    return bar,R,A,diag
def operator(A,R,scale,expected):
    P=torch.empty_like(A,dtype=torch.float32);err=0.;total=0.
    for r in tiles(len(P)):
        a=A[r].double();t=a+R[r].double()/scale
        y=inv(t)
        err=max(err,float((t@y-identity(t)).abs().max()))
        total+=float((a*y).sum())
        P[r]=y.float()
    print('AXIS_SOLVE',scale,err,total,expected,flush=True)
    assert err<1.e-6 and abs(total/expected-1)<1.e-4 and torch.isfinite(P).all()
    return P,(R/scale).float(),err,total
def fit(S,c0,L,folder,geom,bar,P,R,err):
    t=time.monotonic()
    views,h,_,adj=S
    U=[sh.design(v['d'],L)-bar for v in views[:N]]
    denom=(h+.035)[:,None]
    c=c0.clone();y=c.clone();B=c0.new_zeros((len(c0),sh.width(L),3));T1=B
    best=math.inf;records=[];images=[]
    print('SOLVE5',L,'preconditioner',err,round(time.monotonic()-t,2),flush=True)
    for step in range(25):
        if step:
            j=step-1;g=.035*(y-c0);b=torch.bmm(R,T1)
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
        val=.035*(c-c0).square().sum()+(B*torch.bmm(R,B)).sum()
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
    del U
    out=dict(geom,color=c,coeff=B,origin=bar)
    path=folder/f'SH{L}.npz'
    with rec.produce(path) as f:meta=sh.encode(f,out)
    chosen=path
    q=sh.read(path)
    assert all(np.array_equal(sh.numpy(out[k]),q[k]) for k in q)
    assert sh.inspect(q)==(N*PIXELS,L)
    exported=sh.tensors(q)
    for no,v in enumerate(views[N:]):
        desired=colors(c,B,sh.design(v['d'],L)-bar)
        assert torch.equal(sh.raw(exported,v['d']),desired)
    return records,images,dict(L=L,step=24,file=path.name,selected=24,train_minimum=choice,
         seconds=time.monotonic()-t,geometry=meta['geometry'],schema=meta['schema'],degree=meta['degree'])

def location(tag):
    assert tag.isalnum()
    return Q.folder(SC,tag)
def parents():
    d=Q.folder(SC,'rgb1')
    rec.match(d/'verified.json',K['colors']);q=rec.verify(d)
    assert q['request']['pin']==K['pin']
    e=rec.verify(d/'L3')['fit']
    assert e['degree']==3 and e['step']==24 and e['geometry']==q['request']['geometry']
    return q['request']
@torch.no_grad()
def run(tag):
    Q.M.configure();precise();Q.k.reset39();torch.cuda.reset_peak_memory_stats()
    d=location(tag);t=time.monotonic();p=parents()
    M,w,views,geom,c0,h,meta=S0.load(SC,K['pin'],'front1' if N==5 else 'front2','geo1')
    assert p['parent']==h and p['source']==meta and p['geometry']==sh.geo_digest(geom)
    req=Q.population(K['pin'],SC,tag,__file__,source=meta,parent=h,fixed=K['colors'],
         reg=.035,eps=EPS,arms=list(AXES),steps=24,degree=3,geometry=p['geometry'],inputs=N)
    if (d/'verified.json').exists():
        rec.verify(d,req);print('AXIS_EXIST',N,rec.sha(d/'verified.json'));return
    rec.put(d/'request.json',req);files=[d/'request.json']
    S=S0.prepare_light(views,M,'both')
    bar,R,A,diag=initialize(S);print('AXIS_CONFIG',N,diag,time.monotonic()-t,flush=True)
    rec.put(d/'support.json',diag);files.append(d/'support.json')
    for mode in AXES:
        folder=d/mode
        fac=1. if mode!='AxisEq3' else diag['equal_scale']
        param=dict(req,mode=mode,scale=fac)
        if not (folder/'verified.json').exists():
            op=R
            if mode=='Fixed':
                op=torch.diag(linear.penalty(R,3,.035))[None].expand_as(R)
            P,B,e,df=operator(A,op,fac,diag['axis_dof' if mode==AXES[0] else 'fixed_dof'])
            a,b,r=fit(S,c0,3,folder,geom,bar,P,B,e)
            assert r['geometry']==req['geometry'] and r['degree']==3
            rec.table(folder/'trace.csv',a);rec.table(folder/'source.csv',b)
            rec.seal(folder,param,[folder/k for k in ('trace.csv','source.csv',r['file'])],fit=r,
                     peak=torch.cuda.max_memory_allocated(),dof=df)
            del P,B,op;gc.collect();torch.cuda.empty_cache()
        rec.verify(folder,param);files.append(folder/'verified.json')
        print('AXIS_FIT',N,mode,rec.sha(files[-1]),flush=True)
    rec.seal(d,req,files,elapsed=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('AXIS_LOCK',N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','fit'])
    p.add_argument('--tag',default='axis2')
    a=p.parse_args()
    if a.action=='check':check()
    else:run(a.tag)
