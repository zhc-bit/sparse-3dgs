"""34W. Composite probability and depth losses as same-geometry alternatives to interval bounds.
Independent coverage, anchors, photographs and posterior checks are identical across all arms.
"""
from .r34_step import *
from .r33_field import operator
from . import r33_field as constraints, r34_scalar as ref
from unittest.mock import patch
from math import cos,pi
LOSSES=['Expected','Interval','Risk']
NAMES34W=['Bound']+[k+q for k in LOSSES for q in ('1','4')]
PROGRAM_W=PROGRAM+r"""
__device__ float fval(float x,int mode){
    if(mode==0)return x;
    if(mode==1)return fabsf(x)<=1.f?1.f:0.f;
    return fminf(1.f,.5f*fabsf(x));
}
// Conditional on the branch trace, S = sum_i T_i * alpha_i * f_i, T is final transmittance.
// dS/da_j = g_j * (T_j*f_j - (S-S_through_j)/(1-alpha_j)).
extern "C" __global__ void direct34(
 const int *ptr,const int *idx,const float *kernel,const float *z,const float *target,
 const float *a,float *grad,float *info,int n,int mode,float weight,int deriv){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float y=target[i];info[2*i]=0.f;info[2*i+1]=0.f;if(y<=0.f)return;
 int p=ptr[i],end=ptr[i+1];float t=1.f,s=0.f;
 for(int j=p;j<end;j++){
    float v=kernel[j]*a[idx[j]];if(v<1.f/255.f)continue;
    float u=t*(1.f-v);if(u<.0001f){end=j;break;}
    s+=t*v*fval((z[j]-y)/2.5f,mode);t=u;
 }
 float ds,dt,loss;
 if(mode==0){
    float w=fmaxf(1.e-6f,1.f-t),b=s/w;
    loss=fabsf(b)<=1.f?.5f*b*b:fabsf(b)-.5f;
    ds=fminf(1.f,fmaxf(-1.f,b))/w;
    dt=1.f-t>1.e-6f?ds*b:0.f;
 }else if(mode==1){loss=logf(1.01f/(s+.01f));ds=-1.f/(s+.01f);dt=0.f;}
 else{loss=s+t;ds=1.f;dt=1.f;}
 info[2*i]=loss*weight;info[2*i+1]=1.f-t;
 if(!deriv)return;
 float prefix=0.f,vis=1.f;
 for(int j=p;j<end;j++){
    int id=idx[j];float g=kernel[j],v=g*a[id];
    if(v<1.f/255.f)continue;
    float f=fval((z[j]-y)/2.5f,mode);
    prefix+=vis*v*f;
    float gx=ds*(vis*f-(s-prefix)/(1.f-v))-dt*t/(1.f-v);
    atomicAdd(grad+id,gx*g*weight);
    vis*=1.f-v;
 }
}
"""
def direct34(e,q,mode,a,g,weight,deriv):
    n=q['n'];info=a.new_empty((n,2))
    e('direct34',n,q['ptr'],q['ids'],q['factor'],q['depth'],q['goal'],a,g,info,n,mode,float(weight),int(deriv))
    return info
def verify34(e):
    h,z,a,y=ref.inputs()
    n,p=h.shape
    q=dict(ptr=torch.arange(0,n*p+1,p,device='cuda',dtype=torch.int32),n=n,
        ids=torch.arange(n*p,device='cuda',dtype=torch.int32),
        factor=T(h),depth=T(z),goal=T(y))
    x=T(a.ravel());errors=[]
    for mode,(loss,jac) in enumerate(ref.check()):
        g=torch.zeros_like(x);v=direct34(e,q,mode,x,g,1.,True)
        error1=float(np.abs(arr(v)-loss).max())
        error2=float(np.abs(arr(g).reshape(h.shape)-jac).max())
        assert error1<1.e-5 and error2<5.e-5,(mode,error1,error2)
        errors.append((error1,error2))
    return dict(count=3*n*p,errors=errors,basic=micro(e))
def collect34w(e,n,w,H,Y,mask):
    measured=[];orig=constraints.incidence
    def keep(*a,**kw):
        x,u=orig(*a,**kw);measured.append((x['g'],x['z']))
        return x,u
    with patch.object(constraints,'incidence',keep):
        bank=constraints.assemble(e,n,w,H,Y,mask,(1,-3,3))
    assert len(bank)==len(measured)==9
    for q,(g,z) in zip(bank,measured):
        q.update(factor=g,depth=z)
        assert g.numel()==z.numel()==q['ids'].numel()
    return bank
def fit_w(n,e,bank,x0,arm,history):
    bound=arm=='Bound'
    mode=None if bound else LOSSES.index(arm[:-1])
    weight=8. if bound else float(arm[-1])
    def energy(x,grad):
        g=x-x0
        value=.5*g.square().sum()
        for q in bank:
            t=q['mix'];a=torch.lerp(x[0],x[1],t).clamp(0.,.86)
            r=operator(e,q,'z',a,a,a,8. if bound else 0.,2.,2)
            value+=.5*r[:,3].sum()
            u=torch.zeros_like(a)
            if grad:operator(e,q,'z',a,u,a,8. if bound else 0.,2.,0)
            if not bound:
                v=direct34(e,q,mode,a,u,weight,grad)
                value+=v[:,0].sum()
            if grad:
                g[0]+=(1.-t)*u;g[1]+=t*u
        return float(value/x0.numel()),g
    x=x0.clone();m=torch.zeros_like(x);v=m.clone()
    high=float('inf');best=x.clone();at=-1
    for step in range(49):
        b,g=energy(x,step<48)
        assert math.isfinite(b)
        if step==0:init=b
        if b<high:best=x.clone();high=b;at=step
        if step in (0,1,4,8,16,24,32,40,48):
            history.append(dict(scan=n,arm=arm,iteration=step,loss=b,initial=init,best=high,chosen=at,
                delta=float((x-x0).abs().mean()),low=float(x[0].mean()),high=float(x[1].mean())))
        if step==48:break
        m.mul_(.9).add_(g,alpha=.1)
        v.mul_(.999).addcmul_(g,g,value=.001)
        lr=.035*(.55+.45*cos(pi*step/47.))
        step_size=lr/(1.-.9**(step+1))
        x.addcdiv_(m,(v/(1.-.999**(step+1))).sqrt_().add_(1.e-8),value=-step_size).clamp_(0.,.86)
    assert high<=init and at>=0
    return best,dict(initial=init,loss=high,chosen_op=at,delta=float((best-x0).abs().mean()))
def quality_w(e,bank,x):
    metrics={}
    hit=sum(int((q['goal']>0).sum()) for q in bank)
    assert hit>0
    for i,k in enumerate(LOSSES):
        v=x.new_zeros(())
        for q in bank:
            a=torch.lerp(x[0],x[1],q['mix']).clamp(0.,.86)
            v+=direct34(e,q,i,a,a,1.,False)[:,0].sum()
        metrics[k]=float(v/hit)
    return metrics
@torch.no_grad()
def runw(n,tag,base,geom,keys,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved34(n,tag,lock,keys):return
    d=out(n,tag);files={};states={}
    _,w,a,G,p,m,goals,counts=construct(n,base[3],None)
    z=ladder(n,w,a,G,base,None)[geom];H=build(w,z);F0=reference_cam(w,H)
    y,gt=goals['combined'];views,hs=capture(n,w)
    assert hs==receipt(n,base[0])[1]['pixels']
    c0=T(w['rgb']).reshape(-1,3)/255.;assert torch.equal(c0,H[3])
    e=Device(d,PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=verify34(e);print('TEST',n,tests,flush=True)
    bank=collect34w(e,n,w,H,y,gt)
    mix_mats(w,H,F0,bank)
    previous=base[-1];arm0=geom+'Fit'
    from .r34_atlas import restore
    _,refm,_=restore(n,previous,arm0)
    assert digest(refm['parent']['base'][:3])==digest(H[:3])
    x0=torch.stack([H[0].new_full((len(H[0]),),p0) for p0 in (.24,.86)])
    identity=dict(lock=lock,keys=keys,code=io.sha(Path(__file__)),pixels=hs,geometry=digest(H[:3]))
    rows=[];checks=[];paint=[];sources=[];trace=[];probes=[]
    comp=[dict(scan=n,arm=arm0,**quality_w(e,bank,refm['parent']['a'])),
          dict(scan=n,arm=geom+'Fix',**quality_w(e,bank,x0))]
    table(d/'control.csv',comp);print('ORIGINAL',comp,flush=True)
    for key in keys:
        t=time.monotonic();path=d/(key+'-stage.json')
        if path.exists():
            q=io.read(path);assert q['identity']==identity
            io.verified(d/(key+'.npz'),q['state']['sha']);files[key+'.npz']=q['state']['sha']
        else:
            tr=[];pa=[];ch=[];so=[];ex=[]
            coef,r=fit_w(n,e,bank,x0,key,tr);torch.cuda.synchronize();t1=time.monotonic()
            M=make(H,F0,coef,c0)
            scores=quality_w(e,bank,coef)
            for q0 in bank:ch.append(check_predictions(e,q0,w,query(q0['cam'],M),key,n))
            assert sum(int(z['invalid'])+int(z['error']) for z in ch)==0
            tk=time.monotonic()
            c,b,o,at=radiance(n,key,prepare_light(views,M,'both'),c0,24,.035,True,pa)
            rgb=light(M,c,b,o)
            torch.cuda.synchronize();t2=time.monotonic()
            so+=replay_cam(w,rgb,idmap(z),n,key)[0]
            rec=verify_export(n,key,d,files,rgb,w,ex)
            rate=dict(scan=n,arm=key,field=geom,geom=digest(H[:3]),optical=t1-t,emit=t2-tk,chosen=at,
                psnr=float(np.mean([zz['psnr'] for zz in so])),low=float(coef[0].mean()),high=float(coef[1].mean()),
                **r,**scores,**{j:sum(t0[j] for t0 in ch) for j in
                 ('on','possible','cert','strong','actual','before','new','harm','error','invalid','hit','lost')})
            q=dict(identity=identity,rate=rate,state=rec,trace=tr,paint=pa,checks=ch,source=so,export=ex)
            io.put(path,q)
        files[path.name]=io.sha(path);states[key]=q['state'];rows.append(q['rate'])
        checks+=q['checks'];sources+=q['source'];paint+=q['paint'];trace+=q['trace'];probes+=q['export']
        emit34(d,rows,checks,trace,paint,sources,probes)
        print('BASELINE',n,key,q['rate']['actual'],q['rate']['cert'],round(q['rate']['loss'],6),
               round(time.monotonic()-t,1),round(time.monotonic()-tic,1),flush=True)
    close34(n,tag,d,files,lock,keys,states,tests,tic,rows,__file__,geometry=geom,pixels=hs,counts=counts,
        scalar=io.sha(Path(ref.__file__)),order=io.sha(Path(constraints.__file__)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--geom',choices=('DA','Field'),required=True)
    p.add_argument('--arms',nargs='+',choices=NAMES34W,default=NAMES34W)
    p.add_argument('--out',required=True)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns) and len(set(a.arms))==len(a.arms)
    base=parents34(ns)+[('34PA' if a.geom=='DA' else '34PB') if ns==DEV else '34U']
    lock={s:freeze(s,ns) for s in base}
    for n in a.scan:runw(n,a.out,base,a.geom,a.arms,lock)