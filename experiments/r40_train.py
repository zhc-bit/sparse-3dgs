"""R40C. Marginalize source-chart erasures at a fixed multi-view Gaussian support.
No scoring cameras, geometry reference, ground-truth labels or evaluation process here.
"""
from .r34_risk import *
from .r39_field import capture39
from .r40_state import args40,root39,freeze40,get39,receipt39,saved40,out40,finish40
from .r34_atlas import package,pts,unpack
from .r33_light import signature
ARMS40=['Base','Self','Up','Random','Block','Conditional','Expected']
def labels40(n):
    h,b=504,672;p=h*b
    g=np.random.default_rng(6200+n)
    src=np.repeat(np.arange(3),p).reshape(3,h,b)
    # One deletion at every address, balanced also in 24x24 image blocks.
    block=(src+np.repeat(np.repeat(g.integers(0,3,(1,h//24,b//24)),24,1),24,2))%3
    groups=dict(Source=src,Block=block,Random=g.permutation(src.ravel()))
    for k,x in groups.items():
        assert all(np.bincount(x.ravel())==p)
    return {k:T(x.reshape(-1),torch.long) for k,x in groups.items()}
PROGRAM40=PROGRAM+r"""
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
 else if(mode==3){
    float w=fmaxf(1.e-6f,1.f-t);loss=s/w;ds=1.f/w;dt=1.f-t>1.e-6f?s/(w*w):0.f;
 }else{loss=s+t;ds=1.f;dt=1.f;}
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

PROGRAM40+=r"""
extern "C" __global__ void possible40(
 const int *ptr,const int *ids,const float *g,const float *z,const float *goal,
 const int *source,float *out,int v,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 float y=goal[i];out[i]=0.f;
 if(y<=0.f)return;
 float H=0.f;
 for(int j=ptr[i];j<ptr[i+1];j++){
    if(source[ids[j]]==v || fabsf(z[j]-y)>2.5f)continue;
    float a=.86f*g[j];
    if(a>=1.f/255.f)H-=log1pf(-a);
 }
 if(H>=.69314718056f)out[i]=y;
}
"""
def gate40(e,q,source):
    n=q['n'];r=torch.empty_like(q['goal'])
    e('possible40',n,q['ptr'],q['ids'],q['factor'],q['depth'],q['goal'],source,r,q['view'],n)
    return r

def verify40(e):
    results=verify34(e)
    num,layers=53,9
    gen=np.random.default_rng(473)
    h=T(gen.uniform(.25,.75,(num,layers)));a=T(gen.uniform(.15,.65,(num,layers)))
    z=T(gen.uniform(495,505,(num,layers)));y=T(np.full((num,),500.))
    labels=torch.arange(num*layers,device='cuda',dtype=torch.int32)%3
    q=dict(n=num,factor=h.ravel(),depth=z.ravel(),goal=y,view=1,
        ptr=torch.arange(0,num*layers+1,layers,dtype=torch.int32,device='cuda'),
        ids=torch.arange(num*layers,dtype=torch.int32,device='cuda'))
    marked=(labels!=1).reshape_as(z)
    can=1.-torch.where(marked&(abs(z-y[:,None])<=2.5),1.-.86*h,1.).prod(-1)
    q['goal']=gate40(e,q,labels)
    assert torch.equal(q['goal']>0,can>=.5) and 0<int((can>=.5).sum())<num
    errors=[]
    for mode in [2,3]:
        x=a*marked.float();g=torch.zeros_like(x)
        v=direct34(e,q,mode,x.ravel(),g.ravel(),2.,True)
        with torch.enable_grad():
            u=a.double().requires_grad_(True)
            c=u*h*marked
            t=torch.cat([torch.ones_like(c[:,:1]),(1.-c).cumprod(1)],dim=1)
            acc=(c*t[:,:-1]*((z.double()-500.).abs()/5.).clamp_max(1.)).sum(1)
            out=(acc+t[:,-1] if mode==2 else acc/(1.-t[:,-1]))*2.*(q['goal']>0)
            dg=torch.autograd.grad(out.sum(),u)[0]
        er=[float((out.detach()-v[:,0]).abs().max()),float((g-dg).abs().max())]
        assert max(er)<1.e-5,er
        errors.append(er)
    results.update(control=errors,extra=num*layers*2)
    return results

def extra40(bank,n,e):
    labels=labels40(n)
    source=labels['Source'].int().contiguous()
    masks={(j,v):(x!=v).float() for j,x in labels.items() for v in range(3)}
    for q in bank:
        q['external']=gate40(e,q,source)
        q['erase']={k:masks[k,q['view']] for k in labels}
    base=sum(int((q['goal']>0).sum()) for q in bank)
    alt=sum(int((q['external']>0).sum()) for q in bank)
    assert 0<alt<=base
    return dict(eligible=alt,all_measured=base)
def extra_loss40(e,q,a,g,arm,grad,weight=2.):
    key={'Conditional':'Source','Self':'Source'}.get(arm,arm)
    x=a if key=='Up' else a*q['erase'][key]
    plus=dict(q,goal=q['external'])
    return direct34(e,plus,3 if arm=='Conditional' else 2,x,g,weight,grad)
def fit40(n,e,bank,x0,arm,history):
    bound=arm=='Bound'
    assert arm in ARMS40
    mode=0 if arm=='Expected' else 2
    weight=4.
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
                if arm not in ('Base','Expected'):
                    value+=extra_loss40(e,q,a,u,arm,grad)[:,0].sum()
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
def verify40export(n,key,d,files,M,w,rows):
    a=package(M);archive(d,files,key,**{k:a[k] for k in ('axis','color','origin','coeff')})
    f=io.verified(d/(key+'.npz'),files[key+'.npz'])
    with np.load(f,allow_pickle=False) as read:
        b0={k:a[k] for k in ('xyz','quat','scale','reference')}
        b0.update({k:read[k] for k in read})
    pts.inspect_arrays(b0);assert all(np.array_equal(a[j],b0[j]) for j in a)
    a1=pts.cuda(b0);m=unpack(a1)
    h,b=w['z'].shape[-2:]
    for i,(k,v) in enumerate(zip(w['K'],w['E'])):
        st=time.monotonic();cam=calibration(k,v,h,b)
        A=query(cam,M);B=query(cam,m)
        assert all(torch.equal(x,y) for x,y in zip(A,B))
        image=render(cam,*A);torch.cuda.synchronize()
        t=time.monotonic();r=pts.rays(a1,k,v,h,b);torch.cuda.synchronize()
        dt=1000*(time.monotonic()-t)
        expected={'rgb':image['rgb'],'z':depth32(image),'alpha':image['alpha']}
        err={k:float((v-expected[k]).abs().max()) for k,v in r.items()}
        assert max(err.values())==0.,err
        rows.append(dict(scan=n,arm=key,camera=i,infer_ms=dt,**err))
    return dict(count=len(a['xyz']),nbytes=f.stat().st_size,raw=sum(q.nbytes for q in a.values()),
                digest=signature(M),sha=files[key+'.npz'])

def solve40(n,key,w,e,views,d,files,H,F0,c0,bank,z,x0,support):
    tr=[];pa=[];ch=[];so=[];ex=[];loss=key
    torch.cuda.synchronize();ta=time.monotonic()
    coef,r=fit40(n,e,bank,x0,key,tr);torch.cuda.synchronize();t1=time.monotonic()
    for v in tr:v.update(arm=key,loss_type=loss)
    M=make(H,F0,coef,c0);scores=quality_w(e,bank,coef)
    for q0 in bank:ch.append(check_predictions(e,q0,w,query(q0['cam'],M),key,n))
    assert sum(int(t0['invalid'])+int(t0['error']) for t0 in ch)==0
    per=[]
    for q in bank:
        a=torch.lerp(coef[0],coef[1],q['mix']).clamp(0.,.86)
        per.append(extra_loss40(e,q,a,a,'Self',False,1.)[:,0].sum())
    test=float(sum(per)/support['eligible'])
    torch.cuda.synchronize();tk=time.monotonic()
    c,b,o,at=radiance(n,key,prepare_light(views,M,'both'),c0,24,.035,True,pa)
    rgb=light(M,c,b,o);torch.cuda.synchronize();t2=time.monotonic()
    so+=replay_cam(w,rgb,idmap(z),n,key)[0]
    rec=verify40export(n,key,d,files,rgb,w,ex)
    rate=dict(scan=n,arm=key,objective=loss,geom=digest(H[:3]),external=test,**support,optical=t1-ta,checks=tk-t1,emit=t2-tk,chosen=at,
            save=time.monotonic()-t2,psnr=float(np.mean([zz['psnr'] for zz in so])),low=float(coef[0].mean()),high=float(coef[1].mean()),
            **r,**scores,**{j:sum(t0[j] for t0 in ch) for j in
                 ('on','possible','cert','strong','actual','before','new','harm','error','invalid','hit','lost')})
    return dict(rate=rate,state=rec,trace=tr,paint=pa,checks=ch,source=so,export=ex)

@torch.no_grad()
def run40c(n,tag,lock,keys):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved40(n,tag,lock,keys):return
    d=out40(n,tag);files={};states={}
    prior=root39(n,'K');src=prior+'Input';parent=prior+'Measure'
    data=get39(n,parent,'Atlas');w=get39(n,src,'evidence');views=capture39(n,w,src)
    e=Device(d,PROGRAM40,('collect','pick','lines','solve','direct34','possible40'))
    tests=verify40(e);print('TEST40',n,tests,flush=True)
    z=T(data['z']);y=T(data['target']);gt=T(data['mask'],torch.bool)
    H=build(w,z);F0=reference_cam(w,H);c0=T(w['rgb']).reshape(-1,3)/255.
    assert torch.equal(c0,H[3])
    geom=dict(zip(['xyz','quat','scale','reference'],(*H[:3],F0)))
    ori=get39(n,prior,'Atlas')
    for k,x in geom.items():assert np.array_equal(arr(x),ori[k]),k
    del ori
    bank=collect34w(e,n,w,H,y,gt);mix_mats(w,H,F0,bank)
    x0=torch.stack([H[0].new_full((len(H[0]),),p0) for p0 in (.24,.86)])
    support=extra40(bank,n,e)
    torch.cuda.synchronize();build_time=time.monotonic()-tic
    print('SUPPORT40',n,support,build_time,flush=True)
    identity=dict(lock=lock,keys=keys,code=io.sha(Path(__file__)),solver='source')
    rows=[];checks=[];paint=[];sources=[];trace=[];probes=[]
    for key in keys:
        t=time.monotonic();path=d/(key+'-stage.json')
        if path.exists():
            q=io.read(path);assert q['identity']==identity
            io.verified(d/(key+'.npz'),q['state']['sha']);files[key+'.npz']=q['state']['sha']
        else:
            q=solve40(n,key,w,e,views,d,files,H,F0,c0,bank,z,x0,support)
            q.update(identity=identity);io.put(path,q)
        files[path.name]=io.sha(path);states[key]=q['state'];rows.append(q['rate'])
        checks+=q['checks'];sources+=q['source'];paint+=q['paint'];trace+=q['trace'];probes+=q['export']
        emit34(d,rows,checks,trace,paint,sources,probes)
        print('FIT39',n,key,q['rate']['actual'],q['rate']['cert'],round(q['rate']['loss'],6),
               round(time.monotonic()-t,1),round(time.monotonic()-tic,1),flush=True)
    finish40(n,tag,d,files,__file__,tic,arms=keys,lock=lock,src=src,parent=parent,states=states,
        tests=tests,type='delta',base=prior,geometry_key='Atlas',graph_seconds=build_time,support_count=support,video=0)
if __name__=='__main__':
    a,ns=args40();torch.set_num_threads(2)
    prior=root39(ns[0],'K')
    lock=freeze40([prior,prior+'Input',prior+'Measure'],ns)
    for n in a.scan:run40c(n,a.out,lock,ARMS40)
