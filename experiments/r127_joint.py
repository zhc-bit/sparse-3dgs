"""127A. Joint projected optical-depth correction with a diagonal quadratic bound and measured descent."""
from contextlib import contextmanager
from r53_diffuse import build
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R127A'
def operators(w,u,mask):
    z=T(u['z']);tex=T(w['rgb']).permute(0,3,1,2)/255.
    graph=[(a,q) for a,q,_ in RF.coeff32(tex,z,1,False)]
    data=torch.full((3,*z.shape),.09,dtype=z.dtype,device=z.device);data[0]=.004+mask.float()
    args=(data,graph,1.5,False,2.5)
    diag=RF.diag33(*args)
    def op(b,steps=128):
        rhs=torch.zeros_like(data);rhs[0]=b
        t=[];x,r=RF.pcg(rhs,diag,lambda q:RF.system(q,*args),steps,t)
        assert r<.004 and torch.isfinite(x).all()
        return x[0],r,t[-1][0]
    return op

MIX=r"""
extern "C" __global__ void balance127(
 const int *ptr,const int *ids,const float *g,const float *a,const float *test,
 float *grad,float *diag,float *stats,int n,int get) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float r=logf(.14f),s=0.f,b=0.f,rt=logf(.14f);
 for(int j=ptr[i];j<ptr[i+1];j++){
    int h=ids[j];float q=g[j],v=q*a[h],w=q/(1.f-v);
    r-=log1pf(-v);s+=w;b+=w*(test[h]-a[h]);rt-=log1pf(-q*test[h]);
 }
 float x=s>1.e-6f?1.f/s:0.f;
 stats[3*i]=r*x;stats[3*i+1]=(r+b)*x;stats[3*i+2]=rt*x;
 if(!get || x==0.f)return;
 for(int j=ptr[i];j<ptr[i+1];j++){
    int h=ids[j];float w=x*g[j]/(1.f-g[j]*a[h]);
    atomicAdd(grad+h,w*r*x);atomicAdd(diag+h,w);
 }
}
extern "C" __global__ void layer127(const int *ptr,const float *g,const float *dep,const float *z,float *ans,int n,int pile){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float lo=.24f,hi=.86f;
 for(int k=0;k<18;k++){
    float mid=(lo+hi)*.5f,tot=1.f;
    for(int j=ptr[i];j<ptr[i+1];j++){
       float w=g[j]*(pile?1.f:fmaxf(0.f,1.f-fabsf(dep[j]-z[i])*.2f));
       tot*=1.f-w*mid;
    }
    if(tot>.14f)lo=mid;else hi=mid;
 }
 ans[i]=((lo+hi)*.5f-.24f)/.62f;
}
extern "C" __global__ void prepare75(
 const int *ptr,const float *depth,const float *goal,const float *mass,const float *anchor,
 const float *series,float *cost,int n,int kind) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float p=mass[i];
 for(int j=ptr[i];j<ptr[i+1];j++) {
   float c=depth[j]-anchor[i],v=0.f;
   if(goal[i]>0.f){cost[j]=fval((depth[j]-goal[i])/2.5f,2);continue;}
   if(kind==0){
      float k=(c+17.f)*2.f;
      if(k>=0.f&&k<68.f){
         int b=(int)k;
         float r=k-b;
         v=series[b*n+i]*(1.f-r)+series[(b+1)*n+i]*r;
      }
      cost[j]=fminf(p,fmaxf(0.f,p-v));
   }else{cost[j]=p*fval(c/2.5f,2);}
 }
}
extern "C" __global__ void risk75(
 const int *ptr,const int *idx,const float *kernel,const float *cost,const float *mass,
 const float *a,float *grad,float *info,int n,float weight,int deriv) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float p=mass[i];info[2*i]=0.f;info[2*i+1]=0.f;if(p<=0.f)return;
 int b=ptr[i],end=ptr[i+1];float t=1.f,s=0.f;
 for(int j=b;j<end;j++){
   float v=kernel[j]*a[idx[j]];if(v<1.f/255.f)continue;
   float u=t*(1.f-v);if(u<.0001f){end=j;break;}s+=t*v*cost[j];t=u;
 }
 info[2*i]=(s+t*p)*weight;info[2*i+1]=1.f-t;if(!deriv)return;
 float prefix=0.f,vis=1.f;
 for(int j=b;j<end;j++){
   int id=idx[j];float g=kernel[j],v=g*a[id];if(v<1.f/255.f)continue;
   float f=cost[j];prefix+=vis*v*f;
   float gx=vis*f-(s-prefix)/(1.f-v)-p*t/(1.f-v);
   atomicAdd(grad+id,gx*g*weight);vis*=1.f-v;
 }
}
"""
def risk(e,q,mode,a,g,weight,deriv):
    n=q['n'];info=a.new_empty((n,2));assert mode==2
    e('risk75',n,q['ptr'],q['ids'],q['factor'],q['cost'],q['mass'],a,g,info,n,float(weight),int(deriv))
    return info
def micro(e):
    gen=torch.Generator(device='cuda').manual_seed(7502);r=lambda:torch.rand((128,9),device='cuda',generator=gen)
    f=.1+.5*r();a=.1+.6*r();p=r()[:,0].contiguous();p[:8]=0.;p[8:32]=1.
    c=r()*p[:,None];ids=torch.arange(a.numel(),dtype=torch.int32,device='cuda')
    q=dict(n=128,ids=ids,ptr=torch.arange(129,device='cuda',dtype=torch.int32)*9,cost=c,mass=p,factor=f)
    g=torch.zeros_like(a);res=risk(e,q,2,a,g,4.,True)
    with torch.enable_grad():
        coeff=a.double().requires_grad_(True);v=coeff*f.double();after=(1.-v).cumprod(1)
        before=torch.cat((torch.ones_like(v[:,:1]),after[:,:-1]),1)
        loss=4.*((before*v*c.double()).sum(1)+p*after[:,-1]);dx=torch.autograd.grad(loss.sum(),coeff)[0]
        err=float((dx-g).abs().max());dv=float((loss-res[:,0]).abs().max())
    assert max(err,dv)<1.e-5,(err,dv);print('GRAD',err,dv,flush=True)

from experiments import r33_adapt as AF
TAGS=['ProjectAll','MeanJoint','SwapJoint']
cache={};original=B.field
def model(n,trip,w,src,u,pre,b):
    cache.clear()
    base=J/f'results/R54C/scan{n}'
    proof=read(base/'sealed.json',read(base.parent/'dev-sealed.json',FINE)[str(n)])
    data=load(R.match(base/'Fine-state.npz',proof['tables']['Fine-state.npz']))
    R.match(base/'Fine/verified.json',proof['cells']['Fine']);old=R.verify(base/'Fine')
    assert B.sig(data)==old['request']['data']
    s=T(data['z']);y=T(data['target']);m=T(data['mask']).bool()
    v=J/f'results/R65A/scan{n}';a=load(v/'block.npz');assert B.sig(a)==R.verify(v)['hashes']
    hit=T(a['valid']).bool();op=operators(w,u,hit);obs=T(a['obs']);z=T(u['z'])
    x=op(hit*obs)[0];assert torch.equal(s,z+.001*x)
    tick=A.N.sync();p=op(hit.float(),256)[0].clamp(0.,1.)
    mean=z*1000.+(x/p.clamp_min(1.e-6)).clamp(-12.,12.)
    print('KNOTS',n,A.N.sync()-tick,flush=True)
    dt=A.N.sync()-tick
    cache.update(zmm=s*1000.,n=n,positions=old['positions'],expected=B.sig(data),mass=p,origin=z*1000.,mean=mean,ori=torch.where(m,y,0.))
    return {t:(data,dict(method=t,support=float(p[~m].mean()),curve_s=dt)) for t in TAGS},dict(original=proof['cells']['Fine'],mass=k.rawsha(k.arr(p)),mean=k.rawsha(k.arr(mean)))
def custom(label,d):
    @contextmanager
    def scope():
        ref=F.reference_cam;mix=F.mix_mats
        proof={}
        devices=[]
        def mapfreq(w,g,f0,bank):
            mix(w,g,f0,bank)
            values=[];terms=[];z=cache['zmm']
            for q in bank:
                if q['s']!=1:continue
                i=q['view'];assert i==len(terms) and q['n']==z[i].numel()
                t=z.new_empty(q['n'])
                devices[0]('layer127',q['n'],q['ptr'],q['factor'],q['depth'],z[i].contiguous(),t,q['n'],1)
                assert torch.isfinite(t).all() and float(t.min())>=-1.e-5 and float(t.max())<=1.00001
                t=t.clamp(0.,1.)
                terms.append(t)
            a0=.24+.62*torch.cat(terms)
            grad=torch.zeros_like(a0);diag=torch.zeros_like(a0)
            def residual(test,get):
                values0=[]
                for q in bank:
                    if q['s']!=1:continue
                    info=a0.new_empty((q['n'],3))
                    devices[0]('balance127',q['n'],q['ptr'],q['ids'],q['factor'],a0,test,grad,diag,info,q['n'],get)
                    values0.append(info)
                v=torch.cat(values0).double().square().mean(0)
                assert torch.isfinite(v).all()
                return v.tolist()
            e0,_,chk=residual(a0,1)
            assert e0>0. and abs(e0-chk)<1.e-7
            x=(a0-grad/diag.clamp_min(1.e-8)).clamp(.24,.86)
            for step in range(12):
                eta=.5**step
                trial=torch.lerp(a0,x,eta)
                r0,linear,exact=residual(trial,0)
                qbound=e0+(2.*grad*(trial-a0)+diag*(trial-a0).square()).double().sum().item()/len(a0)
                assert abs(r0-e0)<1.e-7 and linear<=qbound+2.e-6 and qbound<=e0+2.e-6
                if exact<e0:break
            assert exact<e0
            proof.update(initial=e0,linear=linear,bound=qbound,post=exact,eta=eta)
            print('OPT127',cache['n'],label,e0,linear,qbound,exact,eta,flush=True)
            fixed=((trial-.24)/.62).clamp(0.,1.)
            terms=[]
            for i,t in enumerate(fixed.chunk(3)):
                mu=t.double().mean()
                if label=='MeanJoint':t=torch.full_like(t,float(mu))
                if label=='SwapJoint':
                    gen=torch.Generator(device='cuda').manual_seed(127002+100*cache['n']+i)
                    t=t[torch.randperm(len(t),device=t.device,generator=gen)]
                assert abs(float(t.double().mean()-mu))<1.e-6
                terms.append(t)
                values.append([i,float(mu),float(t.std()),float((t<1.e-5).float().mean()),float((t>.99999).float().mean())])
            prior=torch.stack(terms)
            f0.mul_((1.125/(.125+prior.flatten())).sqrt())
            for q in bank:
                i=q['view']
                q['mix']=AF.blend(q['cam'],g[0],f0)
                actual=q['mix'].chunk(3)[i]
                target=prior[i] if q['s']==1 else (1. if q['s']==3 else 0.)
                assert (actual-target).abs().max()<.0001
            proof.update(mix=values,fingerprint=k.rawsha(k.arr(f0)),prior=k.rawsha(k.arr(prior)))
        def fit(scan,e,bank,x0,arm,trace):
            assert arm=='Risk4' and scan==0 and len(bank)==9
            p=cache['mass'];ori=cache['ori'];anchor=cache['mean']
            actual=torch.zeros_like(p);nominal=torch.where(ori>0.,0.,p)
            for q in bank:
                i=q['view'];flat=lambda a:O.coords(504,672,q['s'])[2](a[i]).flatten().contiguous()
                yy=flat(ori)
                allow=q['s']==1
                pool=flat(p) if allow else torch.zeros_like(yy)
                mass=torch.where(yy>0.,1.,pool);ref0=flat(anchor)
                tgt=actual[i,1::3,1::3] if q['s']==-3 else actual[i]
                tgt.add_(torch.where(yy>0.,0.,pool).reshape_as(tgt))
                assert torch.equal(q['goal'],yy)
                cost=torch.empty_like(q['depth'])
                e('prepare75',q['n'],q['ptr'],q['depth'],yy,mass,ref0,yy,cost,q['n'],1)
                q.update(cost=cost,mass=mass)
            assert torch.allclose(actual,nominal,atol=1.e-6)
            with patch.object(W,'direct34',risk):a,info=W.fit_w(scan,e,bank,x0,arm,trace)
            R.put(d/'optics127.json',dict(label=label,loss=info,hash=k.rawsha(k.arr(a)),program=P,
                frequency=proof,propagated=float(actual.sum()),mass=k.rawsha(k.arr(actual))))
            print('FREQUENCY127',cache['n'],label,proof['mix'][:3],float(actual.sum()),info['chosen_op'],flush=True)
            return a,info
        creation=k.Device
        def dev(d,program,names):
            assert program==k.PROGRAM_W
            e=creation(d,program+MIX,tuple(names)+('prepare75','risk75','layer127','balance127'))
            micro(e);devices.append(e);return e
        with patch.object(F,'fit_w',fit),patch.object(k,'Device',dev),patch.object(F,'mix_mats',mapfreq):yield
    return scope
def field(trip,w,data,d,r):
    assert r['scan']==cache['n'] and B.sig(data)==cache['expected']
    out=original(trip,w,data,d,r,custom(r['tag'],d))
    assert out['positions']==cache['positions'] and read(d/'optics127.json')['label']==r['tag']
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    with patch.object(B,'field',field):
        build('R127A',P,TAGS,model,'Solve projected log transmittance jointly on three charts. Match camera mean and histogram.','127limitA',1920000000)
