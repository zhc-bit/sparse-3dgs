"""80A. Conditional first-hit risk on measured propagation only. Strictly fixed S and T."""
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
P=sha(Path(__file__).resolve());ROOT=J/'results/R80A'
WIDE='bc6fb52d02887144f2684f48240fa66f56213f0b95a737f63a4f5b254129dddd'
KERNEL=r"""
extern "C" __global__ void onset(const int *ptr,const int *ids,const float *g,const float *dep,
 const float *a,int *which,float *z,int n) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float t=1.f;which[i]=-1;z[i]=0;
 for(int j=ptr[i];j<ptr[i+1];++j){
   float v=a[ids[j]]*g[j];if(v<1.f/255.f)continue;
   t*=1.f-v;
   if(t<=.5f){which[i]=j;z[i]=dep[j];break;}
 }
}
"""

def ref(n,label):
    r,l=('R54C',FINE) if label=='Fine' else ('R66B',WIDE)
    d=J/f'results/{r}/scan{n}';v=read(d/'sealed.json',read(d.parent/'dev-sealed.json',l)[str(n)])
    R.match(d/label/'verified.json',v['cells'][label]);proof=R.verify(d/label)
    a=load(R.match(d/(label+'-state.npz'),v['tables'][label+'-state.npz']))
    assert B.sig(a)==proof['request']['data']
    return T(a['z']),T(a['target']),T(a['mask']).bool(),T(load(d/label/'median.npz')['z'])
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
 const float *a,float *grad,float *info,int n,float weight,int deriv,const float *goal,int arm) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float p=mass[i];info[2*i]=0.f;info[2*i+1]=0.f;if(p<=0.f)return;
 int b=ptr[i],end=ptr[i+1];float t=1.f,s=0.f;
 for(int j=b;j<end;j++){
   float v=kernel[j]*a[idx[j]];if(v<1.f/255.f)continue;
   float u=t*(1.f-v);if(u<.0001f){end=j;break;}s+=t*v*cost[j];t=u;
 }
 int method=(goal[i]>0.f)?0:arm;
 float h=1.f-t;
 float normal=1.f,tail=p;
 if(method==1){
   if(h<=0.0001f)return;
   normal=1.f/h;tail=s*normal;
 }else if(method==2){tail=0.f;}
 info[2*i]=(method==1?tail:s+t*tail)*weight;info[2*i+1]=h;if(!deriv)return;
 float prefix=0.f,vis=1.f;
 for(int j=b;j<end;j++){
   int id=idx[j];float g=kernel[j],v=g*a[id];if(v<1.f/255.f)continue;
   float f=cost[j];prefix+=vis*v*f;
   float gx=vis*f-(s-prefix)/(1.f-v)-tail*t/(1.f-v);
   atomicAdd(grad+id,gx*g*weight*normal);vis*=1.f-v;
 }
}
"""
def risk(e,q,mode,a,g,weight,deriv):
    n=q['n'];info=a.new_empty((n,2));assert mode==2
    e('risk75',n,q['ptr'],q['ids'],q['factor'],q['cost'],q['mass'],a,g,info,n,float(weight),int(deriv),q['goal'],int(q['arm80']))
    return info
def micro(e,method):
    gen=torch.Generator(device='cuda').manual_seed(7502);r=lambda:torch.rand((128,9),device='cuda',generator=gen)
    f=.1+.5*r();a=.1+.6*r();p=r()[:,0].contiguous();p[:8]=0.;p[8:32]=1.
    c=r()*p[:,None];ids=torch.arange(a.numel(),dtype=torch.int32,device='cuda')
    q=dict(n=128,ids=ids,ptr=torch.arange(129,device='cuda',dtype=torch.int32)*9,cost=c,mass=p,factor=f,goal=(torch.arange(128,device='cuda')%2).float(),arm80=method)
    g=torch.zeros_like(a);res=risk(e,q,2,a,g,4.,True)
    with torch.enable_grad():
        coeff=a.double().requires_grad_(True);v=coeff*f.double();after=(1.-v).cumprod(1)
        before=torch.cat((torch.ones_like(v[:,:1]),after[:,:-1]),1)
        s=(before*v*c.double()).sum(1);t=after[:,-1]
        loss=4.*torch.where(q['goal']>0.,s+p*t,s/(1.-t) if method==1 else s if method==2 else s+p*t);dx=torch.autograd.grad(loss.sum(),coeff)[0]
        err=float((dx-g).abs().max());dv=float((loss-res[:,0]).abs().max())
    assert max(err,dv)<1.e-5,(err,dv);print('GRAD',err,dv,flush=True)

TAGS=['Conditional','ZeroMiss','Cover']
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
    cache.update(n=n,positions=old['positions'],expected=B.sig(data),mass=p,origin=z*1000.,mean=mean,ori=torch.where(m,y,0.))
    return {t:(data,dict(method=t,support=float(p[~m].mean()),curve_s=dt)) for t in TAGS},dict(original=proof['cells']['Fine'],mass=k.rawsha(k.arr(p)),mean=k.rawsha(k.arr(mean)))
def custom(label,d):
    @contextmanager
    def scope():
        def fit(scan,e,bank,x0,arm,trace):
            assert arm=='Risk4' and scan==0 and len(bank)==9
            p=cache['mass'];ori=cache['ori']
            anchor=cache['origin'] if label=='Distribution' else cache['mean']
            for q in bank:
                i=q['view'];flat=lambda a:O.coords(504,672,q['s'])[2](a[i]).flatten().contiguous()
                yy=flat(ori);mass=torch.where(yy>0.,1.,flat(p));ref0=flat(anchor)
                assert torch.equal(q['goal'],yy)
                curve=yy
                cost=torch.empty_like(q['depth'])
                e('prepare75',q['n'],q['ptr'],q['depth'],yy,mass,ref0,curve,cost,q['n'],int(label!='Distribution'))
                if label=='Cover':
                    groups=torch.repeat_interleave((yy>0.),q['ptr'].diff().long(),output_size=cost.numel())
                    cost.masked_fill_(~groups,0.)
                q.update(cost=cost,mass=mass,arm80={'Conditional':1,'ZeroMiss':2,'Cover':0}[label])
            with patch.object(W,'direct34',risk):a,info=W.fit_w(scan,e,bank,x0,arm,trace)
            R.put(d/'optics80.json',dict(label=label,loss=info,hash=k.rawsha(k.arr(a)),program=P))
            return a,info
        creation=k.Device
        def dev(d,program,names):
            assert program==k.PROGRAM_W
            e=creation(d,program+MIX,tuple(names)+('prepare75','risk75'))
            for case in range(3):micro(e,case)
            return e
        with patch.object(F,'fit_w',fit),patch.object(k,'Device',dev):yield
    return scope
def field(trip,w,data,d,r):
    assert r['scan']==cache['n'] and B.sig(data)==cache['expected']
    out=original(trip,w,data,d,r,custom(r['tag'],d))
    assert out['positions']==cache['positions'] and read(d/'optics80.json')['label']==r['tag']
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    with patch.object(B,'field',field):
        build('R80A',P,TAGS,model,'On missing T only, condition on a hit, remove miss cost, or retain only coverage.','80limitA',1940000000)
