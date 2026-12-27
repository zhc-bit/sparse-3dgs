"""115A. Calibrate extinction at the native sampling frequency of the real source camera."""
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
P=sha(Path(__file__).resolve());ROOT=J/'results/R115A'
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
TAGS=['SensorBand','SensorBare','SensorAll','BandSwap']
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
    raw=T(trip[0]);K=T(w['K'])
    factor=((raw[:,0,0]*raw[:,1,1])/(K[:,0,0]*K[:,1,1])).sqrt()
    assert (factor>1.).all() and torch.isfinite(factor).all()
    cache.update(factor=factor,n=n,positions=old['positions'],expected=B.sig(data),mass=p,origin=z*1000.,mean=mean,ori=torch.where(m,y,0.))
    return {t:(data,dict(method=t,support=float(p[~m].mean()),curve_s=dt)) for t in TAGS},dict(original=proof['cells']['Fine'],mass=k.rawsha(k.arr(p)),mean=k.rawsha(k.arr(mean)))
def custom(label,d):
    @contextmanager
    def scope():
        ref=F.reference_cam;mix=F.mix_mats
        proof={}
        def sensor(w,g):
            f=ref(w,g);r=(f.reshape(3,-1)*cache['factor'][:,None]).flatten().contiguous()
            proof.update(ratio=k.arr(cache['factor']).tolist(),fingerprint=k.rawsha(k.arr(r)))
            return r
        def mapfreq(w,g,f0,bank):
            mix(w,g,ref(w,g),bank)
            values=[]
            for q in bank:
                i=q['view'];old=q['mix'].chunk(3)[i].mean()
                q['mix']=AF.blend(q['cam'],g[0],f0)
                actual=q['mix'].chunk(3)[i]
                m=3. if q['s']==3 else (1./3. if q['s']==-3 else 1.)
                target=(1.125*(m/cache['factor'][i]).square()-.125).clamp(0.,1.)
                assert (actual-target).abs().max()<.0001
                values.append([i,int(q['s']),float(old),float(actual.mean())])
            proof['mix']=values
        def fit(scan,e,bank,x0,arm,trace):
            assert arm=='Risk4' and scan==0 and len(bank)==9
            p=cache['mass'];ori=cache['ori'];anchor=cache['mean']
            actual=torch.zeros_like(p);nominal=torch.where(ori>0.,0.,p)
            for q in bank:
                i=q['view'];flat=lambda a:O.coords(504,672,q['s'])[2](a[i]).flatten().contiguous()
                yy=flat(ori)
                allow=(label=='SensorAll' or label=='SensorBand' and q['s']==1 or label=='BandSwap' and q['s']==3)
                pool=flat(p) if allow else torch.zeros_like(yy)
                mass=torch.where(yy>0.,1.,pool);ref0=flat(anchor)
                tgt=actual[i,1::3,1::3] if q['s']==-3 else actual[i]
                tgt.add_(torch.where(yy>0.,0.,pool).reshape_as(tgt))
                assert torch.equal(q['goal'],yy)
                cost=torch.empty_like(q['depth'])
                e('prepare75',q['n'],q['ptr'],q['depth'],yy,mass,ref0,yy,cost,q['n'],1)
                q.update(cost=cost,mass=mass)
            if label=='SensorBare':nominal.zero_()
            if label=='SensorAll':
                nominal*=2.;nominal[:,1::3,1::3]*=1.5
            assert torch.allclose(actual,nominal,atol=1.e-6)
            with patch.object(W,'direct34',risk):a,info=W.fit_w(scan,e,bank,x0,arm,trace)
            R.put(d/'optics115.json',dict(label=label,loss=info,hash=k.rawsha(k.arr(a)),program=P,
                frequency=proof,propagated=float(actual.sum()),mass=k.rawsha(k.arr(actual))))
            print('FREQUENCY115',cache['n'],label,proof['ratio'],proof['mix'][:3],float(actual.sum()),info['chosen_op'],flush=True)
            return a,info
        creation=k.Device
        def dev(d,program,names):
            assert program==k.PROGRAM_W
            e=creation(d,program+MIX,tuple(names)+('prepare75','risk75'))
            micro(e);return e
        with patch.object(F,'fit_w',fit),patch.object(k,'Device',dev),patch.object(F,'reference_cam',sensor),patch.object(F,'mix_mats',mapfreq):yield
    return scope
def field(trip,w,data,d,r):
    assert r['scan']==cache['n'] and B.sig(data)==cache['expected']
    out=original(trip,w,data,d,r,custom(r['tag'],d))
    assert out['positions']==cache['positions'] and read(d/'optics115.json')['label']==r['tag']
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    with patch.object(B,'field',field):
        build('R115A',P,TAGS,model,'Physical source focal length per unit depth sets the frequency scale. Chart evidence applied at working scale or matched controls.','115limitA',2480000000)
