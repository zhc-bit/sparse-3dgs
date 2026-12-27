"""89A. Native source footprint coverage. Only input calibrations and locked source geometry."""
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
P=sha(Path(__file__).resolve());ROOT=J/'results/R89A'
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
extern "C" __global__ void recover87(
 const int *ptr,const int *idx,const float *kernel,const float *before,const float *after,const float *top,
 float *acc,int *stats,int n,int verify){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int b=ptr[i],end=ptr[i+1];float t=1.f,u=1.f;
 for(int j=b;j<end;j++){
   float v=kernel[j]*before[idx[j]],q=kernel[j]*after[idx[j]];
   if(v>=1.f/255.f)t*=1.f-v;
   if(q>=1.f/255.f)u*=1.f-q;
 }
 if(t>.5f)return;
 atomicAdd(stats,1);
 if(u<=.5f)return;
 atomicAdd(stats+1,1);if(verify)return;
 float lo=0.f,hi=1.f;
 for(int loop=0;loop<14;loop++){
    float mid=.5f*(lo+hi),x=1.f;
    for(int j=b;j<end&&x>.5f;j++){
       int k=idx[j];float v=kernel[j]*fmaf(mid,top[k]-after[k],after[k]);
       if(v>=1.f/255.f)x*=1.f-v;
    }
    if(x>.5f)lo=mid;else hi=mid;
 }
 hi=fminf(1.f,hi+1.f/16384.f);
 for(int j=b;j<end;j++){
    int k=idx[j];
    if(top[k]>after[k]&&kernel[j]*top[k]>=1.f/255.f)atomicMax((int*)(acc+k),__float_as_int(hi));
 }
}

"""
from experiments.r33_adapt import blend
def field(n,src,t):
    root=J/f'results/{src}/scan{n}';q=read(root/'sealed.json',read(root.parent/'dev-sealed.json')[str(n)])
    h=q['cells'][t];d=root/t;R.match(d/'verified.json',h);info=R.verify(d)
    with np.load(d/'geometry.npz') as v:axes=T(v['axis']).T.contiguous()
    return axes,info['positions'],h
def one(n,e):
    trip,w,h=B.inputs(n);K0,E,img,_=trip
    old,sig,pin=field(n,'R54C','Fine');a,sig2,pin2=field(n,'R75C','PointMean');c,sig3,pin3=field(n,'R87A','RayKeep')
    assert sig==sig2==sig3
    d=ROOT/f'scan{n}';req=dict(front=h,code=P,pins=[pin,pin2,pin3])
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    z=ref(n,'Fine')[0];g=F.build(w,z);base=F.reference_cam(w,g)
    top=old.maximum(a)
    H,W0=np.asarray(img[0]).shape[:2];rows=[]
    weights=torch.zeros_like(a[0]);ks=k.arr(T(K0));t0=A.N.sync()
    for j in [-1]+list(range(64)):
        single=torch.zeros_like(weights)
        for i in range(3):
            kk=ks[i].copy()
            if j>=0:
                kk[0,2]-=(j%8-3.5)/8.;kk[1,2]-=(j//8-3.5)/8.
            q,diag=O.incidence(e,kk,E[i],H,W0,g,1)
            t=blend(k.calibration(kk,E[i],H,W0),g[0],base)
            alpha=lambda x:torch.lerp(x[0],x[1],t).clamp(0.,.86).contiguous()
            def loss(x,check):
                st=torch.zeros(2,dtype=torch.int32,device=a.device)
                e('recover87',H*W0,q['ptr'],q['ids'],q['g'],alpha(old),alpha(x),alpha(top),single,st,H*W0,check)
                return st.tolist()
            total,v=loss(a,0);_,other=loss(c,1)
            if j>=0:_,left=loss(native,1)
            else:left=v
            rows.append(dict(scan=n,block=j,camera=i,total=total,base=v,sparse=other,native=left,pixels=H*W0,events=len(q['ids'])))
            del q
        if j==-1:
            center=single.clone()
            native=torch.lerp(a,top,center[None]).maximum(a).minimum(top)
            native=torch.where((center>=1.)[None],top,native)
        weights=weights.maximum(single)
        if j%4==0:print('FOOTPRINT',n,j,rows[-1],A.N.sync()-t0,flush=True)
    save(d/'weights.npz',center=k.arr(center),union=k.arr(weights))
    R.table(d/'native.csv',rows);R.seal(d,req,B.allfiles(d),count=int((center>0).sum()),union=int((weights>0.).sum()))
    R.verify(d,req)
@torch.no_grad()
def start(part):
    assert __debug__ and part in ('even','odd')
    assert int((J/'logs/87duA.log').read_text().split()[0])+200000000+130000000+120000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    home=J/'cache'/('89a-'+P[:12]+part);home.mkdir(parents=True,exist_ok=True)
    e=k.Device(home,k.PROGRAM_W+MIX,('collect','pick','lines','solve','direct34','recover87'))
    ns=list(A.DEV)[int(part=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    p=ROOT/(part+'.json');R.put(p,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',part,sha(p))
if __name__=='__main__':start(sys.argv[1])
