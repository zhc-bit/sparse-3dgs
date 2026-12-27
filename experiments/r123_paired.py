"""123A. Treat coincident working and supersample rays as two attempts at one measured target."""
import math
from math import cos,pi
from experiments.r34_risk import operator,direct34,LOSSES
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R123A'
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

from r58_exchange import G,extra
from itertools import permutations
H=A.H
def matches(w,trip,d):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.;z=T(w['center'])+.001*d
    m=k.measure39(0,w,K,im,z)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    obs=extra(G.stack_33(w,small),dict(d=m['cycle'],valid=m['cycle_valid']))
    state=dict(z=k.arr(z),delta=k.arr(d))
    a,y,b,counts=k.refine39(0,w,state,obs,[])
    return z,obs,a,y,b
KERNEL+=r"""
extern "C" __global__ void paired123(
 const int *ptr,const int *idx,const float *kernel,const float *z,const float *target,
 const float *a,float *grad,float *info,int n,int mode,const float *weights,int deriv){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float weight=weights[i];float y=target[i];info[2*i]=0.f;info[2*i+1]=0.f;if(y<=0.f)return;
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
def coupled(n,e,bank,x0,arm,history,policy):
    bound=arm=='Bound'
    mode=None if bound else LOSSES.index(arm[:-1])
    weight=8. if bound else float(arm[-1])
    def energy(x,grad):
        g=x-x0
        value=.5*g.square().sum()
        slots={(q['view'],q['s']):q for q in bank}
        special={}
        for i in range(3):
            left=slots[i,1];right=slots[i,3]
            assert torch.equal(left['goal'],right['goal'])
            def cost(q):
                t=q['mix'];a=torch.lerp(x[0],x[1],t).clamp(0.,.86)
                return direct34(e,q,mode,a,a,1.,False)[:,0].contiguous()
            f=cost(left);h=cost(right)
            if policy=='Pair':b=f*h*2.;df,dh=2.*h,2.*f
            elif policy=='Separate':b=f*f+h*h;df,dh=2.*f,2.*h
            elif policy=='Average':b=.5*(f+h)**2;df,dh=f+h,f+h
            elif policy=='Both':b=2.*(f+h-f*h);df,dh=2.*(1.-h),2.*(1.-f)
            elif policy=='Shift':
                ids=(left['goal']>0.).nonzero().flatten()
                u=h.clone();v=f.clone();u[ids]=h[ids].roll(1);v[ids]=f[ids].roll(-1)
                b=f*u*2.;df,dh=2.*u,2.*v
            else:raise ValueError(policy)
            value+=weight*b.sum()
            special[i,1]=df*weight;special[i,3]=dh*weight
        for q in bank:
            t=q['mix'];a=torch.lerp(x[0],x[1],t).clamp(0.,.86)
            r=operator(e,q,'z',a,a,a,8. if bound else 0.,2.,2)
            value+=.5*r[:,3].sum()
            u=torch.zeros_like(a)
            if grad:operator(e,q,'z',a,u,a,8. if bound else 0.,2.,0)
            if q['s']>0:
                if grad:
                    cnt=q['n'];aux=a.new_empty((cnt,2))
                    e('paired123',cnt,q['ptr'],q['ids'],q['factor'],q['depth'],q['goal'],a,u,aux,cnt,mode,special[q['view'],q['s']],1)
            else:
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

NAMES=['Fine','Pair','Separate','Average','Both','Shift','Double']
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(1100000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:31752].sort().values
    save(root/'index.npz',id=k.arr(idx))

    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(src['solver']))
            valid=o['cycle_valid'];assert valid.dtype==torch.bool
            g=F.build(w,s);base=F.reference_cam(w,g)
            bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
            x0=torch.stack([g[0].new_full((len(g[0]),),v) for v in (.24,.86)])
            from experiments import r33_adapt as AF
            readings=[]
            for key in NAMES:
                tr=[]
                if key in ['Fine','Double']:
                    axes,st=F.fit_w(0,e,bank,x0,'Risk8' if key=='Double' else 'Risk4',tr)
                else:axes,st=coupled(0,e,bank,x0,'Risk4',tr,key)
                images=[]
                for q in bank:
                    if q['s']!=1:continue
                    assert q['view']==len(images)
                    x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
                    h0=x.new_empty(q['n']);ids=q['ptr'].new_empty(q['n'])
                    e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,ids,h0,q['n'])
                    images.append(h0.view(504,672))
                hit=torch.stack(images)
                if key=='Fine':assert float((hit!=T(src['hit'])).float().mean())<.005
                readings.append(hit.flatten()[idx])
                print('SOLVE123',n,tag,key,float(st["loss"]),st['chosen_op'],flush=True)
            result=k.arr(torch.stack(readings));assert result.shape==(7,31752)
            save(root/(tag+'.npz'),hit=result)
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(result),measured=int(valid.sum()),goals=int(m.sum())))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<12400000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/120limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+2480000000+85000000+95000000+95000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('123a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset','paired123'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
