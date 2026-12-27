"""106A. Jointly fit one extinction field over the original and the updated geometric support."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R106A'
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
def grid95(n,w,K,im,z,i,j,steps,width):
    from experiments.r34_photo import uvgrid,sample,grid_33,position,cost
    h,b=z.shape[-2:];uv=uvgrid(h,b)
    A=sample(im[i],(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2])
    channels=T([.299,.587,.114])
    lum=A@channels;right=im[j]@channels
    fold=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([fold,1.-fold])
    P=grid_33(w,K,z,i,j);x=torch.linspace(-12,12,steps,device='cuda')
    rows=[];zero=steps//2
    for dt in x.split(6):
        co,t=position(P,z[i]+.001*dt[:,None,None])
        good=(co>=1).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(t>.15)
        B=sample(right,co)
        rows.append(cost(lum,B,good,fold,width))
    both=torch.cat(rows,dim=1)
    assert both.shape==(2,49,504,672) and torch.isfinite(both).all()
    return (1.-both.amax(0)).clamp(0.,1.)
def evidence(trip,w,z):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    raw=[]
    for i in range(3):
        vals=[grid95(0,w,K,im,z,i,j,49,7) for j in range(3) if j!=i]
        raw.append(torch.maximum(*vals))
    return torch.stack(raw,dim=1)
def join95(z,mean,raw):
    t=torch.linspace(-12.,12.,49,device=z.device)
    k=torch.linspace(-17.,17.,69,device=z.device)
    basis=(1.-.2*(k[:,None]-t).abs()).clamp_min(0.)
    tri=(1.-.2*(t[:,None,None,None]-(mean-1000.*z)[None]).abs()).clamp_min(0.)
    def normalize(x):
        s=x.sum(0)
        assert torch.isfinite(s).all() and (s>0.).all()
        return x/s[None]
    def update(im,prior):
        a=im*prior
        return normalize(torch.where(a.sum(0)[None]>1.e-6,a,tri))
    def mean95(v):
        return z*1000.+(t[:,None,None,None]*v).sum(0)
    def curve(v):
        c=(basis@v.reshape(49,-1)).reshape(69,*z.shape)
        assert c.min()>=0. and c.max()<=1.0001
        manual=(v[:,0,:10,:11].unsqueeze(0).double()*basis.double()[:,:,None,None]).sum(1)
        assert (c[:,0,:10,:11]-manual).abs().max()<2.e-5
        return c
    return normalize(tri),update,mean95,curve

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
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(1060000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:31752].sort().values
    save(root/'index.npz',id=k.arr(idx))
    def evaluate(pos):
        g=F.build(w,pos);base=F.reference_cam(w,g)
        bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
        x0=torch.stack([g[0].new_full((len(g[0]),),p) for p in (.24,.86)])
        timing=A.N.sync()
        def render(axes):
            images=[]
            for q in bank:
                if q['s']!=1:continue
                assert q['view']==len(images)
                x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
                z=x.new_empty(q['n']);idx=q['ptr'].new_empty(q['n'])
                e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,idx,z,q['n'])
                images.append(z.view(504,672))
            return torch.stack(images)
    
        return bank,render,x0
    def data106(field,anchor):
        bank,_,_=field
        for q in bank:
            i=q['view'];flat=lambda a:O.coords(504,672,q['s'])[2](a[i]).flatten().contiguous()
            yy=flat(ori);mass=torch.where(yy>0.,1.,flat(p));ref0=flat(anchor)
            cost=torch.empty_like(q['depth'])
            e('prepare75',q['n'],q['ptr'],q['depth'],yy,mass,ref0,yy,cost,q['n'],1)
            q.update(cost=cost,mass=mass,goal=yy)
            e('pick',q['n'],q['ptr'],q['factor'],q['depth'],yy,q['picks']['z'],torch.empty_like(yy),2.5,q['n'])
    def fit106(fields,label):
        wgt=1./len(fields);coverage=W.operator
        def avg(e,q,code,a,g,h,lab,cov,mode):
            return coverage(e,q,code,a,g,h,lab*wgt,cov*wgt,mode)
        def direct(e,q,mode,a,g,wt,deriv):
            return risk(e,q,mode,a,g,wt*wgt,deriv)
        bank=[q for f in fields for q in f[0]];tr=[]
        with patch.object(W,'direct34',direct),patch.object(W,'operator',avg):
            result,info=W.fit_w(0,e,bank,fields[0][2],'Risk4',tr)
        print('SHARED',n,tag,label,info['chosen_op'],flush=True)
        return result
    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(src['solver']))
            u=dict(z=k.arr(z),delta=k.arr(d));valid=o['cycle_valid']
            op=operators(w,u,valid);x=op(valid*o['cycle'])[0]
            assert torch.equal(s,z+.001*x) and not (valid&~m).any()
            p=op(valid.float(),256)[0].clamp(0.,1.)
            mean=z*1000.+(x/p.clamp_min(1.e-6)).clamp(-12.,12.)
            raw=evidence(trip,w,z);prior,update,getmean,_=join95(z,mean,raw)
            delta=getmean(update(raw,prior))-mean
            weight=p*(~m);step=operators(w,u,valid.float()+weight)(weight*delta)[0]
            pos=s+.001*step;ori=torch.where(m,y,0.)
            old=evaluate(s);new=evaluate(pos);half=evaluate(.5*(s+pos))
            fine=F.fit_w(0,e,old[0],old[2],'Risk4',[])[0]
            replay=old[1](fine);rate=float((replay!=T(src['hit'])).float().mean());assert rate<.005,rate
            pack=[replay.flatten()[idx]]
            for sp,anchor in [('Mean',mean),('Photo',mean+delta)]:
                for w0 in [old,new,half]:data106(w0,anchor)
                x=fit106([old],sp+'Old');y1=fit106([new],sp+'New')
                shared=fit106([old,new],sp+'Shared')
                mid=fit106([half],sp+'Half')
                twice=fit106([new,new],sp+'Twice')
                midpair=fit106([half,new],sp+'Local')
                for f,coef in [(old,x),(new,x),(new,y1),(new,.5*(x+y1)),(new,shared),(old,shared),(half,mid),(new,mid),(new,twice),(new,midpair)]:
                    pack.append(f[1](coef).flatten()[idx])
                del f,coef,w0
            arr=k.arr(torch.stack(pack));assert arr.shape==(21,31752)
            save(root/(tag+'.npz'),hit=arr)
            rows.append(dict(scan=n,tag=tag,repeat=rate,hash=k.rawsha(arr)))
            del old,new,half,x,y1,shared,mid,twice,midpair,raw,prior
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<37000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/102duCache.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+180000000+120000000+130000000+175000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('106a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL+MIX,('collect','pick','lines','solve','direct34','onset','prepare75','risk75'))
    k.verify34(e);micro(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
