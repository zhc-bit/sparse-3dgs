"""101A. One measured correction shared by geometry and first-event risk in absolute coordinates."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R101A'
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

def one(n,e):
    trip,w,h=B.inputs(n);s,y,m,median=ref(n,'Fine');src,u,_,_=parent(n,w,h)
    root=J/f'results/R75A/scan{n}';pin=read(root.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(root/'verified.json',pin);proof=R.verify(root);assert proof['stats']['excess']<.005
    d=ROOT/f'scan{n}';req=dict(program=P,source=pin,n=n,front=h,fine=FINE)
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    v=J/f'results/R65A/scan{n}';a=load(v/'block.npz');assert B.sig(a)==R.verify(v)['hashes']
    hit=T(a['valid']).bool();op=operators(w,u,hit);obs=T(a['obs']);z=T(u['z'])
    x=op(hit*obs)[0];assert torch.equal(s,z+.001*x)
    tick=A.N.sync();p=op(hit.float(),256)[0].clamp(0.,1.)
    mean=z*1000.+(x/p.clamp_min(1.e-6)).clamp(-12.,12.)
    cert=(p>.5)&~m
    def priorA(which):
        b=J/f'results/R{which}A/scan{n}'
        check=read(b.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
        R.match(b/'verified.json',check);R.verify(b)
        return b
    delta=T(load(priorA(95)/'baseline.npz')['shift']);graph=T(load(priorA(98)/'Graph.npz')['z'])
    free=~m;weight=p*free;solve=operators(w,u,hit.float()+weight)
    idx=torch.randperm(s.numel(),generator=torch.Generator(device='cuda').manual_seed(1010000+n),device='cuda')[:127008].sort().values
    save(d/'index.npz',id=k.arr(idx))
    rows=[];ori=torch.where(m,y,0.)
    def evaluate(pos,anchors):
        g=F.build(w,pos);base=F.reference_cam(w,g)
        bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
        x0=torch.stack([g[0].new_full((len(g[0]),),p) for p in (.24,.86)])
        timing=A.N.sync()
        def fit(goal):
            for q in bank:
                sub=O.coords(504,672,q['s'])[2]
                val=sub(goal[q['view']]).flatten().contiguous()
                assert val.numel()==q['n'];q['goal']=val
                e('pick',q['n'],q['ptr'],q['factor'],q['depth'],val,q['picks']['z'],torch.empty_like(val),2.5,q['n'])
            tr=[];axes,stats=F.fit_w(0,e,bank,x0,'Risk4',tr);images=[]
            for q in bank:
                if q['s']!=1:continue
                assert q['view']==len(images)
                x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
                z=x.new_empty(q['n']);idx=q['ptr'].new_empty(q['n'])
                e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,idx,z,q['n'])
                images.append(z.view(504,672))
            return torch.stack(images),stats
    
        def optics(anchor,series=None):
            for q in bank:
                i=q['view'];flat=lambda a:O.coords(504,672,q['s'])[2](a[i]).flatten().contiguous()
                yy=flat(ori);mass=torch.where(yy>0.,1.,flat(p));ref0=flat(anchor)
                cost=torch.empty_like(q['depth'])
                knots=yy if series is None else (series[:,i,1::3,1::3].contiguous() if q['s']==-3 else series[:,i].contiguous())
                e('prepare75',q['n'],q['ptr'],q['depth'],yy,mass,ref0,knots,cost,q['n'],int(series is None))
                q.update(cost=cost,mass=mass)
            with patch.object(W,'direct34',risk):return fit(ori)
    
        return torch.stack([(fit(ori) if anchor is None else optics(anchor))[0].flatten()[idx] for anchor in anchors])
    for draw in range(17):
        gen=torch.Generator(device='cuda').manual_seed(10100000+n*100+draw)
        alt=delta.clone()
        for i in range(3):
            block=delta[i][free[i]];alt[i][free[i]]=block[torch.randperm(len(block),device='cuda',generator=gen)]
        step=solve(weight*(delta if draw==0 else alt))[0];pos=s+.001*step
        if draw==0:
            assert torch.equal(pos,graph)
            data={'Origin':(s,[None,mean,mean+delta]),'Solved':(pos,[None,mean,mean+delta,mean+step,mean+delta+step]),
                'Direct':(s+.001*weight*delta,[mean+delta])}
        else:
            data={'Null':(pos,[mean+alt,mean+delta]),'Cross':(graph,[mean+alt])}
        for label,(where,anchors) in data.items():
            tick=A.N.sync();result=evaluate(where,anchors)
            save(d/f'{label}{draw}.npz',z=k.arr(result))
            rows.append(dict(scan=n,tag=label,draw=draw,seconds=A.N.sync()-tick,hash=k.rawsha(k.arr(result))))
            print('RISK',n,draw,label,len(anchors),rows[-1]['seconds'],flush=True)
    assert sum(p.stat().st_size for p in d.glob('*'))<35000000
    R.table(d/'detail.csv',rows);R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/98duB.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+250000000+170000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('101a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL+MIX,('collect','pick','lines','solve','direct34','onset','prepare75','risk75'))
    k.verify34(e);micro(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
