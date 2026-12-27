"""135. First-hit compatibility with triangles witnessed by two neighboring direct observations."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R135A'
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
extern "C" __global__ void pool129(const int *ptr,const int *ids,const float *g,float *row,float *sum,float *cnt,
 float *home,float *local,int n,int view) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float l=.24f,h=.86f;
 for(int k=0;k<18;k++){
    float a=(l+h)*.5f,tr=1.f;
    for(int j=ptr[i];j<ptr[i+1];j++)tr*=1.f-a*g[j];
    if(tr>.14f)l=a;else h=a;
 }
 float u=fminf(1.f,fmaxf(0.f,(.86f-.5f*(l+h))/.62f));int k=i+n*view;row[k]=u;
 float mass=0.f;
 for(int j=ptr[i];j<ptr[i+1];j++)mass+=g[j];
 float v=-logf(.14f)/fmaxf(.00001f,mass);
 sum[k]=fminf(1.f,fmaxf(0.f,(.86f-(1.f-expf(-v)))/.62f));
 cnt[k]=fminf(1.f,fmaxf(0.f,(.86f-v)/.62f));
}
"""
NAMES=['Pile','Facet','Mass','Edges','Open','Reflect','Cover']
KERNEL+=r"""
extern "C" __global__ void facet135(const int *ptr,const float *dep,const float *goal,const float *s,const float *mean,
 const float *cost,const float *mass,float *out,float *total,int n,int mode){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int x=i%672,y=i/672,m=0;
 float a[12],b[12],L=6.f*512.f/504.f,z=s[i];
 for(int u=-1;u<=1;u+=2)for(int v=-1;v<=1;v+=2){
    if(x+u<0||x+u>=672||y+v<0||y+v>=504)continue;
    int ids[3]={i+u,i+672*v,i+u+672*v};
    for(int j=0;j<3;j++){
       float f=goal[ids[j]],g=goal[ids[(j+1)%3]];
       if(f<=0.f||g<=0.f||fabsf(f-g)>L)continue;
       float l=fminf(f,g),h=fmaxf(f,g);
       if(mode!=4&&(z<h-L||z>l+L))continue;
       a[m]=l;b[m]=h;m++;
    }
 }
 total[i]=mass[i]+m/12.f;
 for(int j=ptr[i];j<ptr[i+1];j++){
    float c=dep[j],ok=0.f;
    if(mode==5)c=2*z-c;
    if(mode==2)ok=m*fmaxf(0.f,1.f-fabsf(c-(goal[i]>0.f?goal[i]:mean[i]))/5.f);
    else if(mode==6)ok=m;
    else for(int l=0;l<m;l++){
       bool l1=fabsf(c-a[l])<=L,l2=fabsf(c-b[l])<=L;
       ok+=mode==3?.5f*((float)l1+(float)l2):(float)(l1&&l2);
    }
    out[j]=cost[j]+(m-ok)/12.f;
 }
}
"""
def face_stats(hit):
    a,b,c,d=[x.flatten() for x in [hit[:,:-1,:-1],hit[:,:-1,1:],hit[:,1:,:-1],hit[:,1:,1:]]]
    dist=lambda x,y:torch.where((x>0)&(y>0),(x-y).abs(),torch.inf)
    mask=dist(a,d)<=dist(b,c)
    out=[]
    for i,(x,y,z) in enumerate([(a,c,d),(a,d,b),(a,c,b),(b,c,d)]):
        out.append((mask if i<2 else ~mask)&(torch.minimum(torch.minimum(x,y),z)>0)&
            ((torch.maximum(torch.maximum(x,y),z)-torch.minimum(torch.minimum(x,y),z))<=6.*512/504))
    return torch.stack(out)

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

    top=idx[(idx%672<671)&((idx//672)%504<503)][::7]
    corners=top[:,None]+top.new_tensor([0,1,672,673])
    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(src['solver']))
            valid=o['cycle_valid'];assert valid.dtype==torch.bool
            g=F.build(w,s);base=F.reference_cam(w,g)
            bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
            row=base.new_zeros(base.shape);sums,cnt,home,hcnt=[torch.zeros_like(row) for _ in range(4)]
            for q in bank:
                if q['s']!=1:continue
                e('pool129',q['n'],q['ptr'],q['ids'],q['factor'],row,sums,cnt,home,hcnt,q['n'],q['view'])
            p=row.reshape(3,-1);depth=sums.reshape_as(p);tail=cnt.reshape_as(p)
            assert torch.isfinite(p).all() and (p+1.e-4>=tail).all() and (p-1.e-4<=depth).all()
            mu=p.double().mean(-1,keepdim=True)
            shuffled=torch.stack([q[torch.randperm(len(q),device=q.device,generator=rng)] for q in p])
            flat=mu.float().expand_as(p)
            for c in [flat,shuffled]:
                assert float((c.double().mean(-1,keepdim=True)-mu).abs().max())<1.e-6
            op=operators(w,dict(z=k.arr(z)),valid)
            x=op(valid*o['cycle'])[0];assert torch.equal(z+.001*x,s)
            pp=op(valid.float(),256)[0].clamp(0.,1.)
            mean=z*1000.+(x/pp.clamp_min(1.e-6)).clamp(-12.,12.)
            for q in bank:
                i=q['view'];gather=lambda v:O.coords(504,672,q['s'])[2](v[i]).flatten().contiguous()
                yy=q['goal'];pool=gather(pp) if q['s']==1 else torch.zeros_like(yy)
                mass=torch.where(yy>0.,1.,pool);ref0=gather(mean)
                cost=torch.empty_like(q['depth'])
                e('prepare75',q['n'],q['ptr'],q['depth'],yy,mass,ref0,yy,cost,q['n'],1)
                q.update(cost=cost,mass=mass,basecost=cost,basemass=mass,mu=ref0)
            x0=torch.stack([g[0].new_full((len(g[0]),),v) for v in (.24,.86)])
            from experiments import r33_adapt as AF
            readings=[]
            count=[];examples=[];zf=s*1000.
            for mode,key in enumerate(NAMES):
                t=1.-p;reference=base*(1.125/(.125+t.flatten())).sqrt()
                for q in bank:
                    i=q['view']
                    if q['s']==1 and mode:
                        c0=q['basecost'];p0=q['basemass']
                        c1=torch.empty_like(c0);p1=torch.empty_like(p0)
                        e('facet135',q['n'],q['ptr'],q['depth'],q['goal'],zf[i].contiguous(),q['mu'],c0,p0,c1,p1,q['n'],mode)
                        assert (p1>=p0).all() and p1.max()<=2.00001
                        q.update(cost=c1,mass=p1)
                    q['mix']=AF.blend(q['cam'],g[0],reference)
                    target=t[i] if q['s']==1 else (1. if q['s']==3 else 0.)
                    assert (q['mix'].chunk(3)[i]-target).abs().max()<.0001
                tr=[]
                with patch.object(W,'direct34',risk):axes,st=F.fit_w(0,e,bank,x0,'Risk4',tr)
                images=[]
                for q in bank:
                    if q['s']!=1:continue
                    assert q['view']==len(images)
                    x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
                    h0=x.new_empty(q['n']);ids=q['ptr'].new_empty(q['n'])
                    e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,ids,h0,q['n'])
                    images.append(h0.view(504,672))
                hit=torch.stack(images)
                assert torch.isfinite(hit).all();count.append(int(face_stats(hit).sum()));examples.append(hit.flatten()[corners])
                readings.append(hit.flatten()[idx])
                print('SOLVE135',n,tag,key,float(t.mean()),st['chosen_op'],flush=True)
            result=k.arr(torch.stack(readings));assert result.shape==(7,31752)
            save(root/(tag+'.npz'),hit=result,faces=np.array(count),corners=k.arr(torch.stack(examples)))
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(result),measured=int(valid.sum()),reach=float(p.mean()),depth=float(depth.mean()),tail=float(tail.mean())))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<20100000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['all']
    path=J/'logs/132limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+1920000000+560000000+68000000+110000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('135a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL+MIX,('collect','pick','lines','solve','direct34','onset','pool129','facet135','prepare75','risk75'))
    k.verify34(e);micro(e)
    ns=list(A.DEV)
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
