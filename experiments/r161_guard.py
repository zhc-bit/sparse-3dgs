"""161. Constrain weighted real-anchor residuals within the shared chart controls by convexity."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R161A'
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
NAMES=['Pile','Guard','Node','Post','Mean','Shift','Zero']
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


import math
from math import pi,cos
def separated(n,e,bank,x0,arm,history,reg):
    LOSSES=W.LOSSES;operator=W.operator;direct34=risk
    bound=arm=='Bound'
    mode=None if bound else LOSSES.index(arm[:-1])
    weight=8. if bound else float(arm[-1])
    def energy(x,grad):
        d=x-x0
        if reg is None:g=d;value=.5*g.square().sum()
        else:
            g=matrix(reg,d);value=.5*(d*g).sum()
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


F23=H.F23
def train(order,m,ctx,start,end,horizon,tag,offset=None,origin=None):
    state,pars,geo,paint,opt=ctx
    rows=[];trace=[]
    def actual():
        d,c,r=state()
        if offset is not None:d=(d+offset).clamp(*m.bound)
        return d,c,r
    with torch.no_grad():
        d,col,_=actual();rows.extend(m.test(start,tag,d if origin is None else d-origin,col))
    for i in range(start,end):
        j=order[i%3];opt.zero_grad(set_to_none=True)
        rate=.045*(.1+.9*(1+math.cos(math.pi*i/horizon))*.5)
        for p in opt.param_groups:p['lr']=rate
        delta,col,pen=actual();d=delta if origin is None else delta-origin
        out=F23.render(m.camera[j],*m.bundle(d,col,j,False));ok=m.visible[False,j]
        loss=F23.loss_image(out['rgb'],m.rgb[j],ok)
        lost=((m.reference[False,j]-out['alpha']).relu()*ok).sum()/ok.sum()
        total=loss+pen+.05*lost
        total.backward()
        g=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        if i==0:assert float(g)>0
        opt.step()
        if i<start+3 or (i+1)%15==0 or i+1==end:
            trace.append(dict(step=i+1,view=j,lr=rate,photo=float(loss),penalty=float(pen),alpha_loss=float(lost),
                grad=float(g),move=float(delta.abs().mean()),sat=float((geo.detach().tanh().abs()>.98).float().mean())))
        if (i+1)%45==0 or i+1==end:
            with torch.no_grad():
                d,col,_=actual()
                rows.extend(m.test(i+1,tag,d if origin is None else d-origin,col))
    with torch.no_grad():
        d,col,_=actual()
        assert torch.isfinite(col).all() and torch.isfinite(d).all() and float(d.abs().max())<=24.0001
        return d.detach().clone(),rows,trace
import torch.nn.functional as fn
def constrain(model):
    lo,hi=model.bound;M=model.modes*.5;Y=model.goal
    keep=model.gate.bool()&(Y>=lo)&(Y<=hi)
    assert torch.isfinite(Y[keep]).all() and keep.any()
    y=torch.where(keep,Y,0.).double()
    def basis(n,m):
        return fn.interpolate(torch.eye(n,dtype=torch.float64,device=y.device)[None],size=m,mode='linear',align_corners=False)[0].T
    h,w=basis(16,504),basis(21,672)
    def adj(v):return h.T@v@w
    q=M.double()*keep[:,None]
    Q=adj(q[:,:,None]*q[:,None,:])
    B=adj(q*y[:,None])
    assert torch.isfinite(Q).all() and torch.isfinite(B).all()
    assert torch.allclose(Q,Q.transpose(1,2))
    init=(y*y).sum((1,2))
    def project(v,mode):
        if mode=='Node':return v
        A,b=(Q,B) if mode=='Guard' else (Q.roll((8,10),(-2,-1)),B.roll((8,10),(-2,-1)))
        x=v.double()
        den=(x*((A*x[:,None]).sum(2))).sum(1)
        num=2.*(x*b).sum(1)
        a=torch.where(den>0.,(num/den.clamp_min(1.e-24)).clamp(0.,1.),torch.ones_like(den))
        return v*a[:,None].float()
    def field(v):
        raw=(M*fn.interpolate(v,size=model.size,mode='bilinear',align_corners=False)).sum(1)
        return raw,raw.clamp(lo,hi)
    def verify(name,d):
        loss=(keep*(y-d.double()).square()).sum((1,2))
        assert torch.isfinite(loss).all()
        if name in ('Guard','Post'):
            assert (loss<=init+1.e-5*init.clamp_min(1.)).all(),(loss,init)
            shrink=(keep*(y-.7*d.double()).square()).sum((1,2))
            assert (shrink<=init+1.e-5*init.clamp_min(1.)).all()
        return float(loss.sum())
    return project,field,verify,int(keep.sum()),float(init.sum())

def refit(n,model,cons,order,d,root):
    project,field,verify,count,start=cons
    label=''.join(map(str,order))
    def optimize(mode):
        with torch.enable_grad():
            st,pars,geo,paint,opt=H.controller(model)
            def forward():
                raw,actual=field(project(geo.tanh(),mode))
                c=.12*fn.interpolate(paint,size=model.size,mode='bilinear',align_corners=False).tanh().permute(0,2,3,1)
                col=(model.rgb+c).clamp(0.,1.)
                pen=.00012*raw.abs().mean()+.00025*H.F22.reg(geo)+.02*c.abs().mean()+.00025*H.F22.reg(paint)
                return actual,col,pen
            ctx=(forward,pars,geo,paint,opt)
            val,rows,trace=train(order,model,ctx,0,180,180,mode)
        assert len(rows)==30 and len(trace)==15
        R.table(root/('loss'+label+mode+'.csv'),trace);R.table(root/('fit'+label+mode+'.csv'),rows)
        return val,geo.detach().tanh()
    guard,_=optimize('Guard')
    node,v=optimize('Node')
    post=field(project(v,'Guard'))[1]
    shift,_=optimize('Shift')
    mass=lambda x:x.double().abs().sum((1,2),keepdim=True)
    l,r=model.bound
    low=torch.zeros_like(mass(d));high=low+1.
    for _ in range(24):
        if (mass((d*high.float()).clamp(l,r))>=mass(guard)).all():break
        high=high*2.
    for _ in range(48):
        mid=.5*(low+high)
        z=mass((d*mid.float()).clamp(l,r))<mass(guard)
        low,high=torch.where(z,mid,low),torch.where(z,high,mid)
    mean=(d*high.float()).clamp(l,r)
    assert torch.allclose(mass(mean),mass(guard),rtol=1.e-5,atol=.01)
    values=[d,guard,node,post,mean,shift,torch.zeros_like(d)]
    for name,val in zip(NAMES,values):
        assert (val>=l).all() and (val<=r).all()
        print('GUARD161',n,label,name,count,start,verify(name,val),float(val.abs().mean()),flush=True)
    return values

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

    model=H.model(w);cons=constrain(model)
    for perm in permutations(range(3)):
        first=T(load(path/('C'+''.join(map(str,perm))+'.npz'))['step'])
        values=refit(n,model,cons,perm,first,root)
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            readings=[];fullgrid=[]
            options=[.7*v for v in values] if letter=='U' else values
            assert torch.equal(options[0],d)
            for key,motion in zip(NAMES,options):
                z,o,s,y,m=matches(w,trip,motion)
                if key=='Pile':assert torch.equal(s,T(src['solver']))
                valid=o['cycle_valid'];assert valid.dtype==torch.bool
                op=operators(w,dict(z=k.arr(z)),valid)
                x=op(valid*o['cycle'])[0];assert torch.equal(z+.001*x,s)
                pp=op(valid.float(),256)[0].clamp(0.,1.)
                mean=z*1000.+(x/pp.clamp_min(1.e-6)).clamp(-12.,12.)
                gg=F.build(w,s);base=F.reference_cam(w,gg)
                g=gg
                bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
                row=base.new_zeros(base.shape);sums,cnt,home,hcnt=[torch.zeros_like(row) for _ in range(4)]
                for q in bank:
                    if q['s']!=1:continue
                    e('pool129',q['n'],q['ptr'],q['ids'],q['factor'],row,sums,cnt,home,hcnt,q['n'],q['view'])
                p=row.reshape(3,-1);depth=sums.reshape_as(p);tail=cnt.reshape_as(p)
                assert torch.isfinite(p).all() and (p+1.e-4>=tail).all() and (p-1.e-4<=depth).all()
                for q in bank:
                    i=q['view'];gather=lambda v:O.coords(504,672,q['s'])[2](v[i]).flatten().contiguous()
                    yy=q['goal'];pool=gather(pp) if q['s']==1 else torch.zeros_like(yy)
                    mass=torch.where(yy>0.,1.,pool);ref0=gather(mean)
                    cost=torch.empty_like(q['depth'])
                    e('prepare75',q['n'],q['ptr'],q['depth'],yy,mass,ref0,yy,cost,q['n'],1)
                    q.update(cost=cost,mass=mass)
                x0=torch.stack([g[0].new_full((len(g[0]),),v) for v in (.24,.86)])
                from experiments import r33_adapt as AF
                t=1.-p
                reg=None
                reference=base*(1.125/(.125+t.flatten())).sqrt()
                for q in bank:
                    i=q['view']
                    q['mix']=AF.blend(q['cam'],g[0],reference)
                    expected=t[i] if q['s']==1 else (1. if q['s']==3 else 0.)
                    assert (q['mix'].chunk(3)[i]-expected).abs().max()<.0001
                tr=[]
                axes,st=separated(0,e,bank,x0,'Risk4',tr,reg)
                images=[]
                for q in bank:
                    if q['s']!=1:continue
                    assert q['view']==len(images)
                    x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
                    h0=x.new_empty(q['n']);ids=q['ptr'].new_empty(q['n'])
                    e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,ids,h0,q['n'])
                    images.append(h0.view(504,672))
                hit=torch.stack(images)
                assert torch.isfinite(hit).all()
                readings.append(hit.flatten()[idx])
                print('SOLVE161',n,tag,key,float(t.mean()),st['chosen_op'],flush=True)
                if tag=='U012':fullgrid.append(hit)
                del bank,q,axes
            if fullgrid:
                field=k.arr(torch.stack(fullgrid))
                assert field.shape==(7,3,504,672) and np.isfinite(field).all()
                save(root/'full.npz',hit=field)
            result=k.arr(torch.stack(readings));assert result.shape==(7,31752)
            save(root/(tag+'.npz'),hit=result)
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(result),measured=int(valid.sum()),reach=float(p.mean()),depth=float(depth.mean()),tail=float(tail.mean())))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<43000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['all']
    path=J/'logs/157duA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+560000000+260000000*6+280000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('161a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL+MIX,('collect','pick','lines','solve','direct34','onset','pool129','prepare75','risk75'))
    k.verify34(e);micro(e)
    ns=list(A.DEV)
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
