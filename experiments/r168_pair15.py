"""168A. Locked full replay of Pile and camera matched MeanPile on all 15 known DTU scans. No evaluation imports."""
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
P=sha(Path(__file__).resolve())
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
extern "C" __global__ void aggregate132(const int *ptr,const float *g,float *ans,int n,float a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float tr=1.f;
 for(int j=ptr[i];j<ptr[i+1];j++)tr*=1.f-a*g[j];
 ans[i]=tr;
}
extern "C" __global__ void layer132(const int *ptr,const float *g,const float *dep,const float *z,float *ans,int n,int pile){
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
from itertools import permutations
from r58_exchange import G,extra
import os,time
TAGS=['Pile','MeanPile']
ROOT=J/'results/R168A'
SCANS=[24,37,40,106,55,63,65,69,83,97,105,110,114,118,122]
assert set(SCANS)==set(B.DEV+B.SIX+B.K.NEW)
cache={}
def prep(n,w,trip,u):
    cache.clear()
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    m=k.measure39(0,w,K,im,z)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    obs=extra(G.stack_33(w,small),dict(d=m['cycle'],valid=m['cycle_valid']))
    ok=obs['cycle_valid']
    s,y,mask,count=k.refine39(0,w,u,obs,[])
    op=operators(w,u,ok)
    x=op(ok*obs['cycle'])[0];assert torch.equal(z+.001*x,s)
    p=op(ok.float(),256)[0].clamp(0.,1.)
    mean=z*1000.+(x/p.clamp_min(1.e-6)).clamp(-12.,12.)
    assert torch.isfinite(mean).all() and torch.isfinite(p).all() and torch.isfinite(s).all()
    data=dict(z=k.arr(s),target=k.arr(y),mask=k.arr(mask))
    cache.update(zmm=s*1000.,n=n,mass=p,mean=mean,ori=torch.where(mask,y,0.))
    return data,dict(measured=int(ok.sum()),direct=int(mask.sum()),propagated=float(p[~mask].sum()),
        d=k.rawsha(k.arr(obs['cycle'])),valid=k.rawsha(k.arr(ok)),mass=k.rawsha(k.arr(p)),mean=k.rawsha(k.arr(mean)))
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
                devices[0]('layer132',q['n'],q['ptr'],q['factor'],q['depth'],z[i].contiguous(),t,q['n'],1)
                assert torch.isfinite(t).all() and float(t.min())>=-1.e-5 and float(t.max())<=1.00001
                t=t.clamp(0.,1.)
                mu=t.double().mean()
                assert label in TAGS
                if label=='MeanPile':t=torch.full_like(t,float(mu))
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
            R.put(d/'optics168.json',dict(label=label,loss=info,hash=k.rawsha(k.arr(a)),program=P,
                frequency=proof,propagated=float(actual.sum()),mass=k.rawsha(k.arr(actual))))
            print('FREQUENCY168',cache['n'],label,proof['mix'][:3],float(actual.sum()),info['chosen_op'],flush=True)
            return a,info
        creation=k.Device
        def dev(d,program,names):
            assert program==k.PROGRAM_W
            e=creation(d,program+MIX,tuple(names)+('prepare75','risk75','layer132','aggregate132'))
            micro(e);devices.append(e);return e
        with patch.object(F,'fit_w',fit),patch.object(k,'Device',dev),patch.object(F,'mix_mats',mapfreq):yield
    return scope
def size(p):
    return sum(x.stat().st_size for x in p.rglob('*') if x.is_file())
def permit(j):
    assert (J/'logs/166duA.rc').read_text().strip()=='0'
    base=int((J/'logs/166duA.log').read_text().split()[0])
    # Include the full upcoming front-end, prior in-flight small screens,
    # transient archive blocks and evaluation margin. No credit before a
    # COLD line, which is emitted only after reconstructing from disk twice.
    f=J/'logs/168PackA.log'
    for _ in range(450):
        cold=[line.split() for line in f.read_text().splitlines() if line.startswith('COLD ')]
        credit=int(cold[-1][2]) if cold else 0
        outstanding=4*205000000+760000000+560000000
        bound=base+outstanding+300000000*(j+1)-credit
        if bound<=1024000000000:
            print('BUDGET168',j,base,credit,bound,flush=True);return
        if (J/'logs/168PackA.rc').is_file():break
        time.sleep(2)
    raise RuntimeError(('capacity',j,bound))
def verify(n):
    d=ROOT/f'scan{n}';proof=read(d/'sealed.json')
    assert proof['request']['program']==P and proof['request']['scan']==n
    for tag in TAGS:
        a=d/tag;R.match(a/'verified.json',proof['cells'][tag]);v=R.verify(a)
        assert v['request']['tag']==tag and v['request']['data']==proof['input']
        assert v['positions']==proof['positions'] and v['field']['count']==1016064
    for tag in ['C','U70']:
        q=d/('move-'+tag);R.match(q/'verified.json',proof['moves'][tag]);R.verify(q)
    R.match(d/'shared.npz',proof['shared'])
    assert B.sig(load(d/'shared.npz'))==proof['input']
    assert size(d)<300000000
    return sha(d/'sealed.json')
def scene(n):
    j=SCANS.index(n);d=ROOT/f'scan{n}'
    if (d/'sealed.json').exists():return verify(n)
    permit(j)
    trip,w,h=B.inputs(n)
    group='dev' if j<4 else 'six' if j<10 else 'rest'
    lock=J/f'reports/inputs-{group}.json'
    assert read(lock)[str(n)]==h
    if group!='rest':assert sha(lock)==dict(dev='4e2e0b98dcdc4f384957f97467a241b3c0a7d57ca38bed0817ae2d6641263a3c',six='87f0d41f9218e74fb67c90a9b3ca1ab8420fba56fac68680a24e2f25aea72523')[group]
    req=dict(scan=n,program=P,front=h,input_list=sha(lock),control=A.VERSION,field=B.PROGRAM,seed=601,
        shape=[3,504,672],fraction=.70,fit=[180,48,24],widths=[7,5],fixed=TAGS)
    R.put(d/'request.json',req)
    k.reset39();k.precise()
    moves={}
    for key in ['C','U70']:
        dest=d/('move-'+key)
        with torch.enable_grad():u,proof=A.motion(n,w,key,dest,req)
        moves[key]=sha(dest/'verified.json')
        assert proof['output']==B.sig(u)
        gc.collect();torch.cuda.empty_cache()
    begin=A.N.sync()
    with torch.no_grad():data,details=prep(n,w,trip,u)
    t=A.N.sync()-begin
    common=d/'shared.npz'
    if not common.exists():save(common,**data)
    assert B.sig(load(common))==B.sig(data)
    print('INPUT168',n,t,details,flush=True)
    cells={};times={};values={}
    for key in TAGS:
        gc.collect();torch.cuda.empty_cache()
        dest=d/key
        proof=B.field(trip,w,data,dest,dict(req,tag=key,measure=sha(common)),custom(key,dest))
        cells[key]=sha(dest/'verified.json')
        times[key]=proof['time']
        optics=read(dest/'optics168.json')
        assert optics['label']==key and optics['program']==P
        values[key]=dict(positions=proof['positions'],target=proof['request']['data'],mass=optics['mass'],propagated=optics['propagated'],
             means=[row[1] for row in optics['frequency']['mix']])
        assert size(d)<300000000
    assert values[TAGS[0]]==values[TAGS[1]]
    R.put(d/'sealed.json',dict(request=req,moves=moves,positions=values['Pile']['positions'],shared=sha(common),
        input=B.sig(data),evidence=details,means=values['Pile']['means'],cells=cells,time=times))
    h=verify(n)
    print('PAIR168',n,h,size(d),flush=True)
    return h
def main(task):
    assert __debug__ and task in ('left','right','seal')
    A.init();k.precise();k.reset39()
    if task=='seal':
        lock={}
        for i,name in enumerate(('left','right')):
            part=read(ROOT/(name+'.json'))
            assert set(part)==set(map(str,SCANS[i::2]))
            for n in SCANS[i::2]:
                lock[str(n)]=verify(n)
                assert part[str(n)]==lock[str(n)]
        assert len(lock)==15
        R.put(ROOT/'all-sealed.json',lock)
        print('SEALED168',sha(ROOT/'all-sealed.json'),size(ROOT),flush=True)
    else:
        part={}
        for n in SCANS[int(task=='right')::2]:
            part[str(n)]=scene(n);gc.collect();torch.cuda.empty_cache()
        R.put(ROOT/(task+'.json'),part)
        print('HALF168',task,sha(ROOT/(task+'.json')),flush=True)
if __name__=='__main__':main(sys.argv[1])
