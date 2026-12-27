"""R169 frozen leave-one-component-out predictors and independent downstream measurement."""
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
TAGS=['NoCal','NoProp','Wide','Full','Zero']
SRC=J/'results/R168A'
ROOT=J/'results/R169B'
SCANS=[24,37,40,106,55,63,65,69,83,97,105,110,114,118,122]
assert set(SCANS)==set(B.DEV+B.SIX+B.K.NEW)
cache={}
def prep(n,w,trip,u,tag):
    cache.clear()
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    m=k.measure39(0,w,K,im,z)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    obs=extra(G.stack_33(w,small),dict(d=m['cycle'],valid=m['cycle_valid']))
    if tag=='Wide':obs=dict(cycle=m['cycle'],cycle_valid=m['cycle_valid'])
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
            if label=='NoCal':
                proof.update(native=True,fingerprint=k.rawsha(k.arr(f0)));return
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
            if label=='NoProp':p=torch.zeros_like(p)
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
            R.put(d/'optics169.json',dict(label=label,loss=info,hash=k.rawsha(k.arr(a)),program=P,
                frequency=proof,propagated=float(actual.sum()),mass=k.rawsha(k.arr(actual))))
            print('FREQUENCY169',cache['n'],label,proof.get('mix',[])[:3],float(actual.sum()),info['chosen_op'],flush=True)
            return a,info
        creation=k.Device
        def dev(d,program,names):
            assert program==k.PROGRAM_W
            e=creation(d,program+MIX,tuple(names)+('prepare75','risk75','layer132','aggregate132'))
            micro(e);devices.append(e);return e
        with patch.object(F,'fit_w',fit),patch.object(k,'Device',dev),patch.object(F,'mix_mats',mapfreq):yield
    return scope

from tempfile import TemporaryDirectory
import csv,os
sys.path.insert(0,str(J/'src/85aed87753b87457989cad9a706496b758b38ae9'))
from r169_archive import encode_ply,decode_ply
PIN='552d9dbe63667d2cfe0739ff37195beae27ee27a05df82671258eea62d5f76e9'
def guard():
    assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025'
    assert (J/'logs/169xduA.rc').read_text().strip()=='0'
    base=int((J/'logs/169xduA.log').read_text().split()[0])
    credit=int([l for l in (J/'logs/169PackA.log').read_text().splitlines() if l.startswith('COLD ')][-1].split()[2])
    assert base-credit+75*30000000+2*810000000+380000000<1024000000000
    assert sha(Path(__file__).parent.parent/'85aed87753b87457989cad9a706496b758b38ae9/r169_archive.py')=='4d9fabd7b5526ab8e1cdfdeb046986ca7cf305943d37d538739f16bb67cdeff3'
def predict(n,tag,trip,w,front,d,dest):
    guard()
    root=SRC/f'scan{n}'
    seal=read(root/'sealed.json',read(SRC/'all-sealed.json',PIN)[str(n)])
    assert seal['request']['front']==front
    key='C' if tag=='Full' else 'U70'
    m=root/('move-'+key)
    R.match(m/'verified.json',seal['moves'][key]);R.verify(m)
    u=load(m/'motion.npz')
    if tag=='Zero':u=dict(z=w['center'],delta=np.zeros_like(w['center']))
    k.precise();k.reset39()
    with torch.no_grad():data,info=prep(n,w,trip,u,tag)
    if tag in ('NoProp','NoCal'):
        assert B.sig(data)==seal['input']
    req=dict(scan=n,tag=tag,front=front,parent=PIN,program=P,seed=601,source=seal['moves'][key],observations=info)
    proof=B.field(trip,w,data,d,req,custom(tag,d))
    R.verify(d)
    if tag in ('NoProp','NoCal'):assert proof['positions']==seal['positions']
    pack=dest/'surface.kply';x=(d/'surface.ply').read_bytes()
    with R.produce(pack) as f:f.write(encode_ply(x))
    assert decode_ply(pack.read_bytes())==x and sha(d/'surface.ply')==proof['mesh']['sha']
    for name in ['optics169.json','verified.json','field.json','checks.csv','rates.csv','profile.json']:
        if (d/name).is_file():
            with R.produce(dest/name) as f:f.write((d/name).read_bytes())
    a=dict(scan=n,model=proof['field']['sha'],geometry=proof['field']['geometry'],mesh=proof['mesh']['sha'])
    R.put(dest/'sealed.json',dict(request=req,record=a,files={f.name:sha(f) for f in dest.iterdir() if f.is_file() and f.name!='sealed.json'}))
    assert sum(f.stat().st_size for f in dest.iterdir() if f.is_file())<30000000
    print('PRED169',tag,n,sha(dest/'sealed.json'),pack.stat().st_size,flush=True)
def measure(n,tag,d,dest):
    import r48_eval as E
    pin=sha(dest/'sealed.json');v=read(dest/'sealed.json',pin);a=v['record']
    for k0,h in v['files'].items():R.match(dest/k0,h)
    E.A.verify(d,a);R.verify(d)
    out=dest/'score'
    E.A.route(out,{n:(a,d)},pin)
    geo=E.measured(out,n,pin)
    ev=E.A.E;bank=ev.bank
    def held(i):
        with patch.object(ev.L,'BASE',ev.TRUTH.parent):return bank(i)
    with patch.object(ev,'bank',held):ev.views(n,pin)
    u=out/f'views/scan{n}'
    assert R.verify(u)['request']['seal']==pin
    row={'scan':n,'tag':tag,**{k:v for k,v in geo.items() if k not in ('scan','arm','tag','source')}}
    v,=csv.DictReader((u/'summary.csv').open())
    row.update({k:float(x) for k,x in v.items() if k not in ('scan','arm','tag')})
    R.table(dest/'joint.csv',[row])
    R.put(dest/'done.json',dict(program=P,score=sha(dest/'joint.csv'),pred=pin,views=sha(u/'verified.json'),geo=sha(out/f'fixed23/scan{n}/K5/proof.json')))
    print('ABLATE169',tag,n,row['keep'],row['F1'],row['fg_psnr'],row['whole_L200'],flush=True)
def main(i):
    assert i in [0,1] and int(os.environ['CUDA_VISIBLE_DEVICES'])==i
    guard();A.init();k.precise();k.reset39()
    R.put(ROOT/'plan.json',dict(program=P,scans=SCANS,tags=TAGS,source=PIN))
    for j,tag in enumerate(TAGS):
        seals={}
        for n in SCANS[(i+j)%2::2]:
            dest=ROOT/tag/f'scan{n}'
            if (dest/'done.json').exists():
                z=read(dest/'done.json')
                assert z['program']==P and z['pred']==sha(dest/'sealed.json') and z['score']==sha(dest/'joint.csv')
            else:
                guard()
                with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix=f'a169-{tag}-{n}-') as tmp:
                    d=Path(tmp)/tag
                    predict(n,tag,*B.inputs(n),d,dest)
                    gc.collect();torch.cuda.empty_cache()
                    measure(n,tag,d,dest)
                gc.collect();torch.cuda.empty_cache()
            seals[str(n)]=sha(dest/'done.json')
        R.put(ROOT/tag/f'side{i}.json',seals)
        print('SIDE169',tag,i,sha(ROOT/tag/f'side{i}.json'),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
