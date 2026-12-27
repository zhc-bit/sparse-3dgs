"""108A. Realign the existing single-window K5 risk without changing geometry, goals or readout."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R108A'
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

READOUT=r"""
// Layers use either the original event density or the median-of-three density.
// Total hit probability is independently kept physical or replaced by its median version.
__device__ inline float D108(float t,int layer){return layer?6.f*t*t*(1.f-t):t;}
extern "C" __global__ void measure108(
 const int *ptr,const int *idx,const float *kernel,const float *depth,const float *target,
 const float *a,float *grad,float *info,int n,int method,float weight,int deriv) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float y=target[i];info[2*i]=0.f;info[2*i+1]=0.f;if(y<=0.f)return;
 int p=ptr[i],end=ptr[i+1],layer=method&1,miss=method&2;
 if(method==4)weight*=1.5f;
 float t=1.f,s=0.f,total=0.f;
 for(int j=p;j<end;j++){
   float v=kernel[j]*a[idx[j]];if(v<1.f/255.f)continue;
   float u=t*(1.f-v);if(u<.0001f){end=j;break;}
   float c=fval((depth[j]-y)/2.5f,2);
   // H(t)-H(u) = (t-u)*(3(t+u)-2(t^2+tu+u^2)).
   float l=layer?3.f*(t+u)-2.f*(t*t+t*u+u*u):1.f;
   s+=t*v*l*c;
   total+=(D108(t,layer)-D108(u,layer))*c;t=u;
 }
 if(t==1.f){info[2*i]=weight;return;}
 float scale=1.f,tail=D108(t,miss);
 float f=(1.f-t)*(1.f+2.f*t);
 if(layer&&!miss){scale=1.f/f;tail+=t*s*scale*scale*(4.f*t-1.f);}
 if(!layer&&miss){scale=f;tail+=t*s*(1.f-4.f*t);}
 info[2*i]=(scale*s+(miss?t*t*(3.f-2.f*t):t))*weight;
 info[2*i+1]=1.f-t;if(!deriv)return;
 float vis=1.f;
 for(int j=p;j<end;j++){
   int id=idx[j];float g=kernel[j],v=g*a[id];if(v<1.f/255.f)continue;
   float u=vis*(1.f-v),c=fval((depth[j]-y)/2.5f,2);
   total-=(D108(vis,layer)-D108(u,layer))*c;
   float gx=(scale*(D108(u,layer)*c-total)-tail)/(1.f-v);
   atomicAdd(grad+id,gx*g*weight);vis=u;
 }
}
"""
ARMS=['Orig','Layer','Miss','Read','Scale']
def kernel108(label):
    code=ARMS.index(label)
    def run(e,q,mode,a,g,weight,deriv):
        n=q['n'];info=a.new_empty((n,2));assert mode==2
        e('measure108',n,q['ptr'],q['ids'],q['factor'],q['depth'],q['goal'],a,g,info,n,code,float(weight),int(deriv))
        return info
    return run
def proof108(e):
    gen=torch.Generator(device='cuda').manual_seed(108002)
    r=lambda:torch.rand((416,9),device='cuda',generator=gen)
    f=.1+.5*r();a=.1+.6*r();f[:38]*=.5;f[38:58]=0.
    depth=700.+16.*(r()-.5);goal=700.+r()[:,0];goal[:12]=0.
    ids=torch.arange(a.numel(),dtype=torch.int32,device='cuda')
    q=dict(n=len(a),ids=ids,ptr=torch.arange(len(a)+1,device='cuda',dtype=torch.int32)*9,depth=depth,goal=goal,factor=f)
    for mode,name in enumerate(ARMS):
        g=torch.zeros_like(a);res=kernel108(name)(e,q,2,a,g,4.,True)
        with torch.enable_grad():
            coeff=a.double().requires_grad_(True);v=coeff*f.double()
            v=torch.where(v>=1./255.,v,0.)
            after=(1.-v).cumprod(1);before=torch.cat((torch.ones_like(v[:,:1]),after[:,:-1]),1)
            assert after.min()>.0001
            c=((depth.double()-goal[:,None].double()).abs()/5.).clamp_max(1.)
            h=lambda t:t.square()*(3.-2.*t)
            u=lambda t:h(t) if mode&1 else t
            end=after[:,-1];qend=h(end) if mode&2 else end
            value=((u(before)-u(after))*c).sum(1)*(1.-qend)/(1.-u(end)).clamp_min(1.e-15)+qend
            loss=(goal>0)*(6. if mode==4 else 4.)*value
            dx=torch.autograd.grad(loss.sum(),coeff)[0]
            err=float((dx-g).abs().max());dv=float((loss-res[:,0]).abs().max())
        assert max(err,dv)<2.e-5,(name,err,dv);print('GRAD108',name,err,dv,flush=True)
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
    u,v,g,_=k.refine39(0,w,state,m,[])
    return [(u,v,g),(a,y,b)]
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(1080000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:63504].sort().values
    save(root/'index.npz',id=k.arr(idx))
    def evaluate(pos):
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
    
        readings=[]
        for name in ARMS:
            if name=='Orig':res,st=fit(ori)
            else:
                with patch.object(W,'direct34',kernel108(name)):res,st=fit(ori)
            if name=='Orig' and key=='Fine':assert float((res!=T(src['hit'])).float().mean())<.005
            print('LAYER108',n,tag,key,name,st['chosen_op'],flush=True)
            readings.append(res.flatten()[idx])
        return torch.stack(readings)
    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            pairs=matches(w,trip,d);assert torch.equal(pairs[1][0],T(src['solver']))
            out=[]
            for key,(s,y,m) in zip(['Base','Fine'],pairs):
                ori=torch.where(m,y,0.);out.append(evaluate(s))
            result=torch.cat(out,dim=0)
            assert result.shape==(10,63504)
            save(root/(tag+'.npz'),hit=k.arr(result))
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(k.arr(result))))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<39500000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/102duCache.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+180000000+120000000+130000000+175000000+220000000+180000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('108a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL+READOUT,('collect','pick','lines','solve','direct34','onset','measure108'))
    k.verify34(e);proof108(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
