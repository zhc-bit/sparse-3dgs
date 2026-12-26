"""51B. Frozen-geometry optical interventions, source-only.
The reference, expected-depth and Up arms call the original implementations.
Only the operator, reduced variable or scale named in the schedule changes.
"""
from r48_front import *
import r48_factor as B
from experiments import r40_train as Up,r34_risk as P,r39_field as F
from unittest.mock import patch
from contextlib import contextmanager
from math import pi,cos
import math,gc,os,sys
from pathlib import Path
VERSION=sha(Path(__file__).resolve())
ROOT=J/'results/51B'
DESC=dict(O0='unoptimized .24/.86',O1='prior plus coverage',O2='conditional expected depth Huber 2.5 mm x4',
 O3='r40_train Up exact Risk4 +2 on external-capable pixels, no erasing',O4='discrete first-hit cross entropy x4',
 O5='K5 Risk4 dual endpoints',O6='Risk4 without coverage',O7='Risk4 tied endpoints',
 O8='Risk4 working scale only, ray-count-normalized')
DISTRIBUTION=r"""
extern "C" __global__ void distribution(
 const int *ptr,const int *idx,const float *kernel,const float *z,const float *target,
 const float *a,float *grad,float *info,int n,float weight,int deriv){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float *o=info+5*i;
 for(int b=0;b<5;b++)o[b]=0.f;
 float y=target[i];if(y<=0.f)return;
 int begin=ptr[i],end=ptr[i+1],last=end;
 float norm=0.f,s=0.f,d=0.f,t=1.f,mass=0.f,eps=1.e-6f;
 for(int j=begin;j<end;j++){
    int id=idx[j];float g=kernel[j],v=g*a[id],p=0.f;
    if(j<last&&v>=1.f/255.f){
        float u=t*(1.f-v);
        if(u<.0001f)last=j;
        else{p=t*v;t=u;mass+=p;}
    }
    float x=(z[j]-y)/2.5f;
    if(fabsf(x)<=3.f&&.86f*g>=1.f/255.f){
        float w=expf(-.5f*x*x);
        norm+=w;s-=w*logf(p+eps);d+=w*p/(p+eps);
    }
 }
 o[1]=mass;o[2]=t;o[3]=norm;o[4]=fabsf(mass+t-1.f);
 if(norm<=0.f)return;
 o[0]=weight*(s/norm+log1pf(float(end-begin+1)*eps));
 if(!deriv)return;
 float prefix=0.f,vis=1.f;
 for(int j=begin;j<last;j++){
    int id=idx[j];float g=kernel[j],v=g*a[id];
    if(v<1.f/255.f)continue;
    float x=(z[j]-y)/2.5f,w=fabsf(x)<=3.f?expf(-.5f*x*x):0.f;
    float p=vis*v;
    prefix+=w*p/(p+eps);
    float gx=(d-prefix)/(1.f-v)-w*vis/(p+eps);
    atomicAdd(grad+id,gx*(g*weight/norm));
    vis*=1.f-v;
 }
}
"""
def distribution(e,q,a,g,weight,grad):
    n=q['n'];out=a.new_empty((n,5))
    e('distribution',n,q['ptr'],q['ids'],q['factor'],q['depth'],q['goal'],a,g,out,n,float(weight),int(grad))
    return out
def constraints():
    return dict(teacher='measured depth only. target weights exp(-.5*((z-y)/2.5mm)^2) within 7.5mm and .86*g>=1/255, normalized over eligible candidates; no-hit target 0. If no target mass or absent measurement, retain coverage only.',
        probability='(p+1e-6)/(1+(N+1)*1e-6) incl T_end. Inactive and post-stop layers are p=0. Piecewise gradient with frozen active set.',
        tied='match per-ID sum of optical thickness over nine incidence lists before alpha cutoff by 18 bisections; shared scalar, both endpoint penalties. Log residual before training.',
        single='s=1 rows times all-ray/single-ray count, identical factor for coverage and Risk4',
        gate='R49 no validated ranges, O9 closed. Lowest development CD among O0,O1,O2,O3 is simple. O4 and O5 mandatory. At most one of O6-O8 only under the common gate, no re-tuning.',
        steps=48,SH3=24,coverage=2,weight=4,intervals=False,added_or_deleted=0)
def test(d):
    e=k.Device(d,P.PROGRAM_W+DISTRIBUTION,('collect','pick','lines','solve','direct34','distribution'))
    prior=P.verify34(e)
    # Zero target; empty; planar near/far; two layers straddling median;
    # microscopic contribution, post-termination layers and unsupported target.
    cases=[
     ([],[],500),([500],[.60],500),([497,504],[.49,.5],500),([497,504],[.51,.5],500),
     ([50,500],[.4,.55],500),([900,905],[.65,.41],905),
     ([300]*10+[500],[.86]*10+[.65],500),([499,500],[.001,.58],500),
     ([712,714],[.8,.66],400),([470,474],[.4,.69],0),
     ([500,503,509],[.8,.39,.29],500),([496,498,501,506],[.25,.34,.1,.70],500)]
    ptr=[0];depth=[];alph=[];goal=[]
    for z,a,y in cases:depth.extend(z);alph.extend(a);goal.append(y);ptr.append(len(depth))
    x=k.T(np.asarray(alph));ids=torch.arange(len(x),device='cuda',dtype=torch.int32)
    q=dict(n=len(cases),factor=torch.ones_like(x),depth=k.T(np.array(depth)),goal=k.T(np.array(goal)),
           ptr=k.T(np.array(ptr),torch.int32),ids=ids)
    g=torch.zeros_like(x);v=distribution(e,q,x,g,4.,True)
    h=torch.zeros_like(x);r=P.direct34(e,q,2,x,h,4.,True)
    def reference(i,mode):
        aa=x[ptr[i]:ptr[i+1]].double().clone().requires_grad_(True)
        z=q['depth'][ptr[i]:ptr[i+1]].double()
        y=goal[i];t=1.+0.*aa.sum();p=[]
        for u in aa:
            if u.detach()<1/255 or (t*(1.-u)).detach()<.0001:
                if u.detach()>=1/255:
                    p.extend([aa.sum()*0.]*(len(aa)-len(p)));break
                p.append(u*0.)
            else:p.append(t*u);t=t*(1.-u)
        p=torch.stack(p) if p else aa
        assert float(abs((p.sum()+t-1.).detach()))<1.e-12
        w=(abs(z-y)<=7.5)*torch.exp(-.5*((z-y)/2.5)**2)
        if y<=0:loss=aa.sum()*0.
        elif mode=='risk':loss=4.*(t+(p*((z-y).abs()/5.).clamp_max(1.)).sum())
        elif len(aa) and w.sum()>0:loss=-4.*(w/w.sum()*torch.log((p+1.e-6)/(1.+(len(aa)+1)*1.e-6))).sum()
        else:loss=aa.sum()*0.
        return loss.detach(),torch.autograd.grad(loss,aa)[0]
    errors=[]
    for mode,out,deriv in [('ce',v,g),('risk',r,h)]:
        for i in range(len(cases)):
            with torch.enable_grad():score,grad=reference(i,mode)
            a=float(abs(out[i,0]-score));b=float(abs(deriv[ptr[i]:ptr[i+1]]-grad).max()) if len(grad) else 0.
            assert a<2.e-5 and b<5.e-5,(mode,i,a,b)
            errors.append(dict(mode=mode,ray=i,value=float(out[i,0]),function_error=a,gradient_error=b))
    assert v[:,4].max()<2e-5
    R.table(d/'synthetic.csv',errors)
    print('CHECK51',len(errors),max(x['function_error'] for x in errors),max(x['gradient_error'] for x in errors),float(v[:,4].max()),flush=True)
    return dict(program=VERSION,tests=prior,table=sha(d/'synthetic.csv'))
def shared(bank,x0):
    # Smooth kernel sum before cutoffs, per Gaussian ID.
    def thickness(a):
        out=torch.zeros_like(x0[0],dtype=torch.float64)
        for q in bank:
            x=torch.lerp(a[0],a[1],q['mix']) if a.ndim==2 else a
            ii=q['ids'].long();w=q['factor']
            out.scatter_add_(0,ii,-torch.log1p(-(x[ii]*w).clamp(0.,.86)).double())
        return out
    target=thickness(x0);lo,hi=x0.clone()
    for _ in range(18):
        m=.5*(lo+hi);below=thickness(m)<target
        lo=torch.where(below,m,lo);hi=torch.where(~below,m,hi)
    active=target>0
    mid=torch.where(active,.5*(lo+hi),x0.mean(0));fit=thickness(mid)
    rel=abs(fit[active]-target[active])/target[active]
    assert rel.max()<1.e-4,float(rel.max())
    # Independent error over source rays after cutoff.
    error=[];ratio=[]
    for q in bank:
        a=torch.lerp(x0[0],x0[1],q['mix'])
        def opacity(x):
            v=q['factor']*x[q['ids'].long()]
            u=-torch.log1p(-v.masked_fill(v<1/255.,0.)).double()
            p=torch.nn.functional.pad(u.cumsum(0),(1,0))
            return 1.-torch.exp(-p[q['ptr'].long()].diff())
        o,a0=opacity(mid),opacity(a)
        error.append((o-a0).abs());ratio.append((o>=.5)!=(a0>=.5))
    d=torch.cat(error);r=torch.cat(ratio)
    return mid,dict(active=int(active.sum()),tau_rel_mean=float(rel.mean()),tau_rel_max=float(rel.max()),
         opacity_mean=float(d.mean()),opacity_mae=float(d.abs().mean()),opacity_p95=float(torch.quantile(d,.95)),flip=float(r.float().mean()))
def fit(e,bank,x0,tag,history,report):
    tied=tag=='O7'
    rows=[q for q in bank if tag!='O8' or q['s']==1]
    scale=sum(q['n'] for q in bank)/sum(q['n'] for q in rows)
    prior=x0
    if tied:
        prior,meta=shared(bank,x0);report.update(meta)
    total=sum(q['n'] for q in rows)
    report.update(used_rays=total,normalization=scale,regress=tag!='O0')
    cov=0. if tag=='O6' else 2.
    def energy(x,grad,check):
        var=torch.stack([x,x]) if tied else x
        g=var-(torch.stack([prior,prior]) if tied else x0)
        value=.5*g.square().sum()
        for q in rows:
            t=q['mix'];a=torch.lerp(var[0],var[1],t).clamp(0.,.86)
            u=torch.zeros_like(a)
            if cov:
                r=P.operator(e,q,'z',a,a,a,0.,cov*scale,2)
                value+=.5*r[:,3].sum()
                if grad:P.operator(e,q,'z',a,u,a,0.,cov*scale,0)
            if tag=='O4':
                v=distribution(e,q,a,u,4.,grad)
                value+=v[:,0].sum()
                if check:
                    err=float(v[:,4].max());assert err<2e-5
                    report['mass_error']=max(err,report.get('mass_error',0.))
                    if grad:
                        report['empty_target']=report.get('empty_target',0)+int(((v[:,3]==0)&(q['goal']>0)).sum())
                        report['measured']=report.get('measured',0)+int((q['goal']>0).sum())
            elif tag in ('O0','O6','O7','O8'):
                v=P.direct34(e,q,2,a,u,4.*scale,grad);value+=v[:,0].sum()
            else:assert tag=='O1'
            if grad:
                g[0]+=(1.-t)*u;g[1]+=t*u
        return float(value/x0.numel()),g.sum(0) if tied else g
    x=prior.clone();m=torch.zeros_like(x);v=m.clone();high=float('inf');at=-1
    for step in range(1 if tag=='O0' else 49):
        b,g=energy(x,step<48 and tag!='O0',step in (0,48))
        assert math.isfinite(b)
        if step==0:init=b
        if b<high:best=x.clone();high=b;at=step
        if step in (0,1,4,8,16,24,32,40,48):
            assert torch.isfinite(g).all()
            history.append(dict(scan=0,arm=tag,iteration=step,loss=b,initial=init,best=high,chosen=at,
                delta=float((x-prior).abs().mean()),low=float((x if tied else x[0]).mean()),high=float((x if tied else x[1]).mean())))
        if step==48 or tag=='O0':break
        m.mul_(.9).add_(g,alpha=.1)
        v.mul_(.999).addcmul_(g,g,value=.001)
        lr=.035*(.55+.45*cos(pi*step/47.))
        x.addcdiv_(m,(v/(1.-.999**(step+1))).sqrt_().add_(1.e-8),value=-lr/(1.-.9**(step+1))).clamp_(0.,.86)
    assert high<=init and at>=0
    return (torch.stack([best,best]) if tied else best),dict(initial=init,loss=high,chosen_op=at,delta=float((best-prior).abs().mean()))
def custom(tag,n,d):
    @contextmanager
    def scope():
        old=k.Device
        def device(where,code,names):
            if tag=='O3':return old(where,Up.PROGRAM40,(*names,'possible40'))
            if tag=='O4':return old(where,code+DISTRIBUTION,(*names,'distribution'))
            return old(where,code,names)
        def solve(scan,e,bank,x0,arm,trace):
            assert arm=='Risk4' and scan==0 and len(bank)==9
            r=dict(tag=tag,description=DESC[tag],program=VERSION,grid=[[q['view'],q['s'],q['n'],q['ids'].numel()] for q in bank])
            if tag=='O3':
                r.update(Up.extra40(bank,n,e));a,info=Up.fit40(scan,e,bank,x0,'Up',trace)
            elif tag in ('O2','O5'):
                a,info=P.fit_w(scan,e,bank,x0,'Expected4' if tag=='O2' else 'Risk4',trace)
            else:a,info=fit(e,bank,x0,tag,trace,r)
            assert torch.isfinite(a).all() and a.min()>=0 and a.max()<=.860001
            if tag=='O0':assert torch.equal(a,x0)
            if tag=='O7':assert torch.equal(a[0],a[1])
            for row in trace:row['actual_intervention']=tag
            R.put(d/'optics.json',dict(r,chosen=info,endpoint_hash=k.rawsha(k.arr(a))))
            print('OPTICS',n,tag,info['chosen_op'],round(info['delta'],6),r.get('flip',None),r.get('empty_target',None),flush=True)
            return a,info
        # Legacy export metadata includes the fixed label Risk4. Replace it so
        # the rate and the step trace also describe the actual intervention.
        inherited=B.single.solve
        def labelled(*args,**kwargs):
            q=inherited(*args,**kwargs);q['rate']['objective']=DESC[tag]
            for row in q['trace']:row['loss_type']=tag
            return q
        with patch.object(F,'fit_w',solve),patch.object(k,'Device',device),patch.object(B.single,'solve',labelled):
            yield
    return scope
def inherited(n,group):
    src=B.BASE/f'scan{n}'
    note=read(src/'sealed.json',read(B.BASE/(group+'-sealed.json'))[str(n)])
    R.match(src/'111/verified.json',note['cells']['111'])
    R.match(src/'snapshot1/verified.json',note['snapshots']['1'])
    ref=R.verify(src/'111');R.verify(src/'snapshot1')
    data=load(src/'snapshot1/update.npz')
    assert B.sig(data)==ref['request']['data']
    return ref,data,note
def one(n,group,tags,pin):
    d=ROOT/f'scan{n}'
    trip,w,sig=B.inputs(n)
    ref,data,note=inherited(n,group)
    r=dict(scan=n,group=group,protocol=pin,program=VERSION,front=sig,parent=note['cells']['111'],seed=601,camera=[22,25,28])
    if (d/'sealed.json').exists():
        q=read(d/'sealed.json');assert q['request']==r and set(q['cells'])==set(tags)
        for t,h in q['cells'].items():R.match(d/t/'verified.json',h);R.verify(d/t)
        return
    R.put(d/'request.json',r);timing=[];p={}
    for tag in tags:
        path=d/tag
        v=B.field(trip,w,data,path,dict(r,tag=tag),custom(tag,n,path))
        assert v['positions']==ref['positions'] and v['geometry']==ref['geometry']
        assert v['raw_rate']['objective']==DESC[tag] and read(path/'optics.json')['tag']==tag
        assert v['request']['data']==ref['request']['data']
        t=v['time']
        timing.append(dict(scan=n,tag=tag,optical=t['extinction']-t['graph'],to_field=t['field'],to_mesh=t['mesh'],peak=v['peak'],
                           alpha0=v['raw_rate']['meanlow'],alpha1=v['raw_rate']['meanhigh'],trainRisk=v['raw_rate']['Risk']))
        p[tag]=sha(path/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    R.table(d/'time.csv',timing);R.put(d/'sealed.json',dict(request=r,cells=p,timing=sha(d/'time.csv')))
    print('SCENE51B',n,sha(d/'sealed.json'),flush=True)
def main(group):
    assert group in ('dev','six')
    init();k.precise();k.reset39()
    d=ROOT/'checks';tests=test(d);R.put(d/'test.json',tests)
    ns=sets[group]
    dec=ROOT/'decision.json'
    tags=list(DESC) if group=='dev' else read(dec)['send']
    assert 'O4' in tags and 'O5' in tags and len(set(tags))==len(tags)
    spec=dict(program=VERSION,profile=D.identity(),tests=sha(d/'test.json'),seed=601,score_seed=23,
              prerequisites=sha(B.BASE/(group+'-sealed.json')),threshold=sha(J/'reports/48A-repeat.json'),
              sources={x.__name__:sha(Path(x.__file__)) for x in (Up,P,F,B,D)},scans=list(ns),group=group,arms=tags,
              conditions=constraints(),meaning=DESC,metric=sha(Path(os.environ['SC'])),prior=sha(dec) if group=='six' else None,
              parent='48B/111 all positions, targets and masks frozen. O5 re-fitted. Recheck numerical stability against sealed original.')
    f=ROOT/(group+'.json');R.put(f,spec)
    for n in ns:one(n,group,tags,sha(f));gc.collect();torch.cuda.empty_cache()
    q=ROOT/(group+'-sealed.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/sealed.json') for n in ns})
    print('LOCK51B',group,len(tags)*len(ns),sha(q),flush=True)
if __name__=='__main__':main(sys.argv[1])
