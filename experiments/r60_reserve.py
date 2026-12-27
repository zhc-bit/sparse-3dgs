"""60C. Allocate a high-scale opacity prior by removing the entire originating
chart. The remaining ordered layers must support the same metric surface."""
from pathlib import Path
import sys,os,gc,math,torch
from math import cos,pi
from contextlib import contextmanager
from unittest.mock import patch
from experiments import r39_field as F,r34_risk as P
from r53_build import A,B,R,T,k,J,sha,read,load
from r53_diffuse import build
from r58_exchange import FINE
VERSION=sha(Path(__file__).resolve())

TAGS=['Reserve','MeanDose','Permute','AnyDepth']
DESC={t:'Risk4 fixed start and low axis. Source excluded upper prior '+t for t in TAGS}
cache={}
def measure(q,x0,i,s):
    n=504*672
    assert q['s']==3 and q['n']==n and q['view']==i and s.shape==(504,672)
    ptr=q['ptr'].long();idx=q['ids'].long()
    ids=torch.repeat_interleave(torch.arange(n,device=idx.device),ptr.diff(),output_size=len(idx))
    a=torch.lerp(x0[0],x0[1],q['mix'])[idx]*q['factor']
    v=torch.where((idx//n!=i)&(a>=1./255.),a,0.).double()
    def prefix(x):return torch.nn.functional.pad(x.cumsum(0),(1,0))
    p=prefix(torch.log1p(-v))
    trans=torch.exp(p[:-1]-p[ptr[:-1]][ids])
    mass=torch.where(trans*(1.-v)>=.0001,trans*v,0.)
    close=abs(q['depth'].double()-s.flatten()[ids].double()*1000.)<=2.5
    value=lambda r:prefix(r)[ptr].diff()
    allhit=value(mass);near=value(mass*close)
    assert near.min()>=-1.e-7 and (near-allhit).max()<1.e-7 and allhit.max()<1.0000001
    # Independent, small direct loop with the stop test at the first cutoff.
    samples=torch.linspace(0,n-1,64,device=idx.device).long()
    err=0.
    for row in samples.tolist():
        l,h=ptr[row:row+2].tolist();vis=1.;one=two=0.
        for x,y in zip(v[l:h].tolist(),close[l:h].tolist()):
            if vis*(1.-x)<.0001:break
            two+=vis*x
            if y:one+=vis*x
            vis*=1.-x
        err=max(err,abs(two-float(allhit[row])),abs(one-float(near[row])))
    assert err<2.e-6,err
    return near.clamp(0.,1.),allhit.clamp(0.,1.),err
def budget(bank,x0,n):
    m=ref['z']
    g,b,e=zip(*(measure(next(q for q in bank if q['view']==i and q['s']==3),x0,i,m[i]) for i in range(3)))
    g=torch.stack(g);b=torch.stack(b)
    p=2.*.86/(1.+g+torch.sqrt((1.-g).square()+4.*g*.14))
    assert float(abs(p+(1.-p)*g*p-.86).max())<1.e-12
    assert torch.allclose(p[g==0],torch.full_like(p[g==0],.86))
    assert p.min()>=1.-math.sqrt(.14)-1.e-10 and p.max()<=.86000001
    avg=p.mean(1,keepdim=True).expand_as(p)
    rng=torch.Generator(device=p.device).manual_seed(600300+n)
    order=torch.stack([torch.randperm(t.numel(),device=t.device,generator=rng) for t in p])
    # Ties in all-layer opacity use the same fixed random ordering as Permute.
    rank=order.gather(1,torch.argsort(b.gather(1,order),dim=1,descending=True,stable=True))
    sort=p.sort(1).values
    anyz=torch.empty_like(p).scatter_(1,rank,sort)
    settings=dict(Reserve=p,MeanDose=avg,Permute=p.gather(1,order),AnyDepth=anyz)
    for key,a in settings.items():
        assert float(abs(a.float().double().mean(1)-p.mean(1)).max())<1.e-7
        if key!='MeanDose':assert torch.equal(sort,a.sort(1).values)
    meta=dict(mean=p.mean(1).tolist(),deviation=float((avg-p).abs().mean()),direct_error=max(e),same=float(g.mean()),
              total=float(b.mean()),zero=int((g==0).sum()),excluded=int((b==0).sum()),difference=float((p-anyz).abs().mean()))
    return {key:a.flatten().float().contiguous() for key,a in settings.items()},meta
def fit(e,bank,x0,tag,history,report,n):
    if not cache:
        settings,meta=budget(bank,x0,n)
        cache.update(settings=settings,meta=meta,n=n)
    assert n==cache['n']
    prior=torch.stack([x0[0],cache['settings'][tag]])
    init_x=x0
    report.update(cache['meta'])
    report.update(start_hash=k.rawsha(k.arr(x0)),prior_hash=k.rawsha(k.arr(prior)),
            low=float(prior[0].mean()),high=float(prior[1].mean()))
    def energy(x,grad):
        g=x-prior;value=.5*g.square().sum()
        for q in bank:
            t=q['mix'];a=torch.lerp(x[0],x[1],t).clamp(0.,.86)
            u=torch.zeros_like(a)
            r=P.operator(e,q,'z',a,a,a,0.,2.,2)
            value+=.5*r[:,3].sum()
            if grad:P.operator(e,q,'z',a,u,a,0.,2.,0)
            v=P.direct34(e,q,2,a,u,4.,grad);value+=v[:,0].sum()
            if grad:
                g[0]+=(1.-t)*u;g[1]+=t*u
        return float(value/x0.numel()),g
    x=init_x.clone();m=torch.zeros_like(x);v=m.clone();high=float('inf');at=-1
    for step in range(49):
        b,g=energy(x,step<48)
        assert math.isfinite(b)
        if step==0:
            init=b
        if b<high:best=x.clone();high=b;at=step
        if step in (0,1,4,8,16,24,32,40,48):
            assert torch.isfinite(g).all()
            history.append(dict(scan=0,arm=tag,iteration=step,loss=b,initial=init,best=high,chosen=at,
                delta=float((x-prior).abs().mean()),low=float(x[0].mean()),high=float(x[1].mean())))
        if step==48:break
        m.mul_(.9).add_(g,alpha=.1)
        v.mul_(.999).addcmul_(g,g,value=.001)
        lr=.035*(.55+.45*cos(pi*step/47.))
        x.addcdiv_(m,(v/(1.-.999**(step+1))).sqrt_().add_(1.e-8),value=-lr/(1.-.9**(step+1))).clamp_(0.,.86)
    assert high<=init and at>=0
    report['start_change']=float((best-init_x).abs().mean())
    report['separate']=int((best[0]!=best[1]).sum())
    return best,dict(initial=init,loss=high,chosen_op=at,delta=float((best-prior).abs().mean()))
def custom(tag,n,d):
    @contextmanager
    def scope():
        def solve(scan,e,bank,x0,arm,trace):
            assert arm=='Risk4' and scan==0 and len(bank)==9
            r=dict(tag=tag,description=DESC[tag],program=VERSION,grid=[[q['view'],q['s'],q['n'],q['ids'].numel()] for q in bank])
            a,info=fit(e,bank,x0,tag,trace,r,n)
            assert torch.isfinite(a).all() and a.min()>=0 and a.max()<=.860001
            for row in trace:row['actual_intervention']=tag
            R.put(d/'optics.json',dict(r,chosen=info,endpoint_hash=k.rawsha(k.arr(a))))
            print('OPTICS',n,tag,r['mean'],r['deviation'],r['separate'],info['chosen_op'],flush=True)
            return a,info
        inherited=B.single.solve
        def labelled(*args,**kwargs):
            q=inherited(*args,**kwargs);q['rate']['objective']=DESC[tag]
            for row in q['trace']:row['loss_type']=tag
            return q
        with patch.object(F,'fit_w',solve),patch.object(B.single,'solve',labelled):
            yield
    return scope
basefield=B.field
ref={}
def method(n,trip,w,src,u,v,b):
    cache.clear()
    base=J/'results/R54C';r=base/f'scan{n}';raw=r/'Fine'
    proof=read(r/'sealed.json',read(base/'dev-sealed.json',FINE)[str(n)])
    R.match(raw/'verified.json',proof['cells']['Fine']);vf=R.verify(raw)
    p=R.match(r/'Fine-state.npz',proof['tables']['Fine-state.npz'])
    data=load(p);assert B.sig(data)==vf['request']['data']
    ref.update(vf=vf,front=proof['request']['front'],z=T(data['z']))
    for t in TAGS:
        dest=J/'results/R60C'/r.name/(t+'-state.npz')
        if not dest.exists():os.link(p,dest)
        assert os.path.samefile(p,dest)
    return {t:(data,dict(variant=t)) for t in TAGS},dict(fine=proof['cells']['Fine'],state=sha(p))
def field(trip,w,data,d,r):
    assert ref['front']==r['front']
    t=r['tag'];vf=ref['vf']
    v=basefield(trip,w,data,d,r,custom(t,r['scan'],d))
    assert v['positions']==vf['positions'] and v['geometry']==vf['geometry']
    assert v['raw_rate']['objective']==DESC[t] and read(d/'optics.json')['tag']==t
    assert v['request']['data']==vf['request']['data']
    if t=='AnyDepth':
        stats=[read(d.parent/key/'optics.json') for key in TAGS]
        assert len({q['start_hash'] for q in stats})==1 and len({q['prior_hash'] for q in stats})==4
    return v
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    with patch.object(B,'field',field):
        build('R60C',VERSION,TAGS,method,'Fixed Fine. Reserve high scale opacity where no same-layer backup is seen outside the originating chart.', '60limitC',2800000000)
