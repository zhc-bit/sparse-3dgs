"""60B. Factor scale-axis regularization with the original start held fixed."""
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
TAGS=['Low','High','Level']
PREV='30e298306570d1365d5ff56989e802cb227019c3d3f9db6229ca267975b84612'
DESC={t:'Risk4, matched optical thickness, '+t for t in TAGS}
cache={}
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

def fit(e,bank,x0,tag,history,report,n):
    if not cache:
        mid,meta=shared(bank,x0)
        cache.update(prior=torch.stack([mid,mid]),meta=meta,n=n)
    assert cache['n']==n
    b=cache['prior'];report.update(cache['meta'])
    b_hash=k.rawsha(k.arr(b))
    assert b_hash==ref['baseline_hash'],(b_hash,ref['baseline_hash'])
    flat=b.view(2,3,-1)
    avg=flat.double().mean(2,keepdim=True).to(x0.dtype).expand_as(flat).reshape_as(b).contiguous()
    prior={'Low':torch.stack([b[0],x0[1]]),'High':torch.stack([x0[0],b[1]]),
        'Level':torch.stack([x0[0],avg[1]])}[tag]
    init_x=x0
    assert torch.equal(prior[1 if tag=='Low' else 0],x0[1 if tag=='Low' else 0])
    assert k.rawsha(k.arr(x0))==ref['native']
    report.update(low=float(prior[0].mean()),high=float(prior[1].mean()))
    report.update(start_hash=k.rawsha(k.arr(init_x)),prior_hash=k.rawsha(k.arr(prior)),common_hash=b_hash,
        mean=avg.view(2,3,-1)[0,:,0].tolist(),deviation=float((avg-b).abs().mean()))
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
    prev=J/'results/R59C';ph=prev/r.name
    frozen=read(ph/'sealed.json',read(prev/'dev-sealed.json',PREV)[str(n)])
    R.match(ph/'Free/verified.json',frozen['cells']['Free']);free=R.verify(ph/'Free')
    assert free['positions']==vf['positions'] and free['request']['data']==vf['request']['data']
    h=read(ph/'Free/optics.json')['start_hash']
    old=J/'results/R60A';pp=old/r.name
    pr=read(pp/'sealed.json',read(old/'dev-sealed.json','33ee63795d993e58ac920fd33abad3d76d17461c2e3b9e7803665f2c978a87c4')[str(n)])
    R.match(pp/'Anchor/verified.json',pr['cells']['Anchor']);pa=R.verify(pp/'Anchor')
    assert pa['positions']==vf['positions'] and pa['request']['data']==vf['request']['data']
    ar=read(pp/'Anchor/optics.json');assert ar['prior_hash']==h
    ref.update(vf=vf,front=proof['request']['front'],baseline_hash=h,native=ar['start_hash'])
    for t in TAGS:
        dest=J/'results/R60B'/r.name/(t+'-state.npz')
        if not dest.exists():os.link(p,dest)
        assert os.path.samefile(p,dest)
    return {t:(data,dict(variant=t)) for t in TAGS},dict(free=PREV,common=h,fine=proof['cells']['Fine'],state=sha(p))
def field(trip,w,data,d,r):
    assert ref['front']==r['front']
    t=r['tag'];vf=ref['vf']
    v=basefield(trip,w,data,d,r,custom(t,r['scan'],d))
    assert v['positions']==vf['positions'] and v['geometry']==vf['geometry']
    assert v['raw_rate']['objective']==DESC[t] and read(d/'optics.json')['tag']==t
    assert v['request']['data']==vf['request']['data']
    if t=='Level':
        stats=[read(d.parent/key/'optics.json') for key in TAGS]
        assert len({q['start_hash'] for q in stats})==1 and len({q['prior_hash'] for q in stats})==3
    return v
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    with patch.object(B,'field',field):
        build('R60B',VERSION,TAGS,method,'Factor scale-axis regularization with original start and identical Fine geometry.', '60limitB',2100000000)
