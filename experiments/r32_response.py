"""32C1. Estimate the signed matching response without truth or exterior cameras.
One pair has at most one vote per source pixel, no matter how many probes are run.
"""
from .r32_probe import *
def fields32(n,src,i,j,P,z):
    a=get(n,src,order32(i,j));b=get(n,src,order32(j,i))
    uv=uvgrid(*z.shape)[...,:2]
    q0,u,v,t0=axis(P,z)
    def read(name):
        key=name+'_q';m=name+'_m'
        q=T(a[key]);back=sample(T(b[key]),q)
        f=(back-uv).norm(dim=-1)
        mask=T(a[m],torch.bool)&(sample(T(b[m]),q)>.999)
        y=((q-q0)*u).sum(-1);d,ok=recover(P,z,y)
        epi=abs(((q-q0)*v).sum(-1))
        spot=ok&T(a[m],torch.bool)&(t0>.1)&(epi<=.75)&(abs(y)<150.)
        cycle=spot&mask&(f<=1.)
        return dict(z=torch.where(spot,d,z),y=y,epi=epi,usable=spot,cycle=cycle,fb=f,mask=mask)
    H={k:read(k) for k in PROBES if k!='again'}
    b0=H['zero'];m=H['minus'];p=H['plus']
    y=b0['y'];coeff=(p['y']-m['y'])/6.
    avg=(y+p['y']+m['y'])/3.
    curv=abs((p['y']+m['y'])*.5-y)
    trans=abs(H['up']['y']-H['down']['y'])/6.
    col=coeff.roll((z.shape[0]//2,z.shape[1]//2),(0,1))
    def inv(x):return avg/(1.-x.clamp(-.5,.6))
    rec=dict(zero=y,avg=avg,fix=inv(coeff),anti=inv(-coeff),roll=inv(col),shrink=avg*.5)
    # Only the neutral, -3 and +3 responses affect the estimates below.
    ok=b0['cycle']&m['usable']&p['usable']
    misc={};vs=[]
    for key,dy in rec.items():
        ds,good=recover(P,z,dy)
        vs.append(good);misc[key]=torch.where(good,ds,z)
    direct=H['direct'];plane=H['plane']
    misc.update(direct=direct['z'],plane=plane['z'],direct_ok=direct['cycle'],plane_ok=plane['cycle'],
       direct_fb=direct['fb'],direct_epi=direct['epi'],neutral=b0['cycle'],epi=b0['epi'],fb=b0['fb'])
    # Do not use a held probe to decide eligibility. A pathological solution is counted as a fallback.
    S=(p['y']-avg).square()+(m['y']-avg).square()+(y-avg).square()
    spread=(S/3).sqrt()
    same=torch.stack(vs).all(0)
    w0=(1.+(b0['epi']/.45).square()+(b0['fb']/.6).square()).reciprocal()
    stat=(1.+(spread/.8).square()).reciprocal()
    lin=(1.+(curv/.65).square()).reciprocal()
    ident=(1.-coeff).clamp(0.,1.).square()/(1.+(coeff.clamp(max=0.)/.6).square())
    reliable=ok&same&(coeff.abs()<.6)&(curv<1.0)
    misc.update(support=ok,same=same,trust=reliable,slope=coeff,curv=curv,spread=spread,
                cycle_score=w0,scatter_score=w0*stat,rank=w0*lin*ident,
                linear=lin,trans=trans,control=H['up']['usable']&H['down']['usable'])
    # +/- 9 are separately recorded, never used to construct an update.
    left,right=H['left'],H['right'];far=ok&left['usable']&right['usable']
    def err9(s):return .5*((left['y']-(avg-9.*s)).abs()+(right['y']-(avg+9.*s)).abs())
    stats=dict(N=z.numel(),base=int(b0['cycle'].sum()),core=int(ok.sum()),reliable=int(reliable.sum()),
       direct=int(direct['cycle'].sum()),plane=int(plane['cycle'].sum()),holdout=int(far.sum()))
    def summary(k,x,mask):
        stats[k]=float(x[mask].median()) if mask.any() else None
        stats[k+'_mean']=float(x[mask].mean()) if mask.any() else None
    summary('slope',coeff,ok);summary('abs_slope',coeff.abs(),ok);summary('transverse',trans,misc['control']&ok)
    for k,r in dict(constant=0.,following=1.,fitted=coeff,wrong=col,reverse=-coeff).items():
        err=err9(r)
        summary(k,err,far);summary(k+'_safe',err,far&reliable)
    stats['improve']=int((far&(err9(coeff)<err9(0.))).sum())
    return misc,stats
@torch.no_grad()
def extract(n,src,stage):
    precise();d=out(n,stage);f={};t=time.monotonic();rows=[];torch.cuda.reset_peak_memory_stats()
    r,m,ref=receipt(n,src);assert m['model']==SHA
    k,e,z,X=raw32(n,m['inputs'],m['init'])
    assert receipt(n,m['inputs'])[2]==m['source']
    for i,j in permutations(range(3),2):
        m0,s=fields32(n,src,i,j,geometry32(k,e,i,j,z),z[i])
        assert all(torch.isfinite(v).all() for v in m0.values())
        archive(d,f,order32(i,j),**{k0:arr(v) for k0,v in m0.items()})
        rows.append(dict(scan=n,i=i,j=j,**s));table(d/'response.csv',rows)
        print('PAIR',n,i,j,s['core'],s['holdout'],s['reliable'],s['fitted'],round(time.monotonic()-t,1),flush=True)
    finish(n,stage,d,f,__file__,inputs=m['inputs'],probes=src,source=m['source'],initial=m['init'],
           parent=ref,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
def paired(n,src,i,j):
    q=get(n,src,order32(i,j))
    return {k:T(t,torch.bool if t.dtype==np.bool_ else torch.float32) for k,t in q.items()}
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    a.add_argument('--src',required=True);a.add_argument('--out',required=True)
    v=a.parse_args()
    for n in v.scan:extract(n,v.src,v.out)
