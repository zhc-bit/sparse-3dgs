"""56D. Regression of total axial motion on surviving real measurements.
Respect graph, reads, T and relative term. Controls share pre-clamp withdrawn L1.
"""
import sys,torch
from pathlib import Path
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r53_build import A,PIN
import r55_influence as H
P=sha(Path(__file__).resolve());TAGS=['RegN','FlatN','PermN','ZeroN']
def controls(n,amount,N):
    flat=torch.empty_like(amount);scram=flat.clone();checks=[]
    for i in range(3):
        y=amount[i];w=N[i].abs()
        weight=w.sum();assert weight>0
        avg=lambda r:(w*r).sum()/weight
        target=avg(y)
        gen=torch.Generator(device='cpu').manual_seed(560000+n*10+i)
        ids=torch.randperm(y.numel(),generator=gen).to(y.device)
        u=y.flatten()[ids].reshape_as(y)
        before=avg(u)
        if before>target:
            u=u*target/before
        elif before<target:
            u=1.-(1.-u)*(1.-target)/(1.-before)
        assert u.min()>=-1.e-10 and u.max()<=1.+1.e-10
        flat[i].fill_(target.item());scram[i]=u
        err=max(abs(float(avg(x)-target)) for x in [flat[i],scram[i]])
        assert err<1.e-10
        checks.append(dict(source=i,target=float(target),shuffled=float(before),error=err,total=float(weight)))
    return flat,scram,checks
def maker(n,trip,w,src,u,v,b):
    c=T(u['z']);p=(c.double()-T(w['center']).double())*1000.
    m=T(b['valid']).bool();d=T(b['d'])
    step,tr=solve(w,u,d,m);assert torch.equal(c+.001*step,T(v['z']))
    edge=H.stencil(w,c)
    rhs=torch.stack([m.double(),m*p.square(),m*p*(p+d.double())])
    start=A.N.sync();response,err,nit=H.solve(edge,m,rhs);tim=A.N.sync()-start
    h,e,f=response
    assert float(e.min())>=-1e-5 and float(h.min())>=-1e-6 and float(h.max())<=1.+1e-6
    alpha=((1.+f)/(1.+e)).clamp(0.,1.)
    N=(1.-h.clamp(0.,1.))*p
    y=1.-alpha;flat,perm,checks=controls(n,y,N)
    out={};trace=dict(code=H.P,base=tr,weights=checks,relative=err,n=nit,solve=tim,from_u70=sha(src/'stereo-U70/verified.json'))
    for tag,q in zip(TAGS,[y,flat,perm,torch.ones_like(y)]):
        adj=q*N
        raw=step.double()-adj
        z=c+.001*raw.clamp(-12.,12.).float()
        state=dict(v,z=k.arr(z));assert state['mask'] is v['mask'] and state['target'] is v['target']
        info=dict(gate=float(q.mean()),before=float(adj.abs().mean()),after=float((1000.*(z-T(v['z']))).abs().mean()),
            atcap=int((raw.abs()>12.).sum()),selected=int((q>0.).sum()),maxshift=float(adj.abs().max()),sec=tim)
        out[tag]=(state,info)
        trace[tag]=dict(params=info,digest=B.sig(state),gate=k.rawsha(k.arr(q)))
    print('RETENTION',n,checks,flush=True)
    return out,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R56D',P,TAGS,maker,'Withdraw only the unanchored shift N using graph-weighted local evidence. Fixed 1mm regularizer. Uniform and randomized L1 controls plus total deletion.','56limitD',2800000000)
