"""R56B. Exact fixed graph decomposition of a chart displacement in mm.
Source-only field/mesh interventions. Separate numerical control for CG.
"""
import sys,torch
from pathlib import Path
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r53_build import A,PIN
from r55_original import origin
import r55_influence as H
P=sha(Path(__file__).resolve());TAGS=['Mass','Shape','Bare','Exact']
def parts(w,motion,old,orig):
    c=T(motion['z']);a=T(w['center'])
    p=(c.double()-a.double())*1000.
    m=T(old['valid']).bool();d=T(old['d'])
    step,tr=solve(w,motion,d,m);assert torch.equal(c+.001*step,T(orig['z']))
    ed=H.stencil(w,c);x=d.double()
    rhs=torch.stack([m*x,m*(x+p),m*p,m.double(),torch.full_like(p,.004)])
    tic=A.N.sync()
    q,rel,nit=H.solve(ed,m,rhs)
    elapsed=A.N.sync()-tic
    v,r,sp,h,g=q
    assert float((h+g-1.).abs().max())<1e-5 and h.min()>=-1e-6 and h.max()<=1.+1e-6
    mass=(1.-h)*p;shape=h*p-sp
    base=r-p
    defect=float((base+mass+shape-v).abs().max())
    assert defect<1e-5
    assert float((sp-h*p+shape).abs().max())<1e-9
    parts=dict(Mass=base+mass,Shape=base+shape,Bare=base,Exact=v)
    info=dict(minh=float(h.min()),maxh=float(h.max()),mass_err=float((h+g-1).abs().max()),
        identity=defect,rel=rel,iterations=nit,time=elapsed,
        vs128=float((step.double()-v.clamp(-12,12)).abs().mean()),n=int(m.sum()),
        h=float(h.mean()),motion=float(p.abs().mean()),N=float(mass.abs().mean()),D=float(shape.abs().mean()))
    return c,parts,info,dict(p=p,h=h,N=mass,D=shape,m=m,d=d,base=base)
def render(c,t):
    return (c.double()+.001*t.clamp(-12.,12.)).float()
def maker(n,trip,w,src,u,v,b):
    motion,orig,obs=origin(n,src)
    c,steps,info,latent=parts(w,motion,obs,orig)
    out={};trace=dict(smoke=info,split=H.P,original=sha(src/'stereo-C/verified.json'))
    for t,dx in steps.items():
        zz=render(c,dx)
        info0=dict(atcap=int((abs(dx)>12.).sum()),step=float(dx.abs().mean()),
            change=float((1000.*(zz-T(orig['z']))).abs().mean()),N=int(t in ('Mass','Exact')),D=int(t in ('Shape','Exact')))
        state=dict(orig,z=k.arr(zz))
        assert state['target'] is orig['target'] and state['mask'] is orig['mask']
        trace[t]=dict(params=info0,digest=B.sig(state))
        out[t]=(state,info0)
    print('SPLIT',n,info,flush=True)
    return out,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R56B',P,TAGS,maker,'C observes and supplies graph, y and T. Factor low-coverage displacement and anchor-relative deformation in the exact linear solution. Matched clamp. No selection.','56limitB',2800000000)
