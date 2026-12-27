"""58B. Choose an image support by the spatial reach of one position force.
No depth truth or view evaluation. The original 7x7 observations are frozen.
"""
from pathlib import Path
from itertools import permutations,product
import sys,torch,numpy as np
from torch.nn import functional as F
from experiments import r33_refit as Q
from r54_phase import H,verdict,fused,refine
from r58_exchange import extra,baseline,stereo
from r53_diffuse import build,k,A,B,T,sha
P=sha(Path(__file__).resolve());TAGS=['Footprint','Geometry','Opposite']
OFF=[(0,0)]+[d for d in product([-1,0,1],repeat=2) if d!=(0,0)]
def locate(w,z,m):
    W={}
    for ax,l,r in Q.coeff32(T(w['rgb']).permute(0,3,1,2)/255.,z,1,False):
        W[(-1,0) if ax==1 else (0,-1)]=1.5*l
        W[(1,0) if ax==1 else (0,1)]=1.5*r
    D=.004+m.float()+sum(W.values())
    # v[o,p] is the finite order expansion of H^-1[p+o,p].
    def shift(x,y,t):return x.roll((-y,-t),(1,2))
    v={(0,0):1./D}
    for i in range(1,7):
        g={}
        for y in range(-i,i+1):
            for t in range(-i+abs(y),i-abs(y)+1):
                val=sum(shift(a,y,t)*v[y+r,t+s] for (r,s),a in W.items() if (y+r,t+s) in v)
                g[y,t]=(val+float(y==0 and t==0))/shift(D,y,t)
        v=g
    # Verify all distances at a fixed impulse by direct image propagation.
    rhs=torch.zeros_like(z);rhs[:,252,336]=1.;probe=rhs/D
    for _ in range(6):
        probe=(rhs+sum(a*shift(probe,r,s) for (r,s),a in W.items()))/D
    defect=torch.stack([abs(x[:,252,336]-probe[:,252+y,336+t]) for (y,t),x in v.items()]).max()
    assert defect<2.e-6
    values=torch.stack([sum(v[y+r,t+s] for r,s in product(range(-2,3),repeat=2)) for y,t in OFF])
    assert values.isfinite().all() and values.min()>0
    index=values.argmax(0)
    index[:,:3]=0;index[:,-3:]=0;index[:,:,:3]=0;index[:,:,-3:]=0
    return index,dict(shift=int((index!=0).sum()),delta=float((values.max(0).values-values[0]).mean()),defect=float(defect))
def costs(a,b,ok,fold):
    u=ok.float()[None]*fold[:,None]
    pool=lambda t:F.avg_pool2d(t,5,1,2,count_include_pad=True)
    v=pool(u);den=v.clamp_min(.01)
    moment=lambda q:pool(q*u)/den
    l=moment(a);r=moment(b)
    x=(moment(a*a)-l*l).clamp_min(0.);y=(moment(b*b)-r*r).clamp_min(0.)
    corr=(moment(a*b)-l*r)/torch.sqrt((x+.000081)*(y+.000081))
    value=1.-corr.clamp(-1.,1.)+.18*(l-r).abs().clamp_max(.3)
    return torch.where(v>=.275,value,2.5)
def sweep(w,K,im,z,i,j,loc):
    h,b=z.shape[1:];uv=H.uvgrid(h,b)
    lum=H.sample(im[i],(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2])@T([.299,.587,.114])
    right=im[j]@T([.299,.587,.114])
    fold=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([fold,1.-fold])
    grid=H.grid_33(w,K,z,i,j);x=torch.linspace(-12,12,49,device=z.device)
    c={t:[] for t in loc}
    for dt in x.split(6):
        co,v=H.position(grid,z[i]+.001*dt[:,None,None])
        ok=(co>=1).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(v>.15)
        color=H.sample(right,co);f=costs(lum,color,ok,fold)
        if not c['Fine']:assert torch.equal(torch.where(ok[None],f,2.5),H.cost(lum,color,ok,fold,5))
        for t,ix in loc.items():
            g=f.flatten(2).gather(2,ix[i].flatten()[None,None].expand(2,len(dt),-1)).view_as(f)
            c[t].append(torch.where(ok[None],g,2.5))
    return {t:verdict(w,z,i,j,uv,x,torch.cat(l,1)) for t,l in c.items()}
def collect(n,trip,w,u,b):
    K,_,imgs,_=trip;K=T(K);im=T(np.stack(imgs))/255.;z=T(u['z'])
    m=T(b['valid']).bool()
    stereo(w,K,im,z,b)
    ref=baseline(n,w,K,im,u,z,b)
    a,di=locate(w,z,m);g,dg=locate(w,z,torch.zeros_like(m))
    h,l=z.shape[1:];idx=torch.arange(h*l,device=z.device).reshape(h,l).expand_as(z)
    offsets=torch.tensor([y*l+x for y,x in OFF],device=z.device)
    loc=dict(Footprint=idx+offsets[a],Geometry=idx+offsets[g],Opposite=idx-offsets[a],Fine=idx)
    bank={t:{} for t in loc}
    for i,j in permutations(range(3),2):
        for t,value in sweep(w,K,im,z,i,j,loc).items():bank[t][i,j]=value
    values={t:extra(fused(q,w,z),b) for t,q in bank.items()}
    center=values.pop('Fine')
    assert all(torch.equal(center[t],ref['Fine'][t]) for t in center)
    return values,dict(anchored=di,geometry=dg,different=int((a!=g).sum()),used=int(((a!=0)&~m).sum())),ref
def maker(n,trip,w,src,u,v,b):
    y,details,_=collect(n,trip,w,u,b)
    out,trace=refine(n,w,u,b,y)
    assert all(x['lost']==0 and x['change']==0. for _,x in out.values())
    trace.update(windows=details)
    print('WINDOW',n,details,flush=True)
    return out,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R58B',P,TAGS,maker,'Select the 5x5 readout support from the local influence of the same U70 precision graph before matching. Compare no read anchors, reflected offsets and fixed center.','58limitB',2100000000)
