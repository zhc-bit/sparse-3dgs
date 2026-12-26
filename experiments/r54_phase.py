"""R54A. Keep a single axial proposal per surfel and integrate phase-resolved
evidence in each raw view. Compare to pooling the same four RGB samples first.
No reference images or target geometry. Development stage only.
"""
import sys,torch,numpy as np
from pathlib import Path
from itertools import permutations
from experiments import r34_photo as H,r33_challenge as M
from r53_diffuse import build,k,A,B,T,sha
P=sha(Path(__file__).resolve());TAGS=['Phase','Area']
def verdict(w,z,i,j,uv,x,fold):
    h,b=z.shape[-2:];a,r=fold.unbind();C=.5*(a+r)
    x0,i0,_=H.choose(a,x);x1,_,_=H.choose(r,x)
    d,idx,v=H.choose(C,x)
    alt=torch.where(abs(x[:,None,None]-x[idx])>=2.,C,3.).amin(0)
    q,t=H.transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i]+d*.001)
    visible=(q>=1.).all(-1)&(q<T([b-2,h-2])).all(-1)&(t>.15)
    gap=(t-H.sample(z[j],q))*1000.
    valid=visible&(abs(d)<11.9)&(v<.32)&(alt-v>.04)&(gap.abs()<15.)
    folded=valid&(abs(x0-x1)<=1.)&(H.gather(r,i0)<.38)
    return dict(q=q,t=t,d=d,folded=folded,gap=gap,score=v,uniqueness=alt-v)
def integrate(w,K,im,z,i,j,points):
    uv=H.uvgrid(*z.shape[-2:]);e=T(w['E']);ki=torch.linalg.inv(T(w['K'][i])).T
    channel=T([.299,.587,.114]);right=im[j]@channel
    y=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([y,1.-y])
    x=torch.linspace(-12,12,49,device=z.device)
    rays=[];left=[]
    off=(-e[i,:3,3]@e[i,:3,:3]@e[j,:3,:3].T+e[j,:3,3])@K[j].T
    for dx,dy in points:
        v=uv+T([dx,dy,0.])
        L=(v@ki@e[i,:3,:3])@e[j,:3,:3].T@K[j].T
        rays.append((L,off))
        left.append(H.sample(im[i],(v@ki@K[i].T)[...,:2])@channel)
    avgL=torch.stack(left).mean(0);rows={k:[] for k in TAGS}
    for dt in x.split(6):
        depth=z[i]+.001*dt[:,None,None]
        colors=[];oks=[]
        for p in rays:
            co,h=H.position(p,depth)
            colors.append(H.sample(right,co))
            oks.append((co>=1).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(h>.15))
        ok=torch.stack(oks).all(0)
        res=[H.cost(l,r,ok,fold,7) for l,r in zip(left,colors)]
        rows['Phase'].append(torch.stack(res).mean(0))
        rows['Area'].append(H.cost(avgL,torch.stack(colors).mean(0),ok,fold,7))
    return {t:verdict(w,z,i,j,uv,x,torch.cat(c,1)) for t,c in rows.items()}
def fused(bank,w,z):
    for i,j in bank:M.cycle(z,bank,i,j)
    out=[]
    for i in range(3):
        a,b=[bank[i,j] for j in range(3) if i!=j]
        x,y=a['cycle'],b['cycle']
        ok=(x|y)&~(x&y&((a['d']-b['d']).abs()>1.75))
        val=(x*a['d']+y*b['d'])/(x.float()+y.float()).clamp_min(1.)
        out.append((torch.where(ok,val,0.),ok))
    d,valid=map(torch.stack,zip(*out))
    return dict(cycle=d,cycle_valid=valid)
def raw(n,trip,w,u,b):
    K0,E,img,_=trip;im=T(np.stack(img))/255.;K=T(K0);z=T(u['z'])
    points=[(i,j) for i in [-.25,.25] for j in [-.25,.25]]
    custom={t:{} for t in TAGS}
    tic=A.N.sync();ref=k.measure39(0,w,K,im,z)
    assert torch.equal(ref['cycle_valid'],T(b['valid']).bool()) and torch.equal(ref['cycle'],T(b['d']))
    center={}
    for i,j in permutations(range(3),2):
        test=integrate(w,K,im,z,i,j,[(0.,0.)])
        for a in test.values():
            key=f'e{i}{j}_'
            assert torch.equal(a['d'],T(b[key+'d'])) and torch.equal(a['folded'],T(b[key+'folded']).bool())
        center[i,j]=test['Phase']
    central=fused(center,w,z)
    assert all(torch.equal(central[t],ref[t]) for t in central)
    print('CHECK',n,int(ref['cycle_valid'].sum()),round(A.N.sync()-tic,3),flush=True)
    tic=A.N.sync()
    for i,j in permutations(range(3),2):
        cells=integrate(w,K,im,z,i,j,points)
        for t in TAGS:custom[t][i,j]=cells[t]
    out={t:fused(g,w,z) for t,g in custom.items()}
    print('PHASE',n,*[int(a['cycle_valid'].sum()) for a in out.values()],round(A.N.sync()-tic,3),flush=True)
    return out
def refine(n,w,u,b,obs):
    res={};trace={};valid=T(b['valid']).bool();base=T(b['d'])
    for t,p in obs.items():
        tr=[];z,y,m,counts=k.refine39(0,w,u,p,tr)
        a=p['cycle_valid'];d=p['cycle'];joint=a&valid
        vals=dict(n=int(a.sum()),both=int(joint.sum()),add=int((a&~valid).sum()),lost=int((~a&valid).sum()),
                  change=float(abs(d-base)[joint].mean()),mean=float(d[a].abs().mean()),clash=counts['disagree'])
        res[t]=(dict(z=k.arr(z),target=k.arr(y),mask=k.arr(m)),vals)
        trace[t]=dict(counts=counts,trace=tr,depth=k.rawsha(k.arr(d)),support=k.rawsha(k.arr(a)))
    return res,trace
def maker(n,trip,w,src,u,v,b):
    return refine(n,w,u,b,raw(n,trip,w,u,b))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R54A1',P,TAGS,maker,'4 subrays in an axial footprint. Integrate matching cost vs average color. Same U70, 49 hypotheses, cycle, S, T and field.','54limitA',1320000000)
