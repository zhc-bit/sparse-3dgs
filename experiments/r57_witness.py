"""R57B. Exchange roles of the three source cameras. Two measure a point,
the third tests a source patch. Receive only at a ray missing a cycle.
"""
from pathlib import Path
import sys,torch,numpy as np
from itertools import permutations
from experiments import r34_photo as G
from r54_phase import refine
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r53_build import A,PIN
P=sha(Path(__file__).resolve());TAGS=['Witness','Transfer','Matched','WriteS']
def stereo(w,K,im,z,b):
    bank={(i,j):G.sweep(0,w,K,im,z,i,j,49,7) for i,j in permutations(range(3),2)}
    for i,j in bank:G.cycle(z,bank,i,j)
    data=G.stack_33(w,bank)
    assert torch.equal(data['cycle'],T(b['d'])) and torch.equal(data['cycle_valid'],T(b['valid']).bool())
    return bank
def check(w,z,K,im,i,j,pid,d):
    # Score the source patch exactly at its measured shift, with staggered folds.
    h,b=z.shape[1:];uv=G.uvgrid(h,b)
    L,a=G.grid_33(w,K,z,i,j)
    phot=G.sample(im[i],(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2])
    grey=phot@T([.299,.587,.114]);right=im[j]@T([.299,.587,.114])
    r=torch.arange(-3,4,device=z.device);dy,dx=torch.meshgrid(r,r,indexing='ij')
    ok=[];val=[]
    if not pid.numel():return pid.bool(),pid.float()
    for ids in pid.split(16384):
        y=ids[:,None]//b+dy.flatten();x=ids[:,None]%b+dx.flatten()
        inside=(x>=0)&(x<b)&(y>=0)&(y<h)
        y=y.clamp(0,h-1);x=x.clamp(0,b-1)
        co,t=G.position((L[y,x],a),z[i,y,x]+.001*d.flatten()[ids,None])
        good=inside&(co>=1.).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(t>.15)
        a0=grey[y,x];a1=G.sample(right,co)
        odds=((x+y)%2).bool()
        g=torch.stack([good&odds,good&~odds]).float();s=g.sum(-1)
        def avg(q):return (q*g).sum(-1)/s.clamp_min(1.)
        u=avg(a0);v=avg(a1)
        aa=(avg(a0*a0)-u*u).clamp_min(0.)
        bb=(avg(a1*a1)-v*v).clamp_min(0.)
        corr=(avg(a0*a1)-u*v)/((aa+.000081)*(bb+.000081)).sqrt()
        cost=1.-corr.clamp(-1.,1.)+.18*(u-v).abs().clamp_max(.3)
        value=cost.mean(0)
        ok.append(good[:,24]&(s.amin(0)>=.275*49)&(value<.32)&(cost[1]<.38))
        val.append(value)
    return torch.cat(ok),torch.cat(val)
def evidence(n,w,K,im,z,b):
    bank=stereo(w,K,im,z,b);h,width=z.shape[1:]
    uv=G.uvgrid(h,width);m=T(b['valid']).bool();old=T(b['d'])
    delta=torch.zeros_like(old);pool=torch.zeros_like(m);accept=pool.clone()
    per=[];log=[]
    for j in range(3):
        loc=[];values=[];passed=[];anchors=[]
        for i,p in permutations([s for s in range(3) if s!=j]):
            a=bank[i,p];d=a['d']
            q,t=G.transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i]+d*.001)
            x,y=q.round().long().unbind(-1)
            on=a['cycle']&(x>=0)&(x<width)&(y>=0)&(y<h)&(t>.15)
            ids=y.clamp(0,h-1)*width+x.clamp(0,width-1)
            r=(t-z[j].flatten()[ids])*1000.
            good=on&~m[j].flatten()[ids]&(r.abs()<=12.)
            ix=good.flatten().nonzero().flatten()
            valid,raw=check(w,z,K,im,i,j,ix,d)
            loc.append(ids.flatten()[ix]);values.append(r.flatten()[ix]);passed.append(valid)
            anchors.append(ix+i*width*h)
            log.append(dict(origin=i,partner=p,to=j,cycle=int(a['cycle'].sum()),on=int(on.sum()),
                eligible=len(ix),check=int(valid.sum()),score=float(raw.mean()) if len(raw) else 0.))
        ids=torch.cat(loc);val=torch.cat(values);yes=torch.cat(passed);donor=torch.cat(anchors)
        # Stable lexicographic sort by receiver, then nearest depth, then donor order.
        order=torch.argsort(val,stable=True)
        order=order[torch.argsort(ids[order],stable=True)]
        key=ids[order];first=torch.ones_like(key,dtype=torch.bool)
        first[1:]=key[1:]!=key[:-1]
        take=order[first];recv=ids[take]
        delta[j].view(-1)[recv]=val[take];pool[j].view(-1)[recv]=True
        accept[j].view(-1)[recv]=yes[take]
        per.append(dict(view=j,size=len(ids),pool=len(take),kept=int(yes[take].sum()),recv=k.rawsha(k.arr(recv)),
            donors=k.rawsha(k.arr(donor[take])),witness=k.rawsha(k.arr(yes[take]))))
    assert not (m&pool).any() and not (accept&~pool).any()
    rand=torch.zeros_like(pool)
    for j in range(3):
        v=pool[j].flatten().nonzero().flatten()
        rng=torch.Generator(device=z.device).manual_seed(570007+n*10+j)
        sample=v[torch.randperm(len(v),device=z.device,generator=rng)[:int(accept[j].sum())]]
        rand[j].view(-1)[sample]=True
    assert torch.equal(rand.sum((1,2)),accept.sum((1,2)))
    obs={}
    for t,a in zip(TAGS[:3],[accept,pool,rand]):
        x=torch.where(a,delta,old)
        assert torch.equal(x[m],old[m])
        obs[t]=dict(cycle=x,cycle_valid=m|a)
    return obs,dict(counts=per,pairs=log)
def maker(n,trip,w,src,u,v,b):
    K,_,imgs,_=trip;z=T(u['z'])
    start=A.N.sync();obs,details=evidence(n,w,T(K),T(np.stack(imgs))/255.,z,b);elapsed=A.N.sync()-start
    out,trace=refine(n,w,u,b,obs)
    z0,state=out['Witness']
    out['WriteS']=(dict(v,z=z0['z']),dict(state))
    assert all(l['lost']==0 and l['change']==0. for _,l in out.values())
    assert np.array_equal(out['WriteS'][0]['z'],z0['z'])
    trace.update(evidence=details,search_s=elapsed,old=sha(src/'stereo-U70/verified.json'),seed=570007+n*10)
    print('WITNESS',n,[(t,q['add']) for t,(_,q) in out.items()],elapsed,flush=True)
    return out,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R57B',P,TAGS,maker,'Project pair cycles at absolute depth into missing rays of third source. Validate patch at fractional projection. All, equal count and S-only controls.','57limitB',2800000000)
