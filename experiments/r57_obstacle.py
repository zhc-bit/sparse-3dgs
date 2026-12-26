"""R57A. A frozen visibility obstacle in the position solver's metric.
Read only real source measurements. Distances in mm after calibration.
"""
from pathlib import Path
import sys,torch
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r53_build import A,PIN
import r55_influence as H
P=sha(Path(__file__).resolve());TAGS=['OneSide','Point','TwoSide','Equal']
def frames(w,dtype=torch.float64):
    K=T(w['K'],dtype);E=T(w['E'],dtype)
    v,u=torch.meshgrid(torch.arange(504,device=K.device),torch.arange(672,device=K.device),indexing='ij')
    pix=torch.stack((u,v,torch.ones_like(u)),-1).to(dtype)
    pairs=[]
    for i in range(3):
        rot=E[i,:3,:3];t=E[i,:3,3]
        dirs=pix@torch.linalg.inv(K[i]).T@rot
        center=-1000.*t@rot
        x=dirs@rot.T
        assert float((x[...,2]-1).abs().max())<1e-5
        for j in range(3):
            if j==i:continue
            r=E[j,:3,:3].T
            pairs.append((i,j,dirs@r,center@r+1000.*E[j,:3,3],K[j]))
    return pairs
def project(z,frame):
    i,j,d,c,K=frame
    xyz=d*z[i,...,None]+c
    dep=xyz[...,2]
    uv=(xyz@K.T)[...,:2]/dep[...,None].clamp_min(1.e-5)
    return uv,dep,d[...,2]
def support(t,m,uv):
    u,v=uv.floor().long().unbind(-1)
    inside=(u>=0)&(v>=0)&(u<671)&(v<503)
    ix=u.clamp(0,670)+672*v.clamp(0,502)
    indices=ix[...,None]+ix.new_tensor([0,1,672,673])
    valid=m.flatten()[indices];y=t.flatten()[indices]
    low=torch.where(valid,y,torch.inf).amin(-1)
    high=torch.where(valid,y,-torch.inf).amax(-1)
    ok=inside&(valid.sum(-1)>=3)&(high-low<=2.5)
    return ok,low-1.,high+1.
def bounds(fr,z,t,m):
    lower=torch.zeros_like(z);upper=lower.clone()
    obs=torch.zeros_like(m);front=obs.clone();behind=obs.clone();records=[]
    for f in fr:
        i,j=f[:2];uv,dep,slope=project(z,f)
        good,l,h=support(t[j],m[j],uv)
        ok=good&~m[i]&(slope>.5)&(dep>10)
        lo=(l-dep)/slope.clamp_min(.5);hi=(h-dep)/slope.clamp_min(.5)
        a=ok&(lo>0)&(lo<=12.)
        b=ok&(hi<0)&(hi>=-12.)
        lower[i]=torch.maximum(lower[i],torch.where(a,lo,0.))
        upper[i]=torch.minimum(upper[i],torch.where(b,hi,0.))
        obs[i]|=ok;front[i]|=a;behind[i]|=b
        records.append((ok,a,b,uv,lo,hi))
    return lower,upper,records,dict(possible=int(obs.sum()),front=int(front.sum()),back=int(behind.sum()),
        conflict=int((front&behind).sum()),unmeasured=int((~m).sum()))
def obstacle(edge,read,lo,hi):
    # Four-neighbour stencil, including both directed presentations of an edge.
    assert (hi>=lo).all()
    diag=.004+read.double();links=[]
    for ax,g in edge:
        a=g.double()*1.5;b=a.roll(-1,ax)
        assert not a.select(ax,0).any()
        diag+=a+b;links.append((ax,a,b))
    def free(x):
        y=torch.zeros_like(x)
        for ax,a,b in links:
            y+=a*x.roll(1,ax)+b*x.roll(-1,ax)
        return y/diag
    clip=lambda a:torch.maximum(lo,torch.minimum(hi,a))
    x=clip(torch.zeros_like(lo))
    v,u=torch.meshgrid(torch.arange(504,device=x.device),torch.arange(672,device=x.device),indexing='ij')
    red=((u+v)%2==0)[None]
    def energy(q):return float((q*diag*(q-free(q))).sum())
    start=energy(x);res=1.e12
    for it in range(1,1025):
        for black in (red,~red):
            x=torch.where(black,clip(x+1.7*(free(x)-x)),x)
        if it%32==0:
            res=float((x-clip(free(x))).abs().max())
            if res<1.e-6:break
    end=energy(x)
    assert res<1.e-5 and end<=start+1.e-6 and x.isfinite().all(),(res,start,end)
    return x,dict(iterations=it,residual=res,before=start,after=end)
def equal(shift,cap):
    s=lambda q:q.sum((1,2),keepdim=True)
    goal=s(shift);lo=goal*0.;hi=lo+24.
    for _ in range(48):
        mid=.5*(lo+hi);small=s(torch.minimum(cap,mid))<goal
        lo=torch.where(small,mid,lo);hi=torch.where(small,hi,mid)
    y=torch.minimum(cap,hi)
    err=float((s(y)-goal).abs().max());assert err<.0001
    return y,err
def maker(n,trip,w,src,u,v,b):
    c=T(u['z']);z=T(v['z']).double()*1000.
    read=T(b['valid']).bool();step,tr=solve(w,u,T(b['d']),read)
    assert torch.equal(c+.001*step,T(v['z']))
    t=T(v['target']).double();m=T(v['mask']).bool()
    assert t.shape==m.shape==z.shape and t[m].min()>10
    assert torch.equal(m,T(w['keep']).bool()|read)
    fr=frames(w);l,r,recs,info=bounds(fr,z,t,m)
    neg=torch.where(m,0.,-12.-step.double());pos=torch.where(m,0.,12.-step.double())
    lo=torch.minimum(l,pos);hi=torch.maximum(r,neg)
    edges=H.stencil(w,c)
    a,chk=obstacle(edges,read,lo,pos)
    both=(l>0)&(r<0)
    left=torch.where(both,0.,torch.where(l>0,lo,neg))
    right=torch.where(both,0.,torch.where(r<0,hi,pos))
    y,chk2=obstacle(edges,read,left,right)
    f,err=equal(a,pos);shift=[a,lo,y,f]
    info.update(capped=int((l>pos).sum()),negcap=int((r<neg).sum()))
    out={};trace=dict(original=tr,source=sha(src/'stereo-U70/verified.json'),solver=H.P,inputs=info,one=chk,two=chk2,flat=err)
    for tag,dx in zip(TAGS,shift):
        assert torch.equal(dx[m],torch.zeros_like(dx[m])) and (dx<=pos).all() and (dx>=neg).all()
        zz=(T(v['z']).double()+dx*.001).float()
        assert torch.equal(zz[m],T(v['z'])[m])
        znext=zz.double()*1000.;after=(znext-z).abs()
        _,_,new,after_info=bounds(fr,znext,t,m)
        num=dict(count=0,rechecked=0,resolved=0,created=0,outside=0,stale=0)
        for old,post in zip(recs,new):
            ok,pre,_,uv,_,_=old;ok2,postf,_,uv2,dd,_=post
            num['count']+=int(pre.sum());num['rechecked']+=int((pre&ok2).sum())
            num['resolved']+=int((pre&ok2&(dd<=1.e-4)).sum())
            num['created']+=int((~pre&postf&(dd>1.e-4)).sum())
            num['outside']+=int((pre&ok2&(dd>12.)).sum())
            num['stale']+=int((pre&(uv.floor()!=uv2.floor()).any(-1)).sum())
        stats=dict(**info,**num,avg=float(dx.abs().mean()),actual=float(after.mean()),positive=float(dx.mean()),
            touched=int((after>1.e-4).sum()),maxabs=float(dx.abs().max()),afterfront=after_info['front'])
        data=dict(v,z=k.arr(zz));out[tag]=(data,stats)
        trace[tag]=dict(metrics=stats,hash=B.sig(data),shift=k.rawsha(k.arr(dx)),post=after_info)
    print('OBSTACLE',n,info,chk,chk2,flush=True)
    return out,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R57A',P,TAGS,maker,'Frozen projected real front interval. One-sided obstacle with the S metric, direct vs symmetric vs equal-motion controls. Protect all T sites.','57limitA',2800000000)
