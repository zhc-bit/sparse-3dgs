"""Scalar oracle for 34G, independent of CUDA, cameras, and benchmarks."""
import math
import numpy as np

def intervals(alpha,low,high):
    t=1.
    for a in alpha:
        old=t
        if a>=1./255. and t*(1.-a)<.0001:break
        if a>=1./255.:t*=1.-a
        yield (float(old>.5 and t<=.5) if low==high else
               max(0.,min(1.-t,high)-max(1.-old,low))/(high-low))
def check(trials=480,seed=34081):
    rng=np.random.default_rng(seed)
    a=rng.uniform(0,.86,(trials,48))
    a[:3,:]=0.;a[1,0]=.5;a[2,0]=.25;a[2,1]=1./3.
    a[3,:]=.859;a[4,:]=.001
    a[5]=np.linspace(.002,.02,48);a[6:,3::5]=.003
    err=0.;rejected=0;num=0;pivots=0;uncovered=0
    for row in a:
        c=1.
        total=0.
        for v in row:
            if v<1./255.:continue
            if c*(1.-v)<.0001:rejected+=1;break
            total+=c*v;c*=1.-v
        for low,high in [(0.,1.),(.1,.4),(.25,.75),(.5,.5),(.49, .51)]:
            q=list(intervals(row,low,high))
            ref=float(c<=.5) if high==low else np.clip((total-low)/(high-low),0.,1.)
            err=max(err,abs(float(ref)-sum(q)))
            if low==high:
                pivots+=int(bool(ref));uncovered+=int(not ref)
                if ref:assert q.count(1.)==1
            assert min(q,default=0.)>=0. and sum(q)<1.+1.e-10
            num+=1
    assert err<3.e-12 and min(rejected,uncovered,pivots)>0,(err,rejected,uncovered,pivots)
    # Fixed tangent plane and alternative screen fallback. Vectors are not unit length.
    d=rng.normal(size=(trials,3));v=rng.normal(size=(trials,3));u=rng.normal(size=(trials,3))
    x=rng.normal(size=(trials,3));o=rng.normal(size=(trials,3))
    center=rng.normal(size=(trials,3));center/=np.linalg.norm(center,axis=1,keepdims=True)
    dot=lambda a,b:(a*b).sum(1)
    den=dot(d,v);q=abs(den)>.12
    e=.0001
    errors=[]
    for f,j in [(lambda z:dot(d,z-o)/den,dot(d,u)/den),(lambda z:dot(center,z-o),dot(center,u))]:
        fd=(f(x+e*u)-f(x-e*u))/(2*e)
        delta=float(abs(j-fd)[q].max());assert delta<1.e-8;errors.append(delta)
    # Independent finite difference of the pulled-back scalar least-squares system.
    j=dot(d,u)[q]/den[q];w=rng.uniform(0.,1.,len(j));target=rng.normal(size=len(j))
    ix=rng.integers(0,37,len(j));y=rng.normal(size=37);r=rng.normal(size=37)
    h=np.bincount(ix,w*j*j,minlength=len(y));b=np.bincount(ix,w*j*target,minlength=len(y))
    L=lambda z:.5*np.sum(w*(j*z[ix]-target)**2)
    fd=(L(y+e*r)-L(y-e*r))/(2*e)
    normal_error=abs(np.dot(h*y-b,r)-fd)/max(1.,abs(fd))
    assert normal_error<1.e-8
    return dict(rows=num,conservation=err,late=rejected,pivots=pivots,uncovered=uncovered,
        derivatives=errors,normal_error=float(normal_error))
if __name__=='__main__':print(check())