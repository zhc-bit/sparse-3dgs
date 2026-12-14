"""R34D. Exact minimizer of a diagonal quadratic surrogate at a fixed number of supports.
The binary support variable is shared by both optical scales. This file is CPU-testable.
"""
import itertools
import numpy as np
def diagonal(x,g,d,prior,lam):
    # Objective 0.5 * d (v-x)^2 + g(v-x) + 0.5*lam*||v_a - prior*v_s||^2.
    y=d*x-g
    a=((y[:2]+lam*prior)/(d[:2]+lam)).clip(0.,.86)
    # Twice the gain of each optimal active coefficient pair over switching it off.
    gain=(2.*y[2]-d[2]+(2.*(y[:2]+lam*prior)*a-(d[:2]+lam)*a**2-lam*prior**2).sum(0))
    return a,gain
def test_bounds(trials=96):
    rng=np.random.default_rng(34041)
    eps=1.e-6;total=0;worst=-1.;fd=diff=0.;maxopt=0.
    prior=np.array([[.24],[.86]])
    for _ in range(trials):
        n=8;K=rng.integers(2,7);lam=1.
        M=rng.normal(size=(23,n*3));M[rng.random(M.shape)<.64]=0.
        v=rng.normal(size=23)
        x=rng.random((3,n));x[2]=x[2]>.5;x[:2]*=.86*x[2]
        def loss(x):return .5*(np.maximum(M@x.ravel()-v,0.)**2).sum()
        g=(M.T@np.maximum(M@x.ravel()-v,0.)).reshape(3,n)
        d=(abs(M).T@abs(M).sum(1)).reshape(3,n)+1.e-6
        t=rng.normal(size=(3,n));f=(loss(x+eps*t)-loss(x-eps*t))/(2*eps)
        fd=max(fd,abs(f-np.sum(g*t)))
        alpha,value=diagonal(x,g,d,prior,lam)
        def check(active):
            u=np.zeros((3,n));u[2,active]=1.
            z=(d[:2]*x[:2]-g[:2]+lam*prior)/(d[:2]+lam)
            u[:2]=u[2]*np.minimum(.86,np.maximum(0.,z))
            step=u-x
            cap=loss(x)+(g*step+.5*d*step**2).sum()
            reg=.5*lam*((u[:2]-prior*u[2])**2).sum()
            return cap+reg,loss(u)-cap
        ids=np.argsort(-value,kind='stable')[:K]
        candidate=check(ids)[0]
        best=1.e10
        for sel in itertools.combinations(range(n),K):
            a,b=check(list(sel));worst=max(worst,b)
            best=min(a,best);total+=1
        maxopt=max(maxopt,abs(candidate-best))
        assert np.all(alpha>=0.) and np.max(alpha)<=.86
    assert maxopt<1.e-9 and fd<2.e-7 and worst<1.e-9
    return dict(trials=trials,assignments=total,largest_excess=worst,max_grad_error=fd,optimality=maxopt)
if __name__=='__main__':print(test_bounds())
