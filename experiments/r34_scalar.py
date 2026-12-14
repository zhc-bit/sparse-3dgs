"""R34W independent calculus tests for ordered, thresholded compositing.
All synthetic branch choices are held fixed locally. Skipped and terminating samples
are included in these tests. Run with Python and numpy, no data or CUDA needed.
"""
import numpy as np

def scalar(g,z,opacity,goal,mode):
    target=goal
    if target<=0:return np.zeros(2)
    tr=1.;c=0.
    for h,d,a in zip(g,z,opacity):
        alpha=a*h
        if alpha<1./255:continue
        if tr*(1.-alpha)<1.e-4:break
        x=(d-target)/2.5
        event=[x,float(abs(x)<=1.),min(1.,.5*abs(x))][mode]
        c+=tr*alpha*event
        tr*=1.-alpha
    if mode==0:
        q=c/max(1.-tr,1.e-6)
        loss=.5*q*q if abs(q)<=1. else abs(q)-.5
    elif mode==1:loss=np.log(1.01/(.01+c))
    else:loss=c+tr
    return np.array([loss,1.-tr])

def inputs():
    rng=np.random.default_rng(34913)
    h=rng.uniform(.01,.99,(72,18)).astype('f4')
    a=rng.uniform(.05,.84,h.shape).astype('f4')
    h[::3,::3]=1.e-4
    h[1::4]=.99;a[1::4]=.8
    h[-1]=1.e-4
    y=np.full(len(h),700.,dtype='f4');y[0]=0
    z=(700.+rng.uniform(-12.,12.,h.shape)).astype('f4')
    return h,z,a,y

def check():
    g,z,a,y=inputs()
    g,z,a,y=map(lambda v:v.astype('f8'),(g,z,a,y))
    rows=[]
    for mode in range(3):
        value=[];jac=[]
        for u,v,t,b in zip(g,z,a,y):
            value.append(scalar(u,v,t,b,mode))
            I=np.eye(len(t))*1.e-6
            slope=[(scalar(u,v,t+p,b,mode)[0]-scalar(u,v,t-p,b,mode)[0])/2.e-6 for p in I]
            jac.append(slope)
        assert np.isfinite(jac).all() and np.isfinite(value).all()
        assert np.max(np.abs(jac[-1]))==0. and np.max(np.abs(jac[0]))==0.
        assert np.max(np.abs(jac[1][7:]))==0.
        rows.append((np.stack(value),np.stack(jac)))
    return rows
if __name__=='__main__':
    for i,(loss,jac) in enumerate(check()):print('CPU',i,len(loss),jac.size,float(loss[:,0].mean()),float(np.max(abs(jac))))