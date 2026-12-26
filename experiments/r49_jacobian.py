"""Synthetic metric tests. Includes off-axis principal point, centre-aware
native/work scaling, anisotropic residual and pure rotation (no scale gain).
"""
import numpy as np
def test():
    rng=np.random.default_rng(490023);n=50000
    X=rng.uniform([0.,0.],[1599.,1199.],(n,2))
    K=np.array([[1430.,0,775.1],[0,1461.,634.26],[0,0,1.]])
    Kt=np.array([[1502.,0,845.42],[0,1407.,613.07],[0,0,1.]])
    phi=.103
    R=np.array([[np.cos(phi),0.,np.sin(phi)],[0.,1.,0.],[-np.sin(phi),0.,np.cos(phi)]])
    t=np.array([-.105,.007,.028])
    source=(np.c_[X,np.ones(n)]@np.linalg.inv(K).T)
    z=rng.uniform(.35,2,(n,1));eps=1e-6
    def value(Kt,t=t):
        D=source@R.T@Kt.T;u=t@Kt.T;f=lambda v:(D*v+u)[:,:2]/(D*v+u)[:,2:]
        q=f(z);den=(D*z+u)[:,2:]
        J=(D[:,:2]*u[2]-D[:,2:]*u[:2])/den**2
        return D,f,q,J,den
    D,f,q,J,den=value(Kt)
    grad=(f(z+eps)-f(z-eps))/(2*eps);err=float(np.max(np.abs(grad-J)))
    assert err<2.e-6
    # Analytic displacement in metres for a signed .75px displacement.
    mag=np.linalg.norm(J,axis=1,keepdims=True);checks=[]
    for r in (-.75,.75):
        dz=r*den/(mag*den-r*D[:,2:])
        checks.append(float(np.max(np.abs((f(z+dz)-q)-r*J/mag))))
    assert max(checks)<1e-8
    S=np.array([[.42,0,-.29],[0,.42,-.29],[0,0,1.]])
    X0=((X+.5)*.42-.5)
    assert np.max(np.abs(np.c_[X0,np.ones(n)]@np.linalg.inv(S@K).T-source))<1e-12
    _,_,q1,J1,_=value(S@Kt)
    rescale=float(np.max(abs((q+.5)*.42-.5-q1)))
    assert rescale<1e-10 and np.max(abs(J1-.42*J))<1e-10
    cov=np.array([[.31,.012],[.012,.16]])
    def sigma(J,C):
        gain=(J@np.linalg.inv(C)*J).sum(1);a=np.full(len(gain),np.inf)
        valid=gain>1.e-10;a[valid]=1/np.sqrt(gain[valid])
        return a
    s=sigma(J,cov)
    unit=float(np.max(abs(1000*s-sigma(J1*.001,.42**2*cov))))
    assert unit<1e-9 and np.isinf(sigma(value(Kt,t=np.zeros(3))[3],cov)).all()
    return dict(seed=490023,samples=n,fd_m=eps,max_abs_px_per_m=err,scale_error_px=rescale,unit_mm=unit,
        exact_band_px=max(checks),pure_rotation_undefined=n,one_baseline_only=True)
if __name__=='__main__':print(test())
