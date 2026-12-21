"""45F2 / 44G24. Visible-region risk relative to a same-radius extrapolator. No held-out photographs."""
import numpy as np, hashlib, math
try:
    import cv2
    cv2.setNumThreads(1)
except ImportError:
    cv2=None
RADII=(8,16,32,64,128,256,512)
NAMES=("Low","Raw","Local","Cap","Both","Mean","Shift")
EPS=1.e-12
def h64(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def box(q,r):
    assert q.ndim==2 and r>=0
    z=np.ascontiguousarray(q,dtype=np.float64)
    if cv2 is not None:
        return cv2.boxFilter(z,cv2.CV_64F,(2*r+1,2*r+1),normalize=False,borderType=cv2.BORDER_CONSTANT)
    # Integral image with exactly the same truncated boundaries.
    a=np.pad(z,((1,0),(1,0))).cumsum(0).cumsum(1)
    h,w=q.shape
    y=np.arange(h)[:,None];x=np.arange(w)[None,:]
    t=np.maximum(y-r,0);b=np.minimum(y+r+1,h)
    l=np.maximum(x-r,0);u=np.minimum(x+r+1,w)
    return a[b,u]-a[t,u]-a[b,l]+a[t,l]
def mse(a,b):
    return np.square(a.astype(np.float64)-b).mean(-1)
def calibration(x,z,events):
    # Only x[~z] participates in the local predictions. Events are squared errors on known sites.
    assert z.dtype==bool and z.ndim==2 and x.shape==z.shape+(3,) and not x[z].any()
    keep=(~z).astype(np.float64);hidden=z.copy()
    index=np.full(z.shape,-1,dtype=np.int32);nz=int(z.sum());index[z]=np.arange(nz)
    assert 0<nz<z.size
    radius=np.zeros(nz,dtype=np.int16);e0=np.zeros(nz)
    ev={m:np.zeros(nz) for m in events};valid=np.zeros(nz,dtype=bool)
    for r in RADII:
        count=box(keep,r);new=hidden&(count>=1.)
        if not new.any():continue
        at=index[new];radius[at]=r;hidden[new]=False
        den=box(keep,3*r)-count
        assert den.min()>=0.
        known=(~z)&(den>=16.);err=np.zeros(z.shape,dtype=np.float64)
        den[~known]=1.
        for j in range(3):
            a=x[...,j]
            mu=(box(a,3*r)-box(a,r))/den
            err+=np.square(mu-a)/3.
        tot=box(known,2*r)[new];ok=tot>=16.
        denom=np.maximum(tot,1.)
        valid[at]=ok
        e0[at]=np.maximum(0.,box(err*known,2*r)[new]/denom)
        for m,v in events.items():
            ev[m][at]=np.maximum(0.,box(v*known,2*r)[new]/denom)
        if not hidden.any():break
    assert np.all(valid<=(radius>0)) and np.isfinite(e0).all()
    return radius,valid,e0,ev
def gates(radius,ok,e0,ev,d):
    valid=ok&(e0>EPS)
    a=np.where(valid,np.maximum(0.,1.-ev/(e0+EPS)),0.)
    c=np.where(valid,np.minimum(1.,np.sqrt(e0/(d+EPS))),0.)
    w=a*c;shift=w.copy()
    for r in RADII:
        p=np.flatnonzero(radius==r)
        shift[p]=w[np.roll(p,len(p)//2)]
    assert abs(shift.sum()-w.sum())<1.e-7
    out=dict(Low=np.zeros_like(w),Raw=np.ones_like(w),Local=a,Cap=c,Both=w,Mean=np.full_like(w,w.mean()),Shift=shift)
    assert tuple(out)==NAMES and (w>=0.).all() and (w<=1.).all()
    assert not w[~valid].any() and np.all(w*w*d<=e0+1.e-10)
    return out
def render(x,z,low,modes):
    assert np.array_equal(x[~z],low[~z])
    err={}
    for name,(mean,u,v) in modes.items():
        assert max(abs(mean-.5*(u+v)).max(),0.)<3.e-6
        err[name]=.5*(mse(u,x)+mse(v,x))
    radius,ok,e0,ev=calibration(x,z,err)
    common=dict(height=x.shape[0],width=x.shape[1],count=int(z.sum()),valid=int(ok.sum()),mask=h64(z),known=h64(x[~z]),
                radius=h64(radius),energy=h64(e0),usable=h64(ok),eligible=int((ok&(e0>EPS)).sum()))
    prior=low[z].astype(np.float64);xx=low.copy()
    for name,(mean,u,v) in modes.items():
        src=mean[z].astype(np.float64);d=mse(src,prior)
        weights=gates(radius,ok,e0,ev[name],d)
        for mode,w in weights.items():
            values=(prior+w[:,None]*(src-prior)).astype(np.float32)
            # At both endpoints take the exact reference to avoid cancellation near zero.
            hard=(w==1.)
            values[hard]=src[hard]
            values[w==0.]=prior[w==0.]
            assert np.isfinite(values).all() and values.min()>=0. and values.max()<=1.
            if mode=="Raw":assert np.array_equal(values,mean[z])
            if mode=="Low":assert np.array_equal(values,low[z])
            xx[z]=values
            assert h64(xx[~z])==common["known"]
            info=dict(**common,form=name,arm=mode,mean=float(w.mean()),applied=int((w>0.).sum()),effect=float(np.sum(d*w*w)),
                      base=h64(low),first=h64(u),second=h64(v),raw=h64(mean),ev=h64(ev[name]),weight=h64(w),image=h64(xx))
            yield info,values,w,radius
def metrics(z,low,values,w,radius,y,fg=None):
    # The scoring caller supplies y only after prediction locks for all scenes are verified.
    assert y.shape==low.shape and y.min()>=0. and y.max()<=1.
    y0=y[z].astype(np.float64);c=low[z].astype(np.float64);res=y0-c;d=values.astype(np.float64)-c
    err=mse(y0,values);old=mse(y0,c);dot=(d*res).mean(-1);power=(d*d).mean(-1)
    assert np.max(abs(old-err-(2.*dot-power)))<1.e-10
    hit=mse(y[~z],low[~z]).sum();full=hit+err.sum()
    assert 0.<full and 0.<old.sum()+hit
    db=lambda s:10.*math.log10(z.size/s)
    rim=box(~z,2)[z]>0.
    out=dict(psnr=db(full),dPSNR=db(full)-db(hit+old.sum()),hit=hit,old=old.sum(),zero=err.sum(),pixels=len(err),
             rimCount=int(rim.sum()),rim=err[rim].sum(),deep=err[~rim].sum(),corr=dot.sum(),norm=power.sum(),
             win=int((err<old).sum()),loss=int((err>old).sum()),gain=float((old-err).sum()),
             objectN=-1 if fg is None else int(fg[z].sum()),objectSSE=-1. if fg is None else float(err[fg[z]].sum()))
    coef=float(np.clip(dot.sum()/max(power.sum(),EPS),0.,1.))
    out.update(posthoc=coef,upper=db(hit+mse(y0,c+d*coef).sum())-db(hit+old.sum()))
    hist=[]
    for r in (0,*RADII):
        a=radius==r
        if a.any():hist.append(dict(radius=int(r),n=int(a.sum()),weight=float(w[a].sum()),old=float(old[a].sum()),
                    error=float(err[a].sum()),dot=float(dot[a].sum()),energy=float(power[a].sum())))
    return out,hist
def selftest():
    # Brute-force independent CPU comparison for clipped support at borders and for internal gaps.
    rng=np.random.default_rng(450602)
    y,x=np.indices((69,85));z=((x>16)&(x<62)&(y>7)&(y<58))|((y>=52)&(x<20))
    src=rng.random((*z.shape,3)).astype("f4");src[z]=0.
    u=rng.random(src.shape).astype("f4");v=rng.random(src.shape).astype("f4")
    events={"V":.5*(mse(u,src)+mse(v,src))}
    radius,ok,e0,ev=calibration(src,z,events)
    coords=np.argwhere(z);err=0.
    for i in rng.choice(len(coords),13,replace=False):
        gy,gx=coords[i];range0=np.maximum(abs(y-gy),abs(x-gx))
        r=next((j for j in RADII if np.any((range0<=j)&~z)),0)
        assert radius[i]==r
        base=[];risk=[]
        for yy,xx in np.argwhere((range0<=2*r)&~z):
            loc=np.maximum(abs(y-yy),abs(x-xx))
            k=(loc>r)&(loc<=3*r)&~z
            if k.sum()<16:continue
            b=src[k].astype(np.float64).mean(0);base.append(mse(b,src[yy,xx]))
            risk.append(events["V"][yy,xx])
        assert bool(ok[i])==(len(base)>=16)
        if ok[i]:err=max(err,abs(e0[i]-np.mean(base)),abs(ev["V"][i]-np.mean(risk)))
    assert err<1.e-9
    low=src.copy();low[z]=.5
    flags=[]
    for info,vals,w,r in render(src,z,low,{"V":(.5*(u+v),u,v),"exact":(src,src,src)}):
        out,hist=metrics(z,low,vals,w,r,u)
        assert abs(out["gain"]-2.*out["corr"]+out["norm"])<1.e-7 and sum(t["n"] for t in hist)==int(z.sum())
        if info["arm"]=="Both":flags.append(info["applied"])
    assert flags[-1]==int((ok&(e0>EPS)).sum()) and flags[0]<flags[-1]
    tiny=np.full_like(src,np.float32(1.e-22));u=tiny.copy()
    assert np.any((low[z].astype("f8")+(tiny[z].astype("f8")-low[z])).astype("f4")!=tiny[z])
    assert all(np.array_equal(vals,tiny[z]) for info,vals,w,r in render(src,z,low,{"tiny":(u,u,u)}) if info["arm"]=="Raw")
    return dict(checked=13,error=float(err),applied=flags,endpoint=True)
if __name__=="__main__":print("GATE_TEST",selftest())
