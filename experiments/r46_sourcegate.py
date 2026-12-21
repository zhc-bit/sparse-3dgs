"""46V4 support prior. Only calibrated source cameras and estimated source maps."""
import numpy as np,hashlib
ARMS=("Support","Frame","Keep","Reverse","Uniform","Shuffle")
HW=(504,672)
HASH=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def project(w):
    z=np.asarray(w["center"],np.float64);K=w["K"].astype("f8");E=w["E"].astype("f8")
    H,W=HW
    assert z.shape==(3,H,W) and K.shape==(3,3,3) and E.shape==(3,4,4)
    assert np.isfinite(z).all() and np.min(z)>0
    y,x=np.mgrid[:H,:W];p=np.stack((x,y,np.ones_like(x)),axis=-1).reshape(-1,3).astype("f8")
    frame=np.zeros(z.shape,"u1");seen=np.zeros_like(frame);hidden=np.zeros_like(frame)
    for i in range(3):
        xyz=(p@np.linalg.inv(K[i]).T*z[i].reshape(-1,1)-E[i,:3,3])@E[i,:3,:3]
        for j in range(3):
            if j==i:continue
            q=xyz@E[j,:3,:3].T+E[j,:3,3];p2=q@K[j].T
            a,b=(p2[:,:2]/np.maximum(p2[:,2:],1.e-12)).T
            keep=(q[:,2]>0.)&(a>=-.5)&(b>=-.5)&(a<W-.5)&(b<H-.5)
            frame[i].reshape(-1)[:] += keep
            t=q[keep,2];ix=np.floor(a[keep]+.5).astype(int);iy=np.floor(b[keep]+.5).astype(int)
            dest=z[j,iy,ix]
            tol=.005*(t+dest)
            seen[i].reshape(-1)[keep] += abs(dest-t)<=tol
            hidden[i].reshape(-1)[keep] += dest+tol<t
    assert ((seen+hidden<=frame)&(frame<=2)).all()
    return frame,seen,hidden

def scramble(z,s):
    out=np.empty_like(s);rng=np.random.default_rng(460404)
    for i in range(3):
        for y in range(0,504,56):
            for x in range(0,672,56):
                sl=(i,slice(y,y+56),slice(x,x+56));v=z[sl];m=s[sl].ravel()
                ix=np.argsort(v.ravel(),kind="stable").reshape(4,-1)
                r=np.empty_like(m)
                for rows in ix:r[rows]=m[rng.permutation(rows)]
                assert (m[ix].sum(1)==r[ix].sum(1)).all()
                out[sl]=r.reshape(v.shape)
    return out

def make(w,m):
    c=w["center"];f=m["z"];keep=w["keep"].astype(bool)
    assert c.shape==f.shape==keep.shape==(3,*HW) and c.dtype==f.dtype==np.float32
    assert np.isfinite(f).all() and f.min()>0
    fa,se,hi=project(w)
    a=se>0
    d=f.astype(np.float64)-c
    base=(d*d).sum((1,2),keepdims=True)
    share=np.divide(((d*a)**2).sum((1,2),keepdims=True),base,out=np.zeros_like(base),where=base>0)
    coef=np.sqrt(share)
    assert (coef>=0).all() and (coef<=1).all()
    maps={"Support":a,"Frame":fa>0,"Keep":keep,"Reverse":~a,"Uniform":np.broadcast_to(coef,c.shape),"Shuffle":scramble(c,a)}
    assert tuple(maps)==ARMS
    out={};rows=[]
    for key,gate in maps.items():
        start=out[key]=(c+gate*d).astype("f4") if key=="Uniform" else np.where(gate,f,c)
        assert start.dtype==c.dtype and np.min(start)>0. and np.isfinite(start).all()
        for i in range(3):
            moved=start[i].astype("f8")-c[i]
            rows.append(dict(arm=key,source=i,inside=int((fa[i]>0).sum()),agree=int(a[i].sum()),
                both=int((se[i]==2).sum()),occluded=int(((fa[i]>0)&(fa[i]==hi[i])).sum()),
                kept=int(keep[i].sum()),keptAgree=int((keep[i]&a[i]).sum()),
                mean=float(gate[i].mean()),nonzero=int((gate[i]>0).sum()),different=int((moved!=0).sum()),
                l2=float((moved*moved).sum()),original=float(base[i,0,0]),l1=float(abs(moved).sum()),
                gate=HASH(gate[i]),start=HASH(start[i])))
    energy=lambda x:((out[x].astype("f8")-c)**2).sum((1,2))
    np.testing.assert_allclose(energy("Uniform"),energy("Support"),rtol=2.e-5,atol=1.e-8)
    np.testing.assert_allclose(energy("Support")+energy("Reverse"),base[:,0,0],rtol=1.e-12)
    assert np.array_equal(np.where(a,out["Support"],out["Reverse"]),f)
    return out,rows,dict(frame=fa,seen=se,hidden=hi,keep=keep,shuffle=maps["Shuffle"])
