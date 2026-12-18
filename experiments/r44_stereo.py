"""Controlled R44D2a planar stereo. No access to labels, worlds, or test set.

Only use calibrated fit images. Take the check directory as a separate input
after locking the fit files. Checking may only veto earlier proposals.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
Y,X=np.mgrid[-32:33:2,-22:23:2]
Z=np.arange(560.,1081.,4.)
TOLS=(.90,.08,.02,.01,12.,6.,5)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,o):
    with p.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def ensure(p,exists=True):
    p=p.absolute()
    assert p.resolve()==p
    if os.name=='nt':assert p.drive.upper()=='D:'
    else:assert Path('/UNICOMFS/sysu_xdliang_5/VRLab') in p.parents
    assert p.exists()==exists
    return p
def source(p):
    with np.load(p,allow_pickle=False) as d:
        assert set(d.files)=={'C','R','K','rgb'}
        C,R,K,A=(d[k] for k in ['C','R','K','rgb'])
        assert A.shape==(2,192,256,3) and A.dtype==np.uint8
        assert C.shape==(2,3) and R.shape==(2,3,3) and K.shape==(3,3)
        assert np.max(np.abs(R@R.transpose(0,2,1)-np.eye(3)))<1.e-8
        return C,R,K,A.astype(float)/255.
def pull(cam,P):
    C,R,K,I=cam
    result=[]
    for c,r,image in zip(C,R,I):
        h=(P-c)@(K@r).T
        assert np.min(h[...,2])>0
        uv=h[...,:2]/h[...,2:];px=np.floor(uv).astype(int)
        x=px[...,0];y=px[...,1]
        assert x.min()>=0 and y.min()>=0 and x.max()<255 and y.max()<191
        u,v=[v[...,None] for v in (uv[...,0]-x,uv[...,1]-y)]
        result.append((1.-v)*((1.-u)*image[y,x]+u*image[y,x+1])+v*((1.-u)*image[y+1,x]+u*image[y+1,x+1]))
    return result
def mean5(x):
    # [planes, rows, cols, 3] -> [planes, rows-4, cols-4, 3]
    v=np.pad(x,((0,0),(1,0),(1,0),(0,0))).cumsum(1).cumsum(2)
    return (v[:,5:,5:]-v[:,:-5,5:]-v[:,5:,:-5]+v[:,:-5,:-5])/25.
def patch(x):
    return x.mean(axis=(-3,-2))
def evaluate(a,b,reduce):
    ma=reduce(a);mb=reduce(b)
    u=reduce(a*a);v=reduce(b*b);w=reduce(a*b)
    va=np.maximum(0.,(u-ma*ma).mean(-1));vb=np.maximum(0.,(v-mb*mb).mean(-1))
    cov=(w-ma*mb).mean(-1)
    den=np.sqrt(va*vb)
    corr=np.divide(cov,den,out=np.zeros_like(den),where=den>=1.e-10).clip(-1,1)
    rmse=np.sqrt(np.maximum(0.,(u+v-2*w).mean(-1)))
    return rmse+.1*(1.-corr),corr,np.sqrt(np.minimum(va,vb))
def refine(energy):
    y,x=np.indices(X.shape);q=np.argmin(energy,axis=0);v=energy[q,y,x]
    pre=energy[np.maximum(0,q-1),y,x];nxt=energy[np.minimum(len(Z)-1,q+1),y,x]
    delta=pre+nxt-2.*v
    dx=np.divide(.5*(pre-nxt),delta,out=np.zeros_like(v),where=(delta>1.e-12)&(q>0)&(q<len(Z)-1))
    z=Z[q]
    return q,v,z,z+4.*np.clip(dx,-.5,.5)
def fit(cam):
    y,x=np.mgrid[-36:37:2,-26:27:2]
    p=np.stack(np.broadcast_arrays(x,y,Z[:,None,None]),-1)
    a,b=pull(cam,p);cost,corr,std=evaluate(a,b,mean5)
    q,best,z,fine=refine(cost)
    alt=np.min(np.where(np.abs(Z[:,None,None]-z)>=TOLS[4],cost,np.inf),axis=0)
    iq,loss,coarse,peak=refine(1.-corr)
    texture=np.take_along_axis(std,q[None],axis=0)[0]
    eligible=lambda z:(z>=680)&(z<=820)
    ncc=eligible(peak)&(loss<=1.-TOLS[0])
    raw=eligible(fine)&(best<=TOLS[1]);unique=raw&(texture>=TOLS[2])&(alt-best>=TOLS[3])
    assert np.isfinite(alt).all() and abs(fine-z).max()<=2
    return dict(x=X,y=Y,grid=z,z=fine,ncc_z=peak,ncc_mask=ncc,raw=raw,unique=unique,
           texture=texture,cost=best,second=alt,corr=1.-loss)
def neighborhood(mask,z):
    p=np.pad(mask,1);k=np.pad(z,1)
    n=np.zeros_like(X)
    for i in range(3):
        for j in range(3):
            region=np.s_[i:i+len(X),j:j+X.shape[1]]
            n+=p[region]&(abs(k[region]-z)<=TOLS[5])
    return mask&(n>=TOLS[6])
def verify(d,fitcam,checkcam):
    z=d['z'];m=d['unique']
    assert np.array_equal(X,d['x']) and np.array_equal(Y,d['y'])
    dy,dx=np.mgrid[-4:5:2,-4:5:2]
    p=np.stack(np.broadcast_arrays(X[...,None,None]+dx,Y[...,None,None]+dy,z[...,None,None]),-1)
    # The fit depth is fixed even if all independent observations disagree.
    a,b=pull(fitcam,p);c,e=pull(checkcam,p)
    cost=np.stack([.5*(evaluate(a,t,patch)[0]+evaluate(b,t,patch)[0]) for t in (c,e)])
    hit=cost<=TOLS[1];accepted=hit.any(0)&m;strict=hit.all(0)&m
    local=neighborhood(accepted,z);both=neighborhood(strict,z)
    assert not np.any(both&~local) and not np.any(local&~m)
    return dict(check=cost,accept=accepted,local=local,both=both)
def test():
    y,x=np.mgrid[-36:37:2,-26:27:2]
    rng=np.random.default_rng(640371)
    a=rng.random((3,*x.shape,3));b=rng.random(a.shape)
    for v,t in zip(evaluate(a,b,mean5),evaluate(a[:,2:7,3:8],b[:,2:7,3:8],patch)):
        assert np.max(np.abs(v[:,2,3]-t))<1.e-10
    # Exact subpixel parabola and a textureless plate.
    q,v,z,f=refine((Z[:,None,None]-np.full_like(X,757.3,dtype=float))**2)
    assert np.all(z==756) and np.allclose(f,757.3)
    cost,corr,tex=evaluate(np.ones_like(a),np.ones_like(a),mean5)
    assert np.all(corr==0) and np.all(tex==0)
    assert not np.any(neighborhood(np.zeros_like(X,dtype=bool),X))
    assert np.sum(~neighborhood(np.ones_like(X,dtype=bool),np.zeros_like(X)))==4
    print('STEREO_CHECK44',X.size,len(Z),'mean5/constant/refine/support OK',flush=True)
def locked(root,h,phase):
    path=root/'index.json';assert len(h)==64 and sha(path)==h
    info=json.loads(path.read_text(encoding='utf8'))
    assert info['phase']==phase and len(info['cases'])==96 and info['program']==sha(Path(__file__))
    for key,item in info['cases'].items():
        assert key.isalnum() and len(key)==32 and sha(root/(key+'.npz'))==item['file']
    return info
def run(a):
    test()
    if a.phase=='test':return
    donor=ensure(a.donor.resolve());out=ensure(a.out.resolve(),False)
    assert donor.name=='donor' and donor not in out.parents and out not in donor.parents
    paths=sorted(donor.glob('*.npz'));assert len(paths)==96
    index=dict(phase=a.phase,program=sha(Path(__file__)),cases={},parameters=TOLS)
    if a.phase=='check':
        assert a.seal
        check=ensure(a.check.resolve());base=ensure(a.fit.resolve());assert check.name=='check'
        rec=locked(base,a.seal,'fit');index['fit']=a.seal
    else:assert a.phase=='fit' and a.seal is None and a.check is None and a.fit is None
    out.mkdir(parents=True)
    for i,p in enumerate(paths):
        assert p.stem.isalnum() and len(p.stem)==32 and p==p.resolve()
        t=time.monotonic();doc=dict(donor=sha(p));cam=source(p)
        if a.phase=='fit':data=fit(cam)
        else:
            assert doc['donor']==rec['cases'][p.stem]['donor']
            file=check/p.name;assert file.resolve()==file
            doc['check']=sha(file)
            with np.load(base/p.name,allow_pickle=False) as d:data=verify(d,cam,source(file))
        target=out/p.name;np.savez(target,**data)
        doc['file']=sha(target);doc['elapsed']=time.monotonic()-t
        index['cases'][p.stem]=doc
        if (i+1)%16==0:print('BLIND44',a.phase,i+1,flush=True)
    save=out/'index.json';put(save,index)
    h=sha(save);locked(out,h,a.phase);print('STEREO44',a.phase,len(index['cases']),h,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['test','fit','check'])
    for k in ['donor','out','check','fit']:p.add_argument('--'+k,type=Path)
    p.add_argument('--seal');run(p.parse_args())
