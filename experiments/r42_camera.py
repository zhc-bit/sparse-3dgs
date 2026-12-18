"""Pixel-centre and aperture audit for R42B. All calibration in OpenCV centres.
The unchanged legacy R41 row and a centre-corrected matched diagnostic are separate.
"""
from pathlib import Path
import os,time,numpy as np,cv2,torch
from . import r41_triplet as k, r39_input as front, r34_points as points
from . import r7_mesh, r22_surfel as surf, r32_probe as probe, r33_challenge as challenge
from .r32_sources import DEV,SOURCES,io,scoped,folder,table
from .r32_motion import T,arr,precise

def resize(K,hw,out):
    sy,sx=np.divide(out,hw)
    t=np.array([[sx,0.,(sx-1)/2],[0.,sy,(sy-1)/2],[0.,0.,1.]])
    return t@K

def unscale(K,hw,out):
    # The DA3 upper_bound_resize path uses INTER_AREA and left-multiplies by diag(s).
    # Pre-compensate only its input metadata. This must yield resize(...) internally.
    sy,sx=np.divide(out,hw)
    return np.diag([1./sx,1./sy,1.])@resize(K,hw,out)

def apply(model,api,trip,side,source_hw):
    K,E,X,hs=trip;hw=source_hw;out=(side*3//4,side)
    assert all(x.shape[:2]==hw for x in X) and all(n%14==0 for n in out)
    u=unscale(K,hw,out)
    a,r=k.apply(model,api,(u,E,X,hs),side,source_hw=source_hw)
    g=resize(K,hw,out)
    err=float(np.max(abs(a['K']-g)))
    assert err<.0005 and a['z'].shape[1:]==out
    # Check actual DA3 pixels, including four extremities, not just returned matrix size.
    delta=max(int(np.abs(cv2.resize(x,out[::-1],interpolation=cv2.INTER_AREA).astype('i2')-y).max())
              for x,y in zip(X,a['rgb']))
    assert delta<=1,delta
    r.update(max_abs_K=err,max_pixel_delta=delta,raw_h=hw[0],raw_w=hw[1])
    return a,r

def coordinates(K,A,hw):
    y,x=np.indices(hw,dtype='f8')
    u=np.stack([x,y,np.ones_like(x)],-1)@(A@np.linalg.inv(K)).T
    return u[...,:2]/u[...,2:]

def footprint(K,A,hw,shape=(1164,1552)):
    p=coordinates(K,A,hw)
    return ((p>=-.5)&(p<np.array(shape[::-1])-.5)).all(-1)

def crops(K,hw):
    out=[]
    for kk in K:
        assert abs(kk[0,1])<1e-4
        h,w=hw
        b=2*max(int(min(kk[0,2],w-kk[0,2])),int(min(kk[1,2],h-kk[1,2])))
        h0=round(b*h/w);f=.5*(kk[0,0]+kk[1,1])
        out.append(np.array([[f,0,b/2],[0,f,h0/2],[0,0,1.]]))
    return np.stack(out)

def root42():
    return scoped(folder('W')/'results/42B')

def input42(n,arm,folder0):
    assert n in DEV and arm in ('Native','Masked','Corrected')
    original=folder('R41')/'handoff/inputs'/f'scan{n}.json'
    rec=io.read(original)
    assert rec['aperture']=='matched' and all(Path(p['file']).is_absolute() for p in rec['photos'])
    name,(A,E,Y,_),_=k.read_inputs(original)
    assert all(y.shape==(1164,1552,3) for y in Y)
    path=folder0/'triplet.json'
    expect=dict(rec,aperture='rectified')
    if not path.exists():io.put(path,expect)
    assert io.read(path)==expect
    _,trip,meta=k.read_inputs(path)
    K,e,X,hs=trip
    assert np.array_equal(e,E) and all(x.shape==(1200,1600,3) for x in X)
    assert front.pixels39(trip)==front.pixels39(front.prepare39(trip,'raw'))
    assert np.abs(A-crops(K,(1200,1600))).max()<.003
    raw=np.stack([footprint(q,a,(1200,1600)) for q,a in zip(K,A)])
    assert all(.80<z.mean()<1 for z in raw)
    for m in raw:assert m[600,800]
    if arm=='Corrected':
        K,X=A,Y
        raw=np.ones((3,1164,1552),dtype=bool)
    if arm=='Native':raw=np.ones_like(raw)
    def hide(x):
        return [np.where(m[...,None],b,np.uint8(128)) for b,m in zip(x,raw)]
    gen=np.random.default_rng(4218)
    new=hide(X);altered=[x.copy() for x in X]
    for b,m in zip(altered,raw):
        b[~m]=gen.integers(0,256,(int((~m).sum()),3),dtype=np.uint8)
    same=[k.rawsha(v) for v in hide(altered)]
    expected=[k.rawsha(v) for v in new]
    assert expected==same
    if arm=='Masked':assert all(np.any(x!=b) for x,b in zip(X,altered))
    # Invalidate partially obscured input pixels at the actual two sampling resolutions.
    def valid(b):
        return np.stack([cv2.resize(x.astype('f4'),(b,b*3//4),interpolation=cv2.INTER_AREA)>.99999 for x in raw])
    masks=dict(full=raw,std=valid(672),fine=valid(1008))
    info=dict(parent=io.sha(original),raw=meta,masked_sha=expected,challenge_sha=same,
              challenge='excluded RGB resampled independently, seed 4218; exact network input hash',
              sizes={s:list(m.shape) for s,m in masks.items()},valid={s:m.sum((1,2)).tolist() for s,m in masks.items()})
    return name,(K,E,new,hs),masks,info,A

def sensor_test():
    # Slanted plane and subpixel off-axis points. Check projection numerically through both renderers.
    precise()
    h,b=112,154
    K=np.array([[167.1,0.,49.4],[0.,211.3,74.2],[0.,0.,1.]])
    J=np.array([[190.2,0.,82.1],[0.,188.3,45.6],[0.,0.,1.]])
    t=.042;c,s=np.cos(t),np.sin(t)
    E=np.eye(4);G=np.eye(4);G[:3,:3]=[[c,0,s],[0,1,0],[-s,0,c]]
    G[:3,3]=[-.011,.007,.002]
    v=dict(K=K,w2c=E)
    y,x=np.indices((h,b))
    grid=np.stack([x,y,np.ones_like(x)],-1)
    dirs=grid@np.linalg.inv(K).T
    z=.74/(1+dirs[...,0]*.10-dirs[...,1]*.21)
    X=dirs*z[...,None]
    B=X@G[:3,:3].T+G[:3,3]
    r=B@J.T;truth=r[...,:2]/r[...,2:]
    mat=np.stack([K,J]);ext=np.stack([E,G])
    src=dict(K=mat,E=ext)
    Z=T(np.stack([z,z]))
    p=probe.geometry32(T(mat),T(ext),0,1,Z)
    q=probe.coords(p,Z[0],0)
    q2,_=challenge.position(challenge.grid_33(src,T(mat),Z,0,1),Z[0])
    stats=dict(flow=float(abs(arr(q)-truth).max()),measure=float(abs(arr(q2)-truth).max()))
    def image(pts):
        a=pts@K.T
        return a[...,:2]/a[...,2:]
    tri,faces=r7_mesh.grid_mesh(v,z)
    assert len(tri)==h*b and len(faces)==(h-1)*(b-1)*2
    stats['mesh']=float(np.abs(image(tri).reshape(h,b,2)-grid[...,:2]).max())
    build,valid=surf.form(T(z),K,E,T(np.ones((h,b,3))))
    assert valid.all()
    stats['surfel']=float(np.abs(image(arr(build[0])).reshape(h,b,2)-grid[...,:2]).max())
    # Corners one full footprint inside frame; check subpixel centres from log opacity.
    p0=np.array([[3.2,3.3],[b-4.2,3.1],[3.2,h-4.2],[b-4.1,h-4.2],[75.1,46.2]])
    D=np.c_[p0,np.ones(len(p0))]@np.linalg.inv(K).T
    n=len(D);q0=T(np.tile([1.,0,0,0],(n,1)));sz=T(np.tile([1.13/K[0,0],1.14/K[1,1]],(n,1)))
    pos=T(D);al=T(np.full((n,1),.8));col=T(np.ones((n,3)))
    a=surf.render(surf.calibration(K,E,h,b),pos,q0,sz,col,al)
    data=dict(xyz=pos,quat=q0,scale=sz,axis=al.expand(-1,2),color=col,coeff=T(np.zeros((n,3,3))),
              reference=T(np.ones(n)),origin=col)
    d=points.rays(data,K,E,h,b)
    for k0,o in [('render',a),('independent',d)]:
        img=arr(o['alpha']).astype('f8')
        err=[]
        for x0,y0 in p0:
            i,j=round(x0),round(y0)
            def offset(v):
                a0,b0,c0=np.log(v)
                return .5*(a0-c0)/(a0-2*b0+c0)
            err.extend([i+offset(img[j,i-1:i+2])-x0,j+offset(img[j-1:j+2,i])-y0])
        stats[k0]=float(max(abs(np.array(err))))
    # Four one-pixel border lines. Project the same rays from a calibration at another size.
    lines=np.zeros((h,b),dtype='f4');lines[[0,-1],:]=1;lines[:,[0,-1]]=1
    uv=T(dirs)@T(K.T);out=probe.sample(T(lines),uv[...,:2])
    stats['fine_lines']=float(abs(arr(out)-lines).max())
    for orig in [(1200,1600),(1164,1552)]:
        for w in (672,1008):
            dest=(w*3//4,w);sy,sx=np.divide(dest,orig)
            raw=np.array([[2050,0,603.85],[0,2287,733.7],[0,0,1.]])
            cam=np.diag([sx,sy,1])@unscale(raw,orig,dest)
            v=np.array([[0.,0.],[orig[1]-1,orig[0]-1],[13.23,726.52],[627.4,842.1]])
            p1=np.c_[v,np.ones(len(v))]@np.linalg.inv(raw).T@cam.T
            stats[f'scale_{orig[1]}_{w}']=float(abs(p1[:,:2]-((v+.5)*[sx,sy]-.5)).max())
    assert max(stats.values())<.05,stats
    return stats

if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    with torch.no_grad():
        result=sensor_test();print('PIX42',result,flush=True)
        base=root42()/'calibration';base.mkdir(exist_ok=True,parents=True)
        io.put(base/'synthetic.json',result)
        for n in DEV:
            d=base/f'scan{n}';d.mkdir(exist_ok=True)
            name,trip,masks,info,A=input42(n,'Masked',d)
            io.npz_atomic(d/'aperture.npz',**masks,K=trip[0],E=trip[1],A=A)
            io.put(d/'test.json',info)
            print('MASK42',n,info['valid'],flush=True)
