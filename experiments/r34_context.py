"""34B1. Fixed-camera digital aperture interventions, training images only."""
from .r34_front import *
from .r32_sources import _read
import hashlib
def axes34(K,H,h,b):
    y,x=np.mgrid[:h,:b]
    p=np.stack((x,y,np.ones_like(x)),axis=-1).astype('f8')
    A=np.asarray(H,dtype='f8')@np.linalg.inv(np.asarray(K,dtype='f8'))
    q=p@A.T
    assert np.max(abs(q@np.linalg.inv(A).T-p))<1.e-7
    return q[:,:,:2]
def inside34(q,h,b,margin):
    x,y=q.transpose(2,0,1)
    return (x>=margin)&(x<=b-1-margin)&(y>=margin)&(y<=h-1-margin)
def morph(x,mask,k):
    if k=='replay':return x.copy()
    if k=='mirror':
        # Reverse only the peripheral samples on each row. Preserve the color histogram.
        v=x.copy()
        for j,a in enumerate(mask):v[j,a]=x[j,a][::-1]
    elif k=='low':
        lo=cv2.resize(x,(50,38),interpolation=cv2.INTER_AREA)
        v=cv2.resize(lo,(1600,1200),interpolation=cv2.INTER_LINEAR)
    else:
        assert k=='mean'
        v=np.broadcast_to(np.rint(x.mean((0,1))).astype('u1'),x.shape).copy()
    v[~mask]=x[~mask]
    assert (v[mask]!=x[mask]).any() and np.array_equal(v[~mask],x[~mask])
    return np.ascontiguousarray(v)
@torch.no_grad()
def intervene(n,tag,model,api):
    assert n in DEV;tic=time.monotonic()
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1]
        for name in q['files']:sealed(n,tag,name)
        return
    d=out(n,tag);files={};rows=[]
    K,E,photos,hs=sensor(n,SOURCES)
    R=get(n,source(n)[0],'full_std')
    C=get(n,crop_source(n)[0],'full_std')
    original=[_read(scoped(Path(p)),3) for p in photos]
    assert all(v.shape==(1200,1600,3) and v.dtype==np.uint8 for v in original)
    for v in [R,C]:np.testing.assert_allclose(v['E'],E,rtol=0,atol=.000001)
    rings=[~inside34(axes34(k,h,1200,1600),504,672,-4) for k,h in zip(K,C['K'])]
    core=[inside34(axes34(k,h,504,672),504,672,6) for k,h in zip(R['K'],C['K'])]
    for kind in ('replay','low','mean','mirror'):
        imgs=[morph(x,m,kind) for x,m in zip(original,rings)]
        a,timing=apply(model,api,(K,E,imgs,hs),672)
        np.testing.assert_allclose(a['K'],R['K'],rtol=0,atol=.0004)
        if kind=='replay':ref=a['rgb'].copy()
        a['ids']=np.array(SOURCES);archive(d,files,kind,**a)
        for j,v in enumerate(SOURCES):
            z=a['z'][j];b=core[j];rgb=a['rgb'][j]
            assert b.sum()>120000 and rings[j].sum()>500000 and np.array_equal(rgb[b],ref[j][b])
            res=abs(rgb.astype('i2')-R['rgb'][j].astype('i2'))
            rows.append(dict(scan=n,arm=kind,source=v,ring=int(rings[j].sum()),core=int(b.sum()),
                input_hash=hashlib.sha256(imgs[j].tobytes()).hexdigest(),
                protected_color_max=int(res[b].max()),full_color_mae=float(res.mean()),
                delta=float(np.median(abs(z[b]-R['z'][j][b]))*1000.),**timing))
        table(d/'inputs.csv',rows)
        print('SENSOR',n,kind,round(timing['fit'],5),rows[-1]['protected_color_max'],flush=True)
    finish(n,tag,d,files,__file__,type='context',arms=['replay','low','mean','mirror'],
        inputs=hs,parents={a:receipt(n,a)[2] for a in (source(n)[0],crop_source(n)[0])},
        upstream=base.UPSTREAM_SHA,weights=base.FILES,seconds=time.monotonic()-tic)
    print('DONE',n,len(rows),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--out',required=True);a=p.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    m,api,_=setup()
    for i in a.scan:intervene(i,a.out,m,api)
