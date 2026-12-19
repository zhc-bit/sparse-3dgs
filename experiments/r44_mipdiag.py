"""Post-lock measurements only. Check GT correspondence and quantify missing
coverage vs color mismatch. Publish representative full-frame thumbnails.
No fitting or selection; reference JPEGs never re-enter an estimator.
"""
import argparse,csv,sys,time,hashlib,math
from pathlib import Path
import cv2,torch,numpy as np
from . import r44_mipscore as S,r43_record as rec,r44_mipdata as data,r44_mipfront as Q
def thumb(f,x,w,q):
    yt=round(x.shape[0]*w/x.shape[1])
    a=cv2.resize(x,(w,yt),interpolation=cv2.INTER_AREA)
    ok,b=cv2.imencode('.jpg',np.ascontiguousarray(a[...,::-1]),[cv2.IMWRITE_JPEG_QUALITY,q,cv2.IMWRITE_JPEG_OPTIMIZE,1])
    assert ok
    with rec.produce(f) as z:z.write(b)
    assert S.imgread(f).shape==a.shape
def basis(a):
    p=S.folder(a.scene,a.tag)
    rec.match(p/'verified.json',a.seal)
    pr=rec.verify(p)
    assert pr['request']['pin']==a.pin and pr['request']['code']==rec.sha(Path(S.__file__).resolve())
    d,test=S.testviews(a)
    assert pr['request']['test']==rec.sha(d/'verified.json')
    return p,d,test,pr
def preview(a):
    p,d,test,pr=basis(a)
    target=rec.checked(data.base()/'previews'/a.scene/a.tag)
    files=[]
    with (p/'per-view.csv').open() as f:rows=list(csv.DictReader(f))
    for j,v in enumerate(test['views']):
        ref=S.imgread(d/v['name']);w,q=(400,86) if j in (0,5) else (212,77)
        for method in ('GT','M0','SH1','SH3'):
            if method=='GT':x=ref
            else:
                r,=[m for m in rows if m['name']==v['name'] and m['method']==method]
                z=p/'frames'/f'{j:02d}-{method}'
                x=S.imgread(z.with_suffix('.png'))
                flt=np.load(z.with_suffix('.npy'),allow_pickle=False)
                assert S.sha(ref)==r['ref_sha'] and S.sha(flt)==r['image_sha']
                assert np.array_equal(S.u8(flt),x)
                assert int(np.square(x.astype('i4')-ref.astype('i4')).sum(dtype='i8'))==int(r['sse_integer'])
            dest=target/f'{j:02d}-{method}.jpg';thumb(dest,x,w,q);files.append(dest)
    train,src,_=Q.M.train(a.scene,a.pin)
    for j,v in enumerate(src):
        t=target/f'train{j}.jpg';thumb(t,S.imgread(train/v['name']),224,80);files.append(t)
    rec.seal(target,dict(score=a.seal,source='full-frame/area, JPEG previews only, never scored'),files)
    print('PREV5',len(files),sum(k.stat().st_size for k in files),rec.sha(target/'verified.json'))
def frustum(k,E,h,w,sources):
    # Conservative ideal pinhole overlap: any positive depth, no occlusion assumption.
    # Compare exact existence (intersections of half-lines) vs directional overlap at infinity.
    y,x=np.mgrid[:h,:w];P=np.stack((x,y,np.ones_like(x)),axis=-1)
    C=np.linalg.inv(E)[:3,3];D=(P@np.linalg.inv(k).T)@E[:3,:3]
    near=np.zeros((h,w),dtype='i2');far=near.copy()
    for r in sources:
        K=np.array(r['K']);e=np.array(r['E']);R=e[:3,:3]
        intercept=(C@R.T+e[:3,3])@K.T;slope=(D@R.T)@K.T
        lo=np.zeros((h,w));hi=np.full((h,w),np.inf)
        valid=np.ones_like(lo,dtype=bool);distant=valid.copy()
        z=intercept[2];dz=slope[...,2]
        for b,m in [(z,dz),(intercept[0],slope[...,0]),(r['width']*z-intercept[0],r['width']*dz-slope[...,0]),
              (intercept[1],slope[...,1]),(r['height']*z-intercept[1],r['height']*dz-slope[...,1])]:
            neg=m<-1.e-12;pos=m>1.e-12
            valid&=pos|neg|(b>0)
            distant&=pos
            lo[pos]=np.maximum(lo[pos],-b/m[pos]);hi[neg]=np.minimum(hi[neg],-b/m[neg])
        near+=valid&(hi>lo);far+=distant
    assert np.all(near>=far)
    return near,far
@torch.no_grad()
def audit(a):
    p,d,test,pr=basis(a)
    root=rec.checked(data.base()/'coverage'/a.scene/a.tag)
    a.colors='rgb1';a.sh=pr['request']['colors'];a.match=pr['request']['match']
    Q.M.configure();Q.precise()
    bank,unit=S.models(a)
    tr=Q.M.train(a.scene,a.pin)[1]
    with (p/'per-view.csv').open() as f:rows=list(csv.DictReader(f))
    out=[];allrows=[]
    for j,v in enumerate(test['views']):
        gt=S.imgread(d/v['name']);h,w=gt.shape[:2];k,E=S.camera(v,w,h)
        a1,a2=frustum(k,E,h,w,tr);signals={}
        for tag in ('M0','SH1','SH3'):
            r,=[m for m in rows if m['name']==v['name'] and m['method']==tag]
            x,A=S.draw(tag,bank[tag],k,E if tag=='M0' else Q.invert_unit(E,unit),w,h)
            rgb=Q.arr(x.clamp(0,1));alpha=Q.arr(A)
            assert S.sha(rgb)==r['image_sha'] and S.sha(alpha)==r['alpha_sha'],(v['name'],tag)
            sq=np.square(rgb.astype('f8')-gt.astype('f8')/255.).mean(-1)
            assert abs(-10.*math.log10(float(sq.mean()))-float(r['psnr']))<1.e-10
            signals[tag]=(alpha,sq)
        hit=signals['M0'][0]>=.5;k_hit=signals['SH1'][0]>=.5
        parts=dict(both=hit&k_hit,M_only=hit&~k_hit,K_only=~hit&k_hit,neither=~hit&~k_hit)
        assert (sum(m.astype('i2') for m in parts.values())==1).all()
        for who,mask in parts.items():
            s=dict(index=j,name=v['name'],part=v['part'],region=who,n=int(mask.sum()),fraction=float(mask.mean()))
            for tag,(alpha,sq) in signals.items():
                s[tag+'_sse']=float(sq[mask].sum(dtype='f8'))
                s[tag+'_mse']=float(sq[mask].mean()) if mask.any() else None
            allrows.append(s)
        for tag,(alpha,sq) in signals.items():
            out.append(dict(index=j,name=v['name'],group=v['part'],arm=tag,pixels=sq.size,
                psnr=-10.*math.log10(float(sq.mean())),hit=float((alpha>=.5).mean()),zero=float((alpha==0).mean()),
                below50_error=float(sq[alpha<.5].sum()/sq.sum()),zero_error=float(sq[alpha==0].sum()/sq.sum()),
                hit_both=float(parts['both'].mean()),meanofgt=float(gt.mean()/255.),
                overlap_possible=float((a1>0).mean()),overlap_infinity=float((a2>0).mean())))
        print('COVER5',v['name'],*[round(s['hit'],6) for s in out[-3:]],round(out[-1]['overlap_possible'],5),flush=True)
    rec.table(root/'coverage.csv',out);rec.table(root/'common.csv',allrows)
    rec.seal(root,dict(lock=a.seal,script=rec.sha(Path(__file__).resolve())),[root/'coverage.csv',root/'common.csv'])
    print('DIAG5',rec.sha(root/'verified.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('pin','scene','seal'):p.add_argument('--'+key,required=True)
    p.add_argument('--tag',default='full1');p.add_argument('--preview',action='store_true')
    a=p.parse_args();cv2.setNumThreads(1)
    (preview if a.preview else audit)(a)
