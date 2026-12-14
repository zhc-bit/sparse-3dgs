"""Read-only validation process. This is the only pre-scoring R39 entry point that looks at R34 artifacts."""
from .r39_motion import *
from .r39_measure import load39photos
from .r34_photo import original34,source,get,receipt
from .r32_sources import _read
def check39(n,src,parent,tag,lock):
    if saved39(n,tag,lock,['audit']):return
    t=time.monotonic();d=out39(n,tag);files={};rows=[]
    w=get39(n,src,'evidence')
    K,E,imgs,hs=load39photos(n,src)
    (a,b,photos,h),size,ref=original34(n,True)
    for j,p in enumerate(photos):
        rgb=_read(scoped(Path(p)),3);v=abs(imgs[j].astype('i4')-rgb.astype('i4'))
        rows.append(dict(scan=n,view=SOURCES[j],n=int((v.max(-1)>0).sum()),peak=int(v.max()),mean=float(v.mean()),
            focal=float(K[j,0,0]),ref=float(a[j,0,0]),dK=float(abs(K[j]-a[j]).max()),dE=float(abs(E[j]-b[j]).max())))
    table(d/'pixels.csv',rows)
    s,c,m=source(n,'34E')
    W=get(n,s,'full_std');A=get(n,c,'anchors');Z=get(n,c,'cross');old=get(n,m,'middle')
    assert receipt(n,s)[1]['pixels']==h
    dz=abs(w['z']-W['z'])*1000.
    cx=abs(w['center']-Z['z'])*1000.
    end=abs(state39(n,w,parent,'Atlas')['z']-old['z'])*1000.
    rec=dict(scan=n,policy=receipt39(n,src)[1]['policy'],pixels=sum(x['n'] for x in rows),
        processed=int((w['rgb']!=W['rgb']).sum()),K=float(abs(w['K']-W['K']).max()),E=float(abs(w['E']-W['E']).max()),
        init=float(dz.mean()),init95=float(np.quantile(dz,.95)),initMax=float(dz.max()),initialN=int(np.count_nonzero(dz)),
        gt0=int(A['keep'].sum()),anchors=int(w['keep'].sum()),flip=int((w['keep']!=A['keep']).sum()),
        cross=float(cx.mean()),cross95=float(np.quantile(cx,.95)),crossMax=float(cx.max()),move=float(end.mean()),
        move95=float(np.quantile(end,.95)),moveMax=float(end.max()))
    table(d/'change.csv',[rec])
    print('CHECK39',rec,flush=True)
    finish39(n,tag,d,files,__file__,t,src=src,parent=parent,reference={x:receipt(n,x)[2] for x in (s,c,m)},
        arms=['audit'],lock=lock,files34=ref)
if __name__=='__main__':
    a,ns=args39(['parent']);torch.set_num_threads(2);cv2.setNumThreads(1)
    src=receipt39(ns[0],a.parent)[1]['src'];lock=freeze39([src,a.parent],ns)
    for n in a.scan:check39(n,src,a.parent,a.out,lock)
