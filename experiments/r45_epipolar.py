"""45A6. Source stereo only. There is no surface prediction or referee in the disparity search."""
from . import r45_calibration as C
from .r45_calibration import A,P,R,rec,sh,SOURCES,PINS,triangulate,np,cv2,argparse,time,gc
from .r45_paths import L,rk
from . import r41_triplet as K41
from pathlib import Path
DELTA=384
def unit(a):
    assert np.linalg.norm(a)>1.e-8
    return a/np.linalg.norm(a)
def transform(x,H):
    p=np.column_stack([x,np.ones(len(x))])@H.T
    return p[:,:2]/p[:,2:3]
def rectify(ka,kb,ea,eb,shape):
    h,w=shape
    x=unit(P.center(eb)-P.center(ea))
    y=unit(np.cross(ea[2,:3]+eb[2,:3],x));z=unit(np.cross(x,y))
    basis=np.stack([x,y,z])
    f=.85*min(ka[0,0],ka[1,1],kb[0,0],kb[1,1])
    G=[np.diag([f,f,1.])@basis@e[:3,:3].T@np.linalg.inv(k) for k,e in ((ka,ea),(kb,eb))]
    a=np.array([[(w-1)/2.,(h-1)/2.]])
    c=np.stack([transform(a,v)[0] for v in G])
    out=[]
    for i,H in enumerate(G):
        m=np.eye(3);m[0,2]=a[0,0]-c[i,0];m[1,2]=a[0,1]-c[:,1].mean()
        out.append(m@H)
    return out
def costs(a,b):
    # Negative offsets are legitimate after per-camera horizontal shifts.
    p=cv2.StereoSGBM_create(minDisparity=-DELTA,numDisparities=2*DELTA,blockSize=5,P1=8*25,P2=32*25,
        disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=12,speckleWindowSize=50,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    pad=lambda x:np.pad(x,((0,0),(DELTA,DELTA)),mode='constant')
    return p.compute(pad(a),pad(b))[:,DELTA:-DELTA].astype('f4')/16.
def match(images,H):
    h,w=images[0].shape[:2];assert (h,w)==(1164,1552)
    warp=lambda im,m:cv2.warpPerspective(im,m,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    a,b=[warp(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),m) for x,m in zip(images,H)]
    masks=[cv2.erode(warp(np.full((h,w),255,'u1'),m),np.ones((11,11),'u1')) for m in H]
    raw=costs(a,b);inv=costs(b,a)
    yf,xf=np.mgrid[5:h-5:3,5:w-5:3].astype('f4')
    f=raw[5:h-5:3,5:w-5:3]
    u=np.stack([xf,yf],2);v=np.stack([xf-f,yf],2)
    def read(z,q):return cv2.remap(z,q,None,cv2.INTER_LINEAR)
    valid=(np.abs(f)<DELTA-1)&(read(masks[0],u)==255)&(read(masks[1],v)==255)&(v[:,:,0]>=5)&(v[:,:,0]<w-5)
    g=read(inv,v);fb=np.abs(f+g)
    both=valid&(np.abs(g)<DELTA-1)&(fb<=1.)
    def patch(x,y):
        val=np.stack([read(x,y+np.array([dx,dy],'f4'))[both] for dx in range(-3,4) for dy in range(-3,4)],axis=1).astype('f4')
        val-=np.mean(val,axis=1,keepdims=True)
        sd=np.sqrt((val**2).mean(1))
        return sd,val/np.maximum(sd[:,None],1.e-6)
    x,z=patch(a,u);y,t=patch(b,v)
    score=(z*t).mean(1);ok=(x>=5)&(y>=5);keep=ok&(score>=.8)
    left,right=[transform(q[both][keep],np.linalg.inv(m)) for q,m in zip([u,v],H)]
    return left,right,fb[both][keep],score[keep],dict(positions=int(valid.size),inside=int(valid.sum()),mutual=int(both.sum()),
         textured=int(ok.sum()),accepted=int(keep.sum()))
def pull(n):
    s=Path(__import__('os').environ['R41'])/f'handoff/inputs/scan{n}.json'
    name,(K,E,ims,_),meta=K41.read_inputs(s)
    assert name==f'scan{n}' and meta['aperture']=='matched' and len(ims)==3
    return np.asarray(K,'f8'),np.asarray(E,'f8'),ims,meta
def folder(n,t):return A.path(n,t,'45A-epipolar')
def book(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45A-epipolar-lock'/t)
def run(n,t):
    K,E,ims,meta=pull(n);d=folder(n,t)
    req=dict(scan=n,tag=t,source=meta,disparity=DELTA,mode='SGBM3way',version=cv2.__version__,**A.meta(__file__,K41.__file__,C.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);tic=time.monotonic();entries=[];data={}
    for ref in (1,0,2):
        a,b=[i for i in range(3) if i!=ref]
        H=rectify(K[a],K[b],E[a],E[b],ims[0].shape[:2])
        u,v,fb,ncc,counts=match([ims[a],ims[b]],H)
        x,ok,err,angle=triangulate(a,b,u,v,K,E)
        if len(x):
            delta=np.abs(transform(u,H[0])[:,1]-transform(v,H[1])[:,1]);assert np.max(delta)<1.e-6
        key=SOURCES[ref];label='r'+str(key)+'_'
        entries.append(dict(scan=n,ref=key,left=SOURCES[a],right=SOURCES[b],**counts,good=int(ok.sum())))
        pack=dict(x=x,good=ok,err=err,angle=angle,pointsA=u,pointsB=v,mutual=fb,ncc=ncc,transforms=np.stack(H))
        data.update({label+k:z for k,z in pack.items()})
        print('RECTIFIED',n,key,counts['mutual'],counts['accepted'],ok.sum(),round(time.monotonic()-tic,1),flush=True)
    rec.table(d/'summary.csv',entries)
    rk.pack(d/'stereo.npz',**data);assert L.digest(data)==L.digest(rk.arr(d/'stereo.npz'))
    rec.seal(d,req,[d/f for f in ('request.json','summary.csv','stereo.npz')],identity=L.digest(data),rows=entries,seconds=time.monotonic()-tic)
    rec.verify(d,req)
def seal(t):
    b=book(t);pins={};items=[]
    for n in rec.DEV:
        p=folder(n,t);q=rec.verify(p);req=q['request']
        assert req['commit']==A.meta()['commit'] and req['scan']==n and req['tag']==t
        assert len(q['rows'])==3
        pins[str(n)]=rec.sha(p/'verified.json');items+=q['rows']
    rec.table(b/'summary.csv',items);rec.seal(b,dict(tag=t,book=pins,**A.meta(__file__)),[b/'summary.csv']);rec.verify(b)
    print('STEREO_LOCK',rec.sha(b/'verified.json'),sum(x['good'] for x in items),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    p.add_argument('--seal',action='store_true');a=p.parse_args();cv2.setNumThreads(1);cv2.setRNGSeed(601)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan
        for n in a.scan:run(n,a.tag);gc.collect()
