"""27I. Does motion actually carry calibrated relief, after removing a 2D camera warp?
All observations are stored historical observations or matched synthetic controls.
"""
from .r27_raw import *

def fingerprint(x):return hashlib.sha256(x.tobytes()).hexdigest()

def archived(n,entry,seed,mode):
    if seed==23:
        p=folder('R2')/'metrics'/('interface-v2' if n==24 else 'interface-dev')
    else:
        assert entry=='official' and seed in OLD
        p=folder('R3')/'metrics'/'interface'
    d=p/f'scan{n}'/entry/f'seed{seed}'/mode
    report=io.read(d/'complete.json');q=report['identity'];old=b24(n,'24D0')[1]['receipts'][0]
    assert (q['reference'],q['entry'],int(q['seed']),q['motion'])==(f'scan{n}',entry,seed,mode)
    assert (q['reference_sha256'],q['sha256_checkpoint'],q['input_sha256'])==(old['reference'],old['checkpoint'],old['source'])
    g=io.read(io.verified(d/'generated.json',report['generated']))
    metrics=io.read(io.verified(d/'metrics.json',report['metrics']))
    assert Path(g['folder']).name==g['folder'];cp=scoped(d/g['folder'])
    for f,h in [('generation.json','generation_sha256'),('conditioning.json','caption_sha256'),('conditioned.npz','conditioned_sha256')]:
        io.verified(cp/f,g[h])
    config=io.read(cp/'conditioning.json');sampler=config['sampler']
    assert float(sampler['trace_scale_factor'])==1.
    frames=[]
    for i in range(16):
        with Image.open(cp/f'frames/{i:03d}.png') as im:frames.append(np.asarray(im.convert('RGB')))
    frames=np.stack(frames)
    assert frames.shape==(16,256,256,3) and fingerprint(frames)==metrics['frame_digest']==io.read(cp/'generation.json')['frames_sha256']
    if seed in OLD:assert np.array_equal(frames,registry(n,seed,mode)['images'])
    with np.load(cp/'conditioned.npz') as f:
        K=f['K'];T0=f['c2w'];image=f['first_image_normalized']
        cmd=np.tile(np.eye(4),(16,1,1));cmd[:,0,3]=np.linspace(0,.38,16)*dict(positive=1,negative=-1,stationary=0)[mode]
        np.testing.assert_allclose(T0,cmd,atol=1.e-5)
        np.testing.assert_allclose(K,np.repeat(K[:1],len(K),axis=0),atol=.001)
        r=K[0]
    row=dict(entry=entry,seed=seed,motion=mode,reference=old['reference'],model=old['checkpoint'],scale=sampler['trace_scale_factor'],
         txt=hashlib.sha256(str(config['caption']).encode()).hexdigest(),net_image=fingerprint(image),pixels=fingerprint(frames),
         fx=float(r[0,0]),fy=float(r[1,1]),cx=float(r[0,2]),cy=float(r[1,2]),end=float(T0[-1,0,3]),
         receipt=io.sha(d/'complete.json'),generation=g['generation_sha256'],condition=g['conditioned_sha256'])
    return row,T0,frames

def split(points,K,E):
    # Source coordinates and prior z come from image 25 only. Y is a target correspondence.
    X,Y=points;P,z=project(K,E,X)
    keep=(P[:,0]>2)&(P[:,0]<253)&(P[:,1]>2)&(P[:,1]<253)&(z>.15)&(z<2.5)
    return P[keep],Y[keep],z[keep]

def matrices(P,K,z):
    # Tangent homography, plus the independent parallax of a camera-center displacement in mm.
    u,v=(P-np.array([128.,128.])).T/128.
    O=np.zeros(len(u));W=np.ones(len(u))
    H=np.stack([np.stack([W,u,v,O,O,O,u*u,u*v],1),np.stack([O,O,O,W,u,v,u*v,v*v],1)],1)
    X,Y=(P-K[:2,2]).T
    M=np.stack([np.stack([-W*K[0,0],O,X],1),np.stack([O,-W*K[1,1],Y],1)],1)*.001
    rho=1./z-np.median(1./z)
    return H,M,rho

def fitwarp(A,y,fit,val):
    X=A[fit];target=y[fit];r=np.ones(len(X))
    for it in range(6):
        lhs=(X.reshape(-1,X.shape[-1]).T*np.repeat(r,2))
        c=np.linalg.solve(lhs@X.reshape(-1,X.shape[-1])+1.e-8*np.eye(A.shape[-1]),lhs@target.ravel())
        err=np.linalg.norm(X@c-target,axis=1)
        r=np.minimum(1.,.6/np.maximum(err,.001))
    e=np.linalg.norm(A[val]@c-y[val],axis=1)
    return c,float(np.clip(e,0,3).mean()),float(np.median(e))

def parallax(P,Y,z,K):
    sel=((Y[:,0].astype(int)//16+2*(Y[:,1].astype(int)//16))%3)==0
    report=dict(support=len(P),held=int(sel.sum()),scoreable=0,motion=-1.,width=0.,plane=-1.,relief=-1.,wrong=-1.,
                gain=0.,negative=0.,delta=0.,pan=0.,tx=0.,ty=0.,tz=0.,med0=-1.,med1=-1.,rms=0.)
    if sel.sum()<64 or (~sel).sum()<128:return report
    H,M,rho=matrices(P,K,z);y=Y-P
    A=np.concatenate([H,M*rho[:,None,None]],2)
    g=np.random.default_rng(2709);false=np.concatenate([H,M*g.permutation(rho)[:,None,None]],2)
    b,e0,q0=fitwarp(H,y,~sel,sel)
    c,e,q=fitwarp(A,y,~sel,sel)
    wrong,ew,qw=fitwarp(false,y,~sel,sel)
    assert np.isfinite(c).all()
    # Pure horizontal parallax left after fitting the eight nuisance dimensions.
    D=H.reshape(-1,8);u=A[:,:,8].ravel()
    residual=u-D@np.linalg.lstsq(D,u,rcond=None)[0]
    report.update(scoreable=1,motion=float(np.median(np.linalg.norm(y,axis=1))),
                  width=float(np.quantile(rho,.9)-np.quantile(rho,.1)),plane=e0,relief=e,wrong=ew,
                  gain=e0-e,negative=e0-ew,delta=ew-e,pan=float(-b[0]),tx=c[-3],ty=c[-2],tz=c[-1],
                  med0=q0,med1=q,rms=float(30.*np.sqrt(2.*np.mean(residual**2))))
    return report
def test27i(K):
    g=np.random.default_rng(27);P=g.uniform(10.,245.,(4000,2))
    z=g.uniform(.65,1.1,len(P));Y=P.copy()
    for d in (-8.,0.,8.,30.):
        Y[:,0]=P[:,0]-.001*d*K[0,0]/z
        a=parallax(P,Y,z,K)
        assert abs(a['tx']-d)<.0001 and a['relief']<.0001
        Y[:,0]=P[:,0]-.001*d*K[0,0]/np.median(z)
        b=parallax(P,Y,z,K)
        assert abs(b['tx'])<.0001 and abs(b['gain'])<.0001

def movement(K,E,img,raw,net):
    U,V=matched(net,raw,K,E,img,'plain',center27(K,E))
    return points(raw,U,V)
def read27i(K,E,cloud):
    report=[];cameras=[]
    for method in ['src1','pooled','multi']:
        A,m=solve27(K,cloud[method])
        u=offset27(E,A)
        row=dict(method=method,admit=m['admit'],hits=m['valid'],fraction=m['rate'],center_error=m['err'],
                 horizontal=u[0],vertical=u[1],axial=u[2],spread=sep27(K,E,A))
        report.append(row);cameras.append(A if A is not None else np.full((4,4),np.nan))
    return report,cameras
def synth27i(n,K,E,G,reference,z0,w):
    # Independent small known baseline, physically rendered and a flat image pan of equal order.
    g=xy(256,256);a=T(w['K'][1])@torch.linalg.inv(T(K))
    u=mapxy(a,g)
    z=sampler(z0[1],u.contiguous()).cpu().numpy();P=g.cpu().numpy()
    assert np.all(z>.1)
    base=float(np.median(z))
    for tx in (0.,-2.,2.,-5.,5.,-8.,8.,-16.,16.,-30.,30.):
        L=E.copy();L[0,3]-=.001*tx
        target=picture(render0(calibration(K,L,256,256),G))
        flat=P.copy();flat[:,:,0]+=.001*tx*K[0,0]/base
        swipe=cv2.remap(reference,flat,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        # Ideal independent coordinate pairs evaluated without a learned flow or a PnP acceptance filter.
        for label in ('exact','exactpan','render','pan'):
            if label in ('exact','exactpan'):
                zz=z.copy() if label=='exact' else np.full_like(z,base)
                Y=P.copy();Y[:,:,0]-=.001*tx*K[0,0]/zz
                good=(Y[:,:,0]>2)&(Y[:,:,0]<253)
                y,x=np.mgrid[:256,:256];good&=(x%3==1)&(y%3==1)
                yield label,tx,None,(P[good],Y[good],z[good].astype(float))
            else:yield label,tx,(target if label=='render' else swipe),None
@torch.inference_mode()
def run(n,out,net,mode):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out27(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n);bank=realbank(w,z0)
    K,E=lens(n,25,1.,256);test27i(K);reference=reference27(n)
    A=[];P=[];D=[];cams=[];files={};checks={}
    def analyze(cfg,pic,pairs):
        if pic is not None:
            cloud=movement(K,E,pic,bank,net)
            pairs=split(cloud['src1'],K,E)
            v,poses=read27i(K,E,cloud)
            for x,A0 in zip(v,poses):
                P.append(dict(**cfg,idx=len(P),**x));cams.append(A0)
        A.append(dict(**cfg,**parallax(*pairs,K)))
    def save():
        for f,v in [('condition',D),('relief',A),('pose',P)]:
            if v:table(d/(f+'.csv'),v)
        io.npz_atomic(d/'camera.npz',A=np.stack(cams))
        io.put(d/'progress.json',dict(scan=n,rows=len(A),pose=len(P),seconds=time.monotonic()-t))
        print('RELIEF',n,mode,len(A),len(P),round(time.monotonic()-t,1),flush=True)
    if mode=='archive':
        for entry,seeds in [('official',(23,*OLD)),('adapter',(23,)),('adapter-caption',(23,))]:
            for seed in seeds:
                for direction in MOTION:
                    row,T0,images=archived(n,entry,seed,direction)
                    D.append(dict(scan=n,**row))
                    for i in IDS4:
                        cfg=dict(scan=n,entry=entry,seed=seed,mode=direction,frame=i,intent=1000.*float(T0[i,0,3]),image=fingerprint(images[i]))
                        analyze(cfg,images[i],None)
                    save()
        assert len(D)==15 and len(A)==60 and len(P)==180
    else:
        for i,(kind,tx,img,pairs) in enumerate(synth27i(n,K,E,G,reference,z0,w)):
            cfg=dict(scan=n,entry=kind,seed=0,mode='controlled',frame=i,intent=tx,image='ideal' if img is None else fingerprint(img))
            analyze(cfg,img,pairs)
            if i%4==3:save()
        assert len(A)==44 and len(P)==66
    for p in d.iterdir():
        if p.suffix in ('.csv','.npz'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),model=SHA,mode=mode,
             base=b24(n,'24D0')[2],K=K.tolist(),images=len(D),rows=len(A),poses=len(P),seconds=time.monotonic()-t))
    print('DONE',n,mode,len(A),len(P),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',choices=['archive','controls'],required=True);a=p.parse_args();net=getnet()
    for n in a.scan:run(n,a.out,net,a.mode)
