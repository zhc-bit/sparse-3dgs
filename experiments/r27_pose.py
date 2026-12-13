"""27E1. Fit unknown camera pose away from a proposed layer using the complete three-photo scene.
A fixed nonzero starting error separates the pose problem from known-camera template matching.
"""
from .r27_archived import *
from .r27_match import verified27
from scipy.spatial.transform import Rotation
from .r25_dense import MODES as OLD_CASES
CASES=(*OLD_CASES,'minus17','plus17','tint','novel','paint')
def move27(B,E,mm):
    X,Q,S,C,A=B
    center=T(-E[:3,3]@E[:3,:3])
    ray=(X-center)/((X-center)@T(E[2,:3]))[:,None]
    return X+(.001*mm)*ray,Q,S,C,A
def primary(n,src):
    views=rows(verified25(n,src,'views.csv'))
    for j,B,X,r in task_list(n,src):
        eligible={};cam=int(r['cam'])
        for v in TARGETS:
            if v==cam:continue
            C={h:{int(x['step']):int(x['count']) for x in views if int(x['task'])==j and int(x['h'])==h and int(x['cam'])==v and int(x['ok'])} for h in [H,256]}
            if min(map(len,C.values()))<2:continue
            for a,b in combinations(C[256],2):eligible[v,a,b]=min(C[256][a],C[256][b])
        yield j,B,X,r,max(eligible,key=eligible.get)
def stimuli(n,j,B,X,v,a,b,G,cam):
    V=alternatives(B,cam)
    cache=frames(n,v,[a,b],G,V,X);out=[]
    for side,idx in enumerate([a,b]):
        f=cache[idx];A=f['images'];K,E=f['K'],f['E']
        d={t:stimulus(A,t,side==0,25*10**6+n*10000+j*100+side) for t in OLD_CASES}
        def image(T0):return picture(render0(calibration(K,E,256,256),fuse([G,T0])))
        d['minus17']=image(move27(B,cam,-17));d['plus17']=image(move27(B,cam,17))
        # Leave the geometry unchanged and alter local appearance without an occluding layer.
        u=cv2.dilate(f['M'].astype('u1'),np.ones((5,5),'u1'))>0
        tint=A['empty'].copy();tint[u]=np.clip(tint[u].astype(float)*.92+np.array([27.,3.,-11.]),0.,255.)
        d['tint']=tint
        # A second unmodelled surface pigment. It is never an inference template.
        Y,Q,S,C,O=B
        col=(.5+.28*torch.cos(Y[:,[2,0,1]]*320+Y[:,[1,2,0]]*155)).clamp(0.,1.)
        d['novel']=image((Y,Q,S,col,O))
        # Copy the first-view appearance at fixed image coordinates, irrespective of the camera.
        if not side:mask=f['M'];patch=A['add'][mask]
        deco=A['empty'].copy();deco[mask]=patch;d['paint']=deco
        out.append(dict(K=K,E=E,case=d,mask=f['M']))
    return out
def perturb(E,side):
    # At least 18 mm translation and approximately 1.5 degrees. Not available to the estimator.
    sign=-1 if side==0 else 1
    M=np.eye(4);M[:3,:3]=Rotation.from_rotvec(np.array([.012,-.022,.008])*sign).as_matrix()
    M[:3,3]=np.array([-.018,.009,.004])*sign
    return M@E
def estimate(net,K,init,img,G,X,scale=1,margin=27):
    # Use the background only. Neither target camera nor reference pose enters the solve.
    ref=render0(calibration(K,init,256,256),G);g=xy(256,256)
    blocked=cv2.dilate(roi(K,init,X),np.ones((2*margin+1,2*margin+1),'u1'))>0
    views=[picture(ref),img]
    for i in range(2):
        views[i]=views[i].copy()
        # Remove the disputed observation from matching and the validation pool.
        views[i][blocked]=127
    pair=[(K,init)]*2
    F,R=flowbank(net,pair,views,[[0.],[0.]],scale)
    q,ok=F[0];fb=reciprocity(F[0],R[0],g)
    y,x=np.mgrid[:256,:256]
    mask=(ref['alpha']>.97)&(ref['depth']>.05)&(fb<.75)&ok&~T(blocked,torch.bool)
    mask=mask&(sampler(T(blocked),q.contiguous())<.01)
    mask=mask.cpu().numpy()&(y%3==1)&(x%3==1)
    val=mask&(((y//16+2*(x//16))%3)==0)
    fit=mask&~val
    uv=g.cpu().numpy();z=ref['depth'].cpu().numpy();Q=q.cpu().numpy()
    diag=dict(points=int(mask.sum()),train=int(fit.sum()),check=int(val.sum()),inliers=0,valid=0,err=-1.,p90=-1.,admit=0,
                excluded=int(blocked.sum()))
    if val.sum()<64 or fit.sum()<128:return None,diag
    X0=undo(K,init,uv[fit],z[fit]);Y=Q[fit].astype(float)
    cv2.setRNGSeed(2705)
    ok,r,t,k=cv2.solvePnPRansac(X0,Y,K,None,iterationsCount=300,reprojectionError=1.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or k is None or len(k)<96:return None,diag
    use=k.ravel();diag['inliers']=len(use)
    r,t=cv2.solvePnPRefineLM(X0[use],Y[use],K,None,r,t)
    A=np.eye(4);A[:3,:3]=cv2.Rodrigues(r)[0];A[:3,3]=t.ravel()
    u,d=project(K,A,undo(K,init,uv[val],z[val]))
    err=np.linalg.norm(Q[val]-u,axis=-1)
    valid=(d>.05)&(err<=1.5)
    diag.update(valid=int(valid.sum()),err=float(np.median(err)),p90=float(np.quantile(err,.9)),admit=int(valid.sum()>=64 and valid.mean()>=.6))
    return (A if diag['admit'] else None),diag
def measured(X,K,E,ex):
    if ex is None:return -1.,-1.,-1.
    r=ex[:3,:3]@E[:3,:3].T
    t=ex[:3,3]-r@E[:3,3]
    err=np.linalg.norm(project(K,ex,X)[0]-project(K,E,X)[0],axis=-1)
    return float(np.mean(err)),float(np.linalg.norm(t)*1000.),float(np.linalg.norm(Rotation.from_matrix(r).as_rotvec())*180./np.pi)
@torch.inference_mode()
def run(n,out,net,src='25A2'):
    d=out27(n,out);t=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(1);precision()
    w,z0,G,Q=seed_scene(n);report=[];files={}
    ref={}
    if b27(n,'27C1')[1]['files']:
        ref={(int(x['task']),x['case']):x['input_sha'] for x in rows(verified27(n,'27C1','audit.csv')) if int(x['primary'])}
    for j,B,X,r,(v,a,b) in primary(n,src):
        E0=Q[int(r['cam'])][-1];assert digest(fuse([G,B]))==r['action']
        vals=stimuli(n,j,B,X,v,a,b,G,E0);record={}
        for cond in CASES:
            imgs=[f['case'][cond] for f in vals];check=hashlib.sha256(np.stack(imgs).tobytes()).hexdigest()
            if cond in OLD_CASES:assert check==ref[j,cond]
            for side,o in enumerate(vals):
                K,E=o['K'],o['E'];ini=perturb(E,side)
                A,diag=estimate(net,K,ini,imgs[side],G,X)
                before=measured(X,K,E,ini)[0]
                px,mm,ang=measured(X,K,E,A)
                report.append(dict(scan=n,task=j,cam=v,a=a,b=b,side=side,case=cond,hash=check,coarse_px=before,px=px,mm=mm,deg=ang,**diag))
                record[cond+str(side)]=A if A is not None else np.full((4,4),np.nan)
        name='pose'+str(j)+'.npz'
        io.npz_atomic(d/name,**record);files[name]=io.sha(d/name)
        table(d/'poses.csv',report);io.put(d/'progress.json',dict(scan=n,task=j,files=files))
        print('POSE',n,j,len(report),sum(x['admit'] for x in report),round(time.monotonic()-t,1),flush=True)
    if report:files['poses.csv']=io.sha(d/'poses.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,records=len(report),source=b25(n,src)[2],audit=b27(n,'27C1')[2],model=SHA,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='27E1')
    a=p.parse_args();net=getnet()
    for n in a.scan:run(n,a.out,net)
