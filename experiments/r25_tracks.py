"""25A3. Measure identity, known pose and fitted-pose RGB readout separately.
No additional photo, held-out view, scanner identity or label is used.
"""
from .r25_options import *
from itertools import combinations
def project(K,E,X):
    q=X@E[:3,:3].T+E[:3,3];p=q@K.T
    return p[:,:2]/np.maximum(p[:,2:],1.e-8),q[:,2]
def undo(K,E,uv,z):
    return (np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T*z[:,None]-E[:3,3])@E[:3,:3]
def gray(img):return cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
def picture(view):return bytes_rgb(view).cpu().numpy()
def features(pic,sift):
    key,x=sift.detectAndCompute(gray(pic),None)
    p=np.array([k.pt for k in key],dtype=np.float32).reshape(-1,2)
    if x is None:x=np.zeros((0,128),np.float32)
    return p,x
def source_features(w,z0,sift):
    references=[]
    for a,k,e,z in zip(w['rgb'],w['K'],w['E'],z0):
        p,x=features(a,sift)
        d=cv2.remap(z.cpu().numpy(),p.reshape(-1,1,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel()
        references.append((undo(k,e,p,d),x))
    return references
def outside_pose(J,K,exclusion,references,sift):
    matches=[];p,y=features(J,sift)
    if len(y)>1:
        bf=cv2.BFMatcher(cv2.NORM_L2)
        for X,x in references:
            for a,b in bf.knnMatch(x,y,k=2):
                if a.distance>=.78*b.distance:continue
                u,v=p[a.trainIdx]
                if exclusion[int(v),int(u)]:continue
                matches.append((a.distance/b.distance,int(u)//3,int(v)//3,X[a.queryIdx],p[a.trainIdx]))
    kept={}
    for r in sorted(matches,key=lambda a:a[0]):kept.setdefault(r[1:3],r)
    m=list(kept.values())
    val=np.array([((e[1]//4+2*(e[2]//4))%3==0) for e in m],dtype=bool)
    stat=dict(sift=len(p),distinct=len(m),train=int((~val).sum()),check=int(val.sum()),inlier=0,held=0,pass_pose=0)
    if val.sum()<12 or (~val).sum()<12:return None,stat
    X=np.stack([e[3] for e in m]).astype(np.float64)
    Y=np.stack([e[4] for e in m]).astype(np.float64)
    cv2.setRNGSeed(2503)
    ok,r,t,inliers=cv2.solvePnPRansac(X[~val],Y[~val],K,None,iterationsCount=600,reprojectionError=2.,
        confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<12:return None,stat
    stat['inlier']=len(inliers)
    ix=inliers.ravel()
    r,t=cv2.solvePnPRefineLM(X[~val][ix],Y[~val][ix],K,None,r,t)
    e=np.eye(4);e[:3,:3]=cv2.Rodrigues(r)[0];e[:3,3]=t.ravel()
    uv,d=project(K,e,X[val])
    supported=(d>.01)&(np.linalg.norm(uv-Y[val],axis=1)<=1.5)
    stat['held']=int(supported.sum());stat['pass_pose']=int(supported.sum()>=12 and supported.mean()>=.5)
    return (e if stat['pass_pose'] else None),stat
def roi(K,E,X):
    p,z=project(K,E,X);u=np.rint(p[z>.01]).astype(int)
    inside=(u>=0).all(1)&(u<256).all(1)
    region=np.zeros((256,256),np.uint8);x,y=u[inside].T;region[y,x]=255
    return cv2.dilate(region,np.ones((5,5),np.uint8))
def match(a,b,m,n):
    x=gray(a);y=gray(b)
    p=cv2.goodFeaturesToTrack(x,80,.012,2.,mask=m,blockSize=3)
    if p is None:return np.empty((0,2)),np.empty((0,2))
    args=dict(winSize=(11,11),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.001))
    q,s,e=cv2.calcOpticalFlowPyrLK(x,y,p,None,**args)
    u,back,_=cv2.calcOpticalFlowPyrLK(y,x,q,None,**args)
    p=p[:,0];q=q[:,0]
    ok=(s.ravel()>0)&(back.ravel()>0)&(np.linalg.norm(u[:,0]-p,axis=-1)<.65)&(e.ravel()<=20.)
    ok&=(q>=1).all(1)&(q<255).all(1)&(np.linalg.norm(p-q,axis=-1)>=4.)
    i,j=np.rint(q[ok]).astype(int).T;inside=n[j,i]>0
    return p[ok][inside],q[ok][inside]
def hull(u):
    if len(u)<3:return 0.
    return float(cv2.contourArea(cv2.convexHull(np.ascontiguousarray(u,dtype=np.float32))))
def triangulate(pair,a,b,X):
    L,R=pair
    if len(a)==0 or L[1] is None or R[1] is None:
        return dict(num=0,area=0.,correct=0,verified=0,accept=0)
    h=cv2.triangulatePoints(L[0]@L[1][:3],R[0]@R[1][:3],a.T.astype(float),b.T.astype(float)).T
    y=h[:,:3]/np.where(abs(h[:,3:])>1.e-8,h[:,3:],1.e-8)
    valid=np.isfinite(y).all(1)
    for (K,E),p in zip(pair,(a,b)):
        q,z=project(K,E,y)
        valid&=(z>.01)&(np.linalg.norm(q-p,axis=1)<=1.)
    d=cKDTree(X).query(y[valid])[0]
    ids=np.flatnonzero(valid)[d<=.005]
    area=min(hull(a[ids]),hull(b[ids]))
    return dict(num=int(valid.sum()),area=area,correct=len(ids),verified=0,accept=int(len(ids)>=3 and area>=4.))
def occupied(m,z,uv,depth):
    i,j=np.rint(uv).astype(int).T
    ok=(i>=0)&(i<256)&(j>=0)&(j<256)&(depth>.01)
    out=ok.copy();out[ok]=m[j[ok],i[ok]]&(np.abs(z[j[ok],i[ok]]-depth[ok])<=.005)
    return out
def control(frame,mode,s):
    q=frame.astype(np.float32)/255.
    if mode.endswith('tone'):
        q=np.clip(q**(1.08 if s%2 else .92)*np.array([1.015,.98,1.01]),0.,1.)
    return np.rint(255.*q).astype(np.uint8)
def compare_route(n,j,v,pairset,G,P,X,src,sift):
    poses=[];result=[];A={};U={};Z={};M={};protect={};K={};E={};buffer={}
    for s in sorted(set(t for pair in pairset for t in pair)):
        K[s],E[s]=lens(n,v,POSES[s],256)
        cam=calibration(K[s],E[s],256,256)
        a=render0(cam,G);b=render0(cam,P)
        mask,diff,valid=delta(a,b)
        M[s]=mask.cpu().numpy();Z[s]=b['depth'].cpu().numpy();U[s]=roi(K[s],E[s],X)
        protect[s]=cv2.dilate(U[s],np.ones((17,17),np.uint8))
        buffer[s]=picture(a),picture(b)
    for kind in ('empty','add','empty_tone','add_tone'):
        pics={s:control(buf[int(kind.startswith('add'))],kind,s) for s,buf in buffer.items()}
        estimates={}
        for s,J in pics.items():
            e,st=outside_pose(J,K[s],protect[s],src,sift)
            er=float(np.linalg.norm(project(K[s],E[s],X)[0]-project(K[s],e,X)[0],axis=1).mean()) if e is not None else -1.
            estimates[s]=e
            poses.append(dict(scan=n,task=j,cam=v,step=s,example=kind,reproj=er,**st))
        for t,u in pairset:
            A1,d1=project(K[t],E[t],X);B1,d2=project(K[u],E[u],X)
            valid=occupied(M[t],Z[t],A1,d1)&occupied(M[u],Z[u],B1,d2)&(np.linalg.norm(A1-B1,axis=1)>=4.)
            perfect=triangulate([(K[t],E[t]),(K[u],E[u])],A1[valid],B1[valid],X)
            p,q=match(pics[t],pics[u],U[t],U[u])
            for status,poses1 in [('fixed',E),('estimated',estimates)]:
                data=triangulate([(K[t],poses1[t]),(K[u],poses1[u])],p,q,X)
                # Pixel tracking and the RGB decision never see depth. Verify identity after a positive decision.
                if kind.startswith('add') and data['accept']:
                    it,jt=np.rint(p).astype(int).T;iu,ju=np.rint(q).astype(int).T
                    f=M[t][jt,it]&M[u][ju,iu]
                    true=triangulate([(K[t],poses1[t]),(K[u],poses1[u])],p[f],q[f],X)
                    data['verified']=true['accept']
                result.append(dict(scan=n,task=j,cam=v,a=t,b=u,example=kind,method=status,
                    pose=int(poses1[t] is not None and poses1[u] is not None),
                    ideal=perfect['accept'],visible=perfect['correct'],tracks=len(p),**data))
    return poses,result
@torch.no_grad()
def run(n,out,src,prior):
    st=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out25(n,out);w,z0,G,Q=seed_scene(n);files={}
    tasks=rows(verified25(n,src,'tasks.csv'));views=rows(verified25(n,src,'views.csv'))
    sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.02)
    real=source_features(w,z0,sift);P=[];B=[];S=[]
    for r in tasks:
        if not int(r['admit']):continue
        j=int(r['task']);p=verified25(n,src,r['source'])
        with np.load(p) as z:
            block=tuple(T(z[k]) for k in 'XQSCA');X=z['X'].astype(float)
        obj=fuse([G,block]);assert digest(obj)==r['action'] and digest(G)==r['restore']
        for v in TARGETS:
            if v==int(r['cam']):continue
            sc={h:[int(x['step']) for x in views if int(x['task'])==j and int(x['h'])==h and int(x['cam'])==v and int(x['ok'])] for h in (H,256)}
            if min(map(len,sc.values()))<2:continue
            poses,rep=compare_route(n,j,v,list(combinations(sc[256],2)),G,obj,X,real,sift)
            P.extend(poses);B.extend(rep)
            for a,b in combinations(sc[256],2):
                for method in ('fixed','estimated'):
                    R={r0['example']:r0 for r0 in rep if (r0['a'],r0['b'],r0['method'])==(a,b,method)}
                    ideal=R['add']['ideal'];pose=all(x['pose'] for x in R.values())
                    hit=R['add']['verified'];hit2=R['add_tone']['verified']
                    fp=max(R[k]['accept'] for k in ('empty','empty_tone'))
                    S.append(dict(scan=n,task=j,cam=v,a=a,b=b,method=method,ideal=ideal,pose=int(pose),
                             hit=hit,tone=hit2,fp=fp,ok=int(ideal and pose and hit and hit2 and not fp)))
        for name,r1 in [('tracks',B),('poses',P),('summary',S)]:table(d/(name+'.csv'),r1)
        io.put(d/'progress.json',dict(scan=n,last=j,prior=prior))
        print('READ',n,j,len(S),sum(x['ok'] for x in S),round(time.monotonic()-st,2),flush=True)
    if S:
        for name in ('tracks','poses','summary'):files[name+'.csv']=io.sha(d/(name+'.csv'))
    assert len(B)==4*len(S) and sum(int(x['admit']) for x in tasks)==len(set(y['task'] for y in S))
    io.put(d/'sealed.json',dict(scan=n,src=src,prior=prior,files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-st,
             reads=len(S),accepted={k:len({x['task'] for x in S if x['ok'] and x['method']==k}) for k in ('fixed','estimated')}))
    print('DONE',n,len(P),len(B),len(S),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25A2');p.add_argument('--out',default='25A3');a=p.parse_args()
    prior=lock25(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)
