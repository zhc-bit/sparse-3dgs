"""25A4. Rigid RGB transfer with a calibrated camera. No oracle inserted into the reader."""
from .r25_tracks import *
MODES=('add','tone','texture','blur','empty','emptytone','blink','near','far')
METRICS=('single','both','rgb_change','plane','paired','shared')
DST=np.arange(-30,30.1,2.5)
def alternatives(B,E):
    X,Q,S,C,A=B
    # Same texture in camera-independent chart coordinates.
    Xmm=X*1000.
    pigment=(.36*torch.sin(Xmm[:,[0,1,2]]*.71+Xmm[:,[1,2,0]]*.36)+.5).clamp(0,1)
    tex=(X,Q,S,pigment,A)
    center=T(-E[:3,3]@E[:3,:3])
    ray=(X-center)/((X-center)@T(E[2,:3]))[:,None]
    return dict(add=B,texture=tex,near=(X-.03*ray,Q,S,C,A),far=(X+.03*ray,Q,S,C,A))
def normalize(Y,O,M):
    r=cv2.dilate(M.astype('u1'),np.ones((25,25),np.uint8))>0
    r&=cv2.dilate(M.astype('u1'),np.ones((9,9),np.uint8))==0
    y=Y.astype(float);x=O.astype(float)
    if r.sum()<32:return y
    mu=y[r].mean(0);q=x[r].mean(0)
    scale=np.clip(((x[r]-q)*(y[r]-mu)).mean(0)/((y[r]-mu).var(0)+1.),.6,1.6)
    return np.clip((y-mu)*scale+q,0,255)
def evidence(Y,O,A,M):
    x=normalize(Y,O,M)
    f=lambda m:float(np.abs(m[M]).mean()) if M.any() else 0.
    base=f(x-O);layer=f(x-A);sep=f(A.astype(float)-O)
    return x,(base-layer)/max(1.,sep),int(base>=max(5.,sep*.25)),base,sep
def stimulus(images,name,first,seed):
    if name=='blink':return images['add'] if first else images['empty']
    if name=='blur':
        rng=np.random.default_rng(seed)
        return np.rint(np.clip(cv2.GaussianBlur(images['add'].astype(float),(5,5),.85)+rng.normal(0,2.,images['add'].shape),0,255)).astype(np.uint8)
    if name in ('tone','emptytone'):
        return control(images['add' if name=='tone' else 'empty'],'tone',int(first))
    return images[name]
def grid(K,E,X,A,Z):
    uv,z=project(K,E,X)
    return uv,z,occupied(A,Z,uv,z)
def make_probes(u,v,X):
    K,E,a=u['K'],u['E'],u['uv'];b=v['uv']
    ok=u['occ']&v['occ']&(np.linalg.norm(a-b,axis=1)>=4.)
    ix=np.flatnonzero(ok)
    _,idx=np.unique(np.rint(a[ix]).astype(int),axis=0,return_index=True)
    ix=ix[idx]
    rays=(X[ix]+E[:3,3]@E[:3,:3])/u['z'][ix,None]
    cloud=X[ix][None,:,:]+.001*DST[:,None,None]*rays[None,:,:]
    q,d=project(v['K'],v['E'],cloud.reshape(-1,3))
    q=q.reshape(len(DST),len(ix),2)
    same=((q>=1.).all((0,2))&(q<255.).all((0,2))&(d.reshape(len(DST),len(ix))>.01).all(0))
    return a[ix][same].astype('f'),q[:,same].astype('f')
def transfer(a,b,G):
    p,q=G
    if len(p)<12:return dict(points=len(p),best=99.,zero=-1.,margin=-99.,plane=0)
    u=cv2.remap(a.astype('f'),p.reshape(1,-1,2),None,cv2.INTER_LINEAR)
    v=cv2.remap(b.astype('f'),q,None,cv2.INTER_LINEAR)
    err=np.abs(v-u).clip(0,32).mean((1,2))
    best=float(DST[err.argmin()]);neg=float(err[abs(DST)>=15].min())
    margin=neg-float(err.min())
    return dict(points=len(p),best=best,zero=float(err[len(DST)//2]),margin=margin,plane=int(abs(best)<=5. and margin>=.5))
def check(n,j,v,t,u,cache,X,priority):
    p,q=cache[t],cache[u];probes=make_probes(p,q,X)
    row=[];chunk=dict(scan=n,task=j,cam=v,a=t,b=u,primary=priority)
    for i,name in enumerate(MODES):
        pairs=[]
        for frame,W1 in enumerate((p,q)):
            bank=W1['images'];image=stimulus(bank,name,frame==0,25*10**6+n*10000+j*100+frame)
            pairs.append(evidence(image,bank['empty'],bank['add'],W1['M']))
        (x,score1,event1,delta1,scale1),(y,score2,event2,delta2,scale2)=pairs
        data=transfer(x,y,probes)
        single=int(score1>.25);both=int(single and score2>.25)
        choice=event1*event2
        row.append(dict(**chunk,case=name,**data,score1=score1,score2=score2,delta1=delta1,delta2=delta2,sep1=scale1,sep2=scale2,
                single=single,both=both,rgb_change=choice,paired=both*data['plane'],shared=choice*data['plane']))
    summary=[]
    for key in METRICS:
        r={x['case']:x[key] for x in row};neg=sum(r[k] for k in MODES[4:]);main=sum(r[k] for k in ['add','tone','blur'])
        summary.append(dict(**chunk,method=key,points=len(probes[0]),**r,main=main,negative=neg,pass_all=int(main==3 and neg==0)))
    return row,summary
def frames(n,v,steps,G,V,X):
    d={}
    for step in steps:
        k,e=lens(n,v,POSES[step],256);c=calibration(k,e,256,256)
        a=render0(c,G);b=render0(c,fuse([G,V['add']]))
        images=dict(empty=picture(a),add=picture(b))
        for mode in ('texture','near','far'):images[mode]=picture(render0(c,fuse([G,V[mode]])))
        m,_,_=delta(a,b);mask=m.cpu().numpy();z=b['depth'].cpu().numpy()
        uv,dep,occ=grid(k,e,X,mask,z)
        d[step]=dict(K=k,E=e,uv=uv,z=dep,occ=occ,M=mask,images=images)
    return d
@torch.no_grad()
def run(n,src,out,prior):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1);t0=time.monotonic()
    d=out25(n,out);w,z0,G,Q=seed_scene(n);A=[];S=[]
    views=rows(verified25(n,src,'views.csv'));R=rows(verified25(n,src,'tasks.csv'))
    for r in R:
        if not int(r['admit']):continue
        j=int(r['task']);cam=int(r['cam']);eligible={}
        with np.load(verified25(n,src,r['source'])) as z:
            B=tuple(T(z[k]) for k in 'XQSCA');X=z['X'].astype(float)
        assert digest(fuse([G,B]))==r['action'];V=alternatives(B,Q[cam][-1])
        for v in TARGETS:
            if v==cam:continue
            C={h:{int(x['step']):int(x['count']) for x in views if int(x['task'])==j and int(x['h'])==h and int(x['cam'])==v and int(x['ok'])} for h in [H,256]}
            if min(map(len,C.values()))<2:continue
            for a,b in combinations(C[256],2):eligible[v,a,b]=min(C[256][a],C[256][b])
        best=max(eligible,key=eligible.get)
        for v in TARGETS:
            keys=[k for k in eligible if k[0]==v]
            if not keys:continue
            cache=frames(n,v,sorted({s for k in keys for s in k[1:]}),G,V,X)
            for key in keys:
                a,b=check(n,j,*key,cache,X,int(key==best));A.extend(a);S.extend(b)
        table(d/'audit.csv',A);table(d/'decisions.csv',S)
        io.put(d/'progress.json',dict(last=j,prior=prior))
        print('DENSE',n,j,len(A),round(time.monotonic()-t0,2),flush=True)
    assert len(A)*len(METRICS)==len(S)*len(MODES)
    assert sum(x['primary'] for x in S)==sum(int(x['admit']) for x in R)*len(METRICS)
    assert len(S)//len(METRICS)==b25(n,'25A3')[1]['reads']//2
    files={f:io.sha(d/f) for f in ['audit.csv','decisions.csv']} if S else {}
    io.put(d/'sealed.json',dict(scan=n,files=files,prior=prior,src=src,code=io.sha(Path(__file__)),
        seconds=time.monotonic()-t0,records=len(A),decisions=len(S)))
    print('DONE',n,len(A),len(S),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25A2');p.add_argument('--out',default='25A4');a=p.parse_args()
    prior={k:lock25(k) for k in [a.src,'25A3']}
    for n in a.scan:run(n,a.src,a.out,prior)
